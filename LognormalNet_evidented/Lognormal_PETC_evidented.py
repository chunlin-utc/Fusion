import numpy as np
import pandas as pd
import torch

from pycox.evaluation import EvalSurv

from scipy.stats import norm
from torch.utils.data import TensorDataset, DataLoader
from sklearn_pandas import DataFrameMapper
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PowerTransformer
from torchtuples.callbacks import EarlyStopping
from torch.distributions import Normal,LogNormal

import torch.nn.functional as F
from torch import nn

from LognormalNet_evidented.New_inv_precision import compute_gamma_C_D_lowrank
from LognormalNet_evidented.Predict_RFS import plot_Predict_RFS
from LognormalNet_evidented.plot_calibration_curves import plot_Calibration_curve
from Newsigma.LognormalLoss import Lognormal_loss
from Quantify_tools.tools1 import compute_samplewise_grads, solve_hessian_linear_system_adaptive_debug


class LognormalNet(nn.Module):
    def __init__(self,
                 num_embeddings_list=None,   # 每个 categorical 特征的类别数量（如 [2, 3, 4]）
                 embedding_dims_list=None,   # 每个 embedding 的输出维度（如 [1, 2, 2]）
                 num_cont_features=0,        # 连续特征的个数
                 layer_sizes=[64, 32],
                 dropout_rate=0.3,
                 activation_name=nn.ReLU()):
        super().__init__()

        # 处理 embedding 部分
        if num_embeddings_list is not None and len(num_embeddings_list) > 0:
            self.use_embeddings = True
            self.embeddings = nn.ModuleList([
                nn.Embedding(num_embeddings, emb_dim)
                for num_embeddings, emb_dim in zip(num_embeddings_list, embedding_dims_list)
            ])
            total_emb_dim = sum(embedding_dims_list)
        else:
            self.use_embeddings = False
            self.embeddings = None
            total_emb_dim = 0

        total_input_dim = total_emb_dim + num_cont_features

        # 构建 MLP 主体
        layers = []
        in_dim = total_input_dim
        for out_dim in layer_sizes:
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.BatchNorm1d(out_dim))
            layers.append(activation_name)
            layers.append(nn.Dropout(dropout_rate))
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 2))  # 输出 μ
        self.network = nn.Sequential(*layers)


        # 可学习的 log(sigma)


    def forward(self, x_cont, x_cat=None):
        """
        Args:
            x_cat: LongTensor of shape (batch_size, n_cat_vars)，如果没有类别特征可以传 None
            x_cont: FloatTensor of shape (batch_size, n_cont_vars)
        """
        if self.use_embeddings and x_cat is not None:
            x_embed = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]  # list of (batch, emb_dim_i)
            x_embed = torch.cat(x_embed, dim=1)  # (batch, total_emb_dim)
            x_all = torch.cat([x_embed, x_cont], dim=1)  # 拼接
        else:
            x_all = x_cont  # 只有连续特征

        out = self.network(x_all).squeeze(-1)
        mu=out[:,0]
        log_sigma=out[:,1]
        sigma = F.softplus(log_sigma)
        return mu, sigma


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
from sklearn.model_selection import train_test_split
from Newsigma.LognormalNet import get_activation_fn
from Newsigma.Preprocessed import preprocess_features

if __name__ == '__main__':

    value = {
        'h': [],
    }

    traindata = pd.read_excel('/home/chunlin/Images/Clinical_Information/Splitdataset/trainset0.xlsx')
    CT = pd.read_csv("/home/chunlin/Images/Features/PET_Clinical_merged.csv")
    data = CT[CT['PatientID'].isin(traindata['PatientID'])]
    data_train, data_val = train_test_split(data, test_size=0.2, random_state=42)
    df_test = CT[~CT['PatientID'].isin(traindata['PatientID'])]

    x_train1 = data_train.drop(columns=['RFS', 'Relapse', 'PatientID'])
    x_val1 = data_val.drop(columns=['RFS', 'Relapse', 'PatientID'])
    x_test1 = df_test.drop(columns=['RFS', 'Relapse', 'PatientID'])
    t_train = torch.tensor(data_train['RFS'].values, dtype=torch.float32).to(device)
    e_train = torch.tensor(data_train['Relapse'].values, dtype=torch.float32).to(device)
    t_val = torch.tensor(data_val['RFS'].values, dtype=torch.float32).to(device)
    e_val = torch.tensor(data_val['Relapse'].values, dtype=torch.float32).to(device)
    print(x_train1.shape, x_val1.shape, x_test1.shape)
    print(t_train.shape, e_train.shape, t_val.shape, e_val.shape)

    x_train_cat, x_train_float, x_val_cat, x_val_float, x_test_cat, x_test_float, num_embeddings = preprocess_features(
        x_train1, x_val1, x_test1, device
    )

    early_stopping = False
    in_features = x_train_float.shape[1]

    #  activation_name = trial.suggest_categorical('activation', ['relu', 'elu'])
    activation_fn = get_activation_fn('relu')
    embedding_dims = num_embeddings // 2
    model = LognormalNet(num_embeddings, embedding_dims, in_features, [128, 64], dropout_rate=0.5,
                         activation_name=activation_fn).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    batch_size = 128
   # print(x_val.shape, t_val.shape, e_val.shape)
    val_dataset = TensorDataset(x_val_float, x_val_cat, t_val, e_val)
    train_dataset = TensorDataset(x_train_float, x_train_cat, t_train, e_train)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    counter = 0
    patience = 20
    best_loss = float('inf')
    t_test = np.array(df_test['RFS'])
    e_test = np.array(df_test['Relapse'])


    early_stopping = False
    best_loss = float('inf')
    counter = 0
    patience = 20
    # for epoch in range(500):
    #     train_losses = []
    #     model.train()
    #     for x_t, x_c, t_t, e_t in train_loader:
    #         mu, sigma = model(x_t, x_c)
    #         loss = Lognormal_loss(mu, sigma, t_t, e_t)
    #         train_losses.append(loss.item())
    #         optimizer.zero_grad()
    #         loss.backward()
    #         optimizer.step()
    #     train_loss = np.mean(train_losses)
    #     model.eval()
    #     with torch.no_grad():
    #         val_losses = []
    #         for x_val_f, x_val_c, t_val, e_val in val_loader:
    #             mu_val, sigma_val = model(x_val_f, x_val_c)
    #             val_loss = Lognormal_loss(mu_val, sigma_val, t_val, e_val).item()
    #             val_losses.append(val_loss)
    #         vloss = np.mean(val_losses)
    #
    #     if vloss < best_loss:
    #         best_loss = vloss
    #         torch.save(model.state_dict(), 'lognormal_PETC.pth')
    #
    #         counter = 0
    #     else:
    #         counter += 1
    #         if counter >= patience:
    #             print(f"Early stopping triggered after {epoch + 1} epochs.", loss)
    #             early_stopping = True
    #             break
    #     if early_stopping:
    #         break
    #
    #     if (epoch + 1) % 10 == 0:
    #         print(
    #             f"Epoch {epoch + 1}, train_loss: {train_loss:.4f},,vLoss: {vloss:.4f}, hat_sigma: {sigma_val.mean().item():.4f}")
    #


    model.load_state_dict(torch.load('lognormal_PETC.pth'))

    model.eval()
    with torch.no_grad():
        mu, hat_sigma = model(x_test_float,x_test_cat)

    mu1 = mu.detach().cpu().numpy()
    hat_sigma1 = hat_sigma.detach().cpu().numpy()
    t_train1 = t_train.detach().cpu().numpy()
    t = np.linspace(t_train1.min(), t_train1.max(), 100)
    s = np.array(np.random.randn(len(mu1), len(t)))
    for i in range(len(mu1)):
        s[i] = 1 - norm.cdf(np.log(t), mu1[i].reshape(-1, 1), hat_sigma1[i].reshape(-1, 1))

    surv = pd.DataFrame(s.T, index=t)
    # ev = EvalSurv(surv, t_test, e_test, censor_surv="km")
    #
    # time_grid = np.linspace(t_test.min(), t_test.max(), 100)
    ev = EvalSurv(surv, t_test, e_test, censor_surv="km")

    time_grid = np.linspace(t_test.min(), t_test.max(), 100)
    print(ev.concordance_td(), ev.integrated_brier_score(time_grid), ev.integrated_nbll(time_grid))

    grads_mu, grads_sigma=compute_samplewise_grads(model, x_test_float,x_test_cat)

    mu, sigma = model(x_train_float, x_train_cat)
    loss = Lognormal_loss(mu, sigma, t_train, e_train)
    gradmu, gradsigma = compute_samplewise_grads(model, x_test_float,x_test_cat)

    gamma, C = compute_gamma_C_D_lowrank(loss, model, gradmu, gradsigma, k=40)
    # eta=gradmu[0]@H1@gradmu[0].T
    # beta=gradsigma[0]@H1@gradsigma[0].T




    eta,beta = compute_gamma_C_D_lowrank(loss, model, gradmu, gradsigma, k=50)
    # eta=gradmu[0]@H1@gradmu[0].T
    # beta=gradsigma[0]@H1@gradsigma[0].T
    test_size = x_test_float.shape[0]
    h=np.zeros((test_size, 1))
    for i in range(test_size):
        h[i] = 1 / (eta[i] + beta[i])

    print(h.mean(),sum(eta)/len(eta),sum(beta)/len(beta),eta[0],beta[0],h[0])

    with torch.no_grad():
        mu, sigma = model(x_test_float,x_test_cat)
        mu=mu.detach().cpu().numpy()
        sigma=sigma.detach().cpu().numpy()
        print(mu.shape, sigma.shape, h.shape)
    #plot_Calibration_curve(mu, sigma, h, np.log(np.maximum(t_test, 1e-10)), e_test)
    plot_Predict_RFS(mu[4], sigma[4],h[4])







