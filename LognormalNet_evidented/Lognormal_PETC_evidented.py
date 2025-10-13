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

    # u = torch.randn(1000).to(device)
    # sample=1
    # for i in range(1000):
    #     print("i am i", i)
    #     a=grads_mu[sample].unsqueeze(0)+u.unsqueeze(1)*grads_sigma[sample].unsqueeze(0)
    #     x_hat, aHx, info = solve_hessian_linear_system_adaptive_debug(model, x_train_float, x_train_cat,t_train, e_train, a[i],
    #                                                                   lambda_init=1e-5)
    #     h=1/aHx
    #     value['u'].append(u[i].item())
    #     value['h'].append(h)
    #     print(h,u[i])

    size=x_train_float.shape[0]
    for i in range(size):
        a=grads_mu[i]
        b=grads_sigma[i]
        x_hat, aHx, info = solve_hessian_linear_system_adaptive_debug(model, x_train_float, x_train_cat, t_train, e_train, a,
                                                                      lambda_init=1e-5)
        x_hat, aHx1, info = solve_hessian_linear_system_adaptive_debug(model, x_train_float, x_train_cat, t_train, e_train, b,
                                                                      lambda_init=1e-5)
        h=1/(aHx+aHx1)
        value['h'].append(h)

    df=pd.DataFrame(value)

    df.to_excel("value_PETC_new.xlsx",index=False)
    print(np.mean(value['h']))