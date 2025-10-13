import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pycox.evaluation import EvalSurv
from pycox.preprocessing.feature_transforms import OrderedCategoricalLong
from sklearn.model_selection import train_test_split, KFold
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn_pandas import DataFrameMapper
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import TensorDataset, DataLoader
import scipy.integrate as integrate


import torchtuples as tt

from Newsigma.LognormalLoss import Lognormal_loss
from Newsigma.LognormalNet import get_activation_fn
from Newsigma.Preprocessed import preprocess_features

integrate.simps = integrate.simpson
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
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
        self.log_sigma = nn.Parameter(torch.tensor(0.0))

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

        out = self.network(x_all)
        mu=out[:,0]
        log_sigma=out[:,1]

        sigma = F.softplus(log_sigma)
        return mu, sigma

if __name__ == '__main__':
    np.random.seed(42)

    n = 6000


    # Lognormal nonlinear 'lr': 0.01, 'batch_size': 64, 'dropout': 0.2, 'n_layers': 1, 'n_units_l0': 32}
    # non linear Weibull {'n_layers': 1, 'n_units_l0': 32} 'lr': 0.01, 'batch_size': 512, 'dropout': 0.4}

    #nonlinear non linear   non linear <loglogistic 'n_layers': 1, 'n_units_l0': 32} 'lr': 0.01, 'batch_size': 128, 'dropout': 0.5},

    results = {
        'C-index': [],
        'IBS': [],
        'INBLL': [],
        'MSE_log': [],
        'MSE_T':[],
        'MAE': []

    }


    PET = pd.read_csv("/home/chunlin/Images/Features/CT_Clinical_merged.csv")





    for j in range(10):

        kfold = KFold(n_splits=5, shuffle=True, random_state=42)

        for fold, (train_idx, test_idx) in enumerate(kfold.split(PET)):
            print(f"\n===== Fold {fold + 1} / 5 =====")

            train_data = PET.iloc[train_idx]
            test_data = PET.iloc[test_idx]
            t_test = np.array(test_data['RFS'])
            e_test = np.array(test_data['Relapse'])
            # 再从训练集中划出验证集（比如20%）
            data_train, data_val = train_test_split(train_data, test_size=0.2, random_state=42)

            print(f"{j}")


            x_train = data_train.drop(columns=['PatientID', 'RFS', 'Relapse'])
            x_valid = data_val.drop(columns=['PatientID', 'RFS', 'Relapse'])
            x_test = test_data.drop(columns=['PatientID', 'RFS', 'Relapse'])

            batch_size = 128
            dropout = 0.5

            lr = 0.01

            layer_sizes = [32,32]

            # batch_size = 64
            # dropout = 0.4
            #
            # lr = 0.1
            #
            # threshold = None
            # layer_sizes = [128, 128]
            x_train_cat, x_train_float, x_val_cat, x_val_float, x_test_cat,x_test_float,num_embeddings = preprocess_features(
                x_train, x_valid, x_test,device
            )

            t_train = torch.tensor(data_train['RFS'].values, dtype=torch.float32).to(device)
            e_train = torch.tensor(data_train['Relapse'].values, dtype=torch.float32).to(device)

            t_val = torch.tensor(data_val['RFS'].values, dtype=torch.float32).to(device)
            e_val = torch.tensor(data_val['Relapse'].values, dtype=torch.float32).to(device)


            val_dataset = TensorDataset(x_val_float, x_val_cat, t_val, e_val)
            train_dataset = TensorDataset(x_train_float, x_train_cat, t_train, e_train)

            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            embedding_dims = num_embeddings // 2
            in_features = x_train_float.shape[1]

            #  activation_name = trial.suggest_categorical('activation', ['relu', 'elu'])
            activation_fn = get_activation_fn('relu')

            model = LognormalNet(num_embeddings, embedding_dims, in_features, layer_sizes, dropout_rate=dropout,
                                 activation_name=activation_fn).to(device)
           #optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            #
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)



            early_stopping = False
            best_loss = float('inf')
            counter = 0
            patience = 20
            for epoch in range(500):
                train_losses = []
                model.train()
                for x_t, x_c, t_t, e_t in train_loader:
                    mu, sigma = model(x_t, x_c)
                    loss = Lognormal_loss(mu, sigma, t_t, e_t)
                    train_losses.append(loss.item())
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                train_loss = np.mean(train_losses)
                model.eval()
                with torch.no_grad():
                    val_losses = []
                    for x_val_f, x_val_c, t_val, e_val in val_loader:
                        mu_val, sigma_val = model(x_val_f, x_val_c)
                        val_loss = Lognormal_loss(mu_val, sigma_val, t_val, e_val).item()
                        val_losses.append(val_loss)
                    vloss = np.mean(val_losses)
                scheduler.step(vloss)
                if vloss < best_loss:
                    best_loss = vloss
                    torch.save(model.state_dict(), 'lognormal_CT_Clinical.pth')

                    counter = 0
                else:
                    counter += 1
                    if counter >= patience:
                        print(f"Early stopping triggered after {epoch + 1} epochs.", loss)
                        early_stopping = True
                        break
                if early_stopping:
                    break

                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch + 1}, train_loss: {train_loss:.4f},,vLoss: {vloss:.4f}, hat_sigma: {sigma_val.mean().item():.4f}")

            model.load_state_dict(torch.load('lognormal_CT_Clinical.pth'))
            model.eval()
            with torch.no_grad():
                mu, hat_sigma = model(x_test_float, x_test_cat)


            mu = mu.detach().cpu().numpy()
            hat_sigma = hat_sigma.detach().cpu().numpy()

            t = np.linspace(0.001, t_test.max(), 100)
            s = np.array(np.random.randn(len(mu), len(t)))
            for i in range(len(mu)):
                s[i] = 1 - norm.cdf(np.log(t), mu[i].reshape(-1, 1), hat_sigma[i].reshape(-1, 1))
            surv = pd.DataFrame(s.T, index=t)
            ev = EvalSurv(surv, t_test, e_test, censor_surv="km")

            time_grid = np.linspace(t_test.min(), t_test.max(), 100)

            print(ev.concordance_td(), ev.integrated_brier_score(time_grid), ev.integrated_nbll(time_grid))


            MSE_Log = np.mean((mu[test_data['Relapse'] == 1] - np.log(test_data['RFS'][test_data['Relapse'] == 1])) ** 2)



            time_expect = np.exp(mu + hat_sigma ** 2 / 2)
            MSE_T = np.mean((time_expect[test_data['Relapse'] == 1] - test_data['RFS'][test_data['Relapse'] == 1]) ** 2)



            difference=time_expect[test_data['Relapse'] == 1]- test_data['RFS'][test_data['Relapse'] == 1]

            MAE=np.mean(np.sqrt(difference**2))


            results['MAE'].append(MAE)
            results['MSE_log'].append(MSE_Log)
            results['MSE_T'].append(MSE_T)
            results['C-index'].append(ev.concordance_td())
            results['IBS'].append(ev.integrated_brier_score(time_grid))
            results['INBLL'].append(ev.integrated_nbll(time_grid))



    df_results_NL_log = pd.DataFrame(results)
        # 文件名
    df_results_NL_log.to_excel('/home/chunlin/Images/Results/5fold10times/LognormalNet_CT_clinical.xlsx', index=False)
    print("NL_lognormal",np.mean(results['C-index']), np.mean(results['IBS']),
          np.mean(results['INBLL']),np.mean(results['MSE_T']))

