import numpy as np
import pandas as pd
import torch

from pycox.evaluation import EvalSurv
from pycox.preprocessing.feature_transforms import OrderedCategoricalLong
from sklearn.model_selection import train_test_split
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn_pandas import DataFrameMapper
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import scipy.integrate as integrate


import torchtuples as tt

from Models.LognormalLoss import Lognormal_loss
from Models.LognormalNet import get_activation_fn
from Variance_correlation.Preprocessed import preprocess_features
from all_features.variance_feature import preprocess_variance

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
        layers.append(nn.Linear(in_dim, 1))  # 输出 μ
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

        mu = self.network(x_all).squeeze(-1)
        sigma = torch.exp(self.log_sigma)
        return mu, sigma

import torch
import torch.nn as nn

def ranking_loss(mu, t, e):
    """
    Pairwise ranking loss (C-index surrogate)
    Args:
        mu: predicted risk (batch,) - 越大风险越高
        t: observed survival time (batch,)
        e: event indicator (batch,)
    Returns:
        ranking loss (scalar)
    """
    eps = 1e-6
    batch_size = mu.size(0)
    loss = 0.0
    count = 0

    # 遍历 pair
    for i in range(batch_size):
        for j in range(batch_size):
            if i == j:
                continue
            # 只考虑可比较的 pair: t_i < t_j 且 i 发生事件
            if (t[i] < t[j]) and (e[i] == 1):
                # logistic surrogate
                diff = mu[i] - mu[j]  # 预测顺序错误时大
                loss += torch.log1p(torch.exp(diff))  # log(1+exp(diff))
                count += 1

    if count > 0:
        loss = loss / count
    else:
        loss = torch.tensor(0.0, device=mu.device)
    return loss

if __name__ == '__main__':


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

    traindata = pd.read_excel("/home/chunlin/Images/Clinical_Information/Splitdataset/trainset" + str(0) + ".xlsx")

    PET = pd.read_csv("/home/chunlin/Images/Features/CT_features.csv")
    data = PET[PET['PatientID'].isin(traindata['PatientID'])]


    data_train, data_val = train_test_split(data, test_size=0.2,random_state=42)
    test_data = PET[~PET['PatientID'].isin(traindata['PatientID'])]
    print(data.shape,test_data.shape)


    # x_train = data_train.drop(columns=['PatientID', 'RFS', 'Relapse'])
    # x_valid = data_val.drop(columns=['PatientID', 'RFS', 'Relapse'])
    # x_test = test_data.drop(columns=['PatientID', 'RFS', 'Relapse'])
    # t_test = np.array(test_data['RFS'])
    # e_test = np.array(test_data['Relapse'])





    for i in range(10):
        print(f"{i}")
        batch_size = 64
        dropout = 0.4

        lr = 0.1

        layer_sizes = [32,32]
        x_train = data_train.drop(columns=['PatientID', 'RFS', 'Relapse'])
        x_valid = data_val.drop(columns=['PatientID', 'RFS', 'Relapse'])
        x_test = test_data.drop(columns=['PatientID', 'RFS', 'Relapse'])
        t_test = np.array(test_data['RFS'])
        e_test = np.array(test_data['Relapse'])

        x_train, x_val, x_test= preprocess_features(
            x_train, x_valid, x_test,device,None,False
        )

        t_train = torch.tensor(data_train['RFS'].values, dtype=torch.float32).to(device)
        e_train = torch.tensor(data_train['Relapse'].values, dtype=torch.float32).to(device)

        t_val = torch.tensor(data_val['RFS'].values, dtype=torch.float32).to(device)
        e_val = torch.tensor(data_val['Relapse'].values, dtype=torch.float32).to(device)


        val_dataset = TensorDataset(x_val, t_val, e_val)
        train_dataset = TensorDataset(x_train, t_train, e_train)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        in_features = x_train.shape[1]

        #  activation_name = trial.suggest_categorical('activation', ['relu', 'elu'])
        activation_fn = get_activation_fn('elu')

        model = LognormalNet(None,None, in_features, layer_sizes, dropout_rate=dropout,
                             activation_name=activation_fn).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)


        # 👉 目标变量
        # t_train = torch.tensor(data_train['RFS'].values, dtype=torch.float32).to(device)
        # e_train = torch.tensor(data_train['Relapse'].values, dtype=torch.float32).to(device)
        # t_val = torch.tensor(data_val['RFS'].values, dtype=torch.float32).to(device)
        # e_val = torch.tensor(data_val['Relapse'].values, dtype=torch.float32).to(device)
        #


        # batch_size = 128
        # dropout = 0.3
        # lr = 0.001
        # layer_sizes = [32]
        # name=get_activation_fn('relu')
        #
        # train_dataset = TensorDataset(x_train_float, x_train_cat, t_train, e_train)
        # val_dataset = TensorDataset(x_val_float, x_val_cat, t_val, e_val)
        # train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        # val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        #
        # model = LognormalNet(num_embeddings, embedding_dims, in_features, layer_sizes, dropout_rate=dropout,
        #                      activation_name=activation_fn).to(device)
        # optimizer = torch.optim.Adam(model.parameters(), lr=lr)



        early_stopping = False
        best_loss = float('inf')
        counter = 0
        patience = 20
        for epoch in range(500):
            model.train()
            train_losses = []
            for x_t, t_t, e_t in train_loader:
                mu, sigma = model(x_t)
                loss = Lognormal_loss(mu, sigma, t_t, e_t)
                loss=loss+0.5*ranking_loss(mu,t_t,e_t)
                train_losses.append(loss.item())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            train_loss=np.mean(train_losses)
            model.eval()
            with torch.no_grad():
                val_losses = []
                for x_val, t_val, e_val in val_loader:
                    mu_val, sigma_val = model(x_val)
                    val_loss = Lognormal_loss(mu_val, sigma_val, t_val, e_val)
                    val_loss=val_loss + 0.5 * ranking_loss(mu_val,  t_val, e_val)
                    val_losses.append(val_loss.item())
                vloss = np.mean(val_losses)
                if vloss < best_loss:
                    best_loss = vloss
                    torch.save(model.state_dict(), 'lognormal.pth')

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
                print(f"Epoch {epoch + 1}, train_loss: {train_loss:.4f}, vLoss: {vloss:.4f}, hat_sigma: {sigma_val.item():.4f}")

        model.load_state_dict(torch.load('lognormal.pth'))

        model.eval()
        with torch.no_grad():
            mu, hat_sigma = model(x_test)
        mu = mu.detach().cpu().numpy()
        hat_sigma = hat_sigma.detach().cpu().numpy()

        t = np.linspace(0.001, t_test.max(), 100)
        s = np.array(np.random.randn(len(mu), len(t)))
        for i in range(len(mu)):
            s[i] = 1 - norm.cdf(np.log(t), mu[i].reshape(-1, 1), hat_sigma.reshape(-1, 1))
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
   # df_results_NL_log.to_excel('/home/chunlin/Images/Results/LognormalNet_CT.xlsx', index=False)
    print("NL_lognormal",np.mean(results['C-index']), np.mean(results['IBS']),
          np.mean(results['INBLL']),np.mean(results['MSE_T']))

