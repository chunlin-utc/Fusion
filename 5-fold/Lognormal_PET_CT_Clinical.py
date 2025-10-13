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
from torch.utils.data import TensorDataset, DataLoader
import scipy.integrate as integrate
import torchtuples as tt

from Newsigma.LognormalLoss import Lognormal_loss
from Newsigma.LognormalNet import get_activation_fn
from Newsigma.Preprocessed import preprocess_features

integrate.simps = integrate.simpson
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ---------------- 模型定义 ----------------
class LognormalNet(nn.Module):
    def __init__(self,
                 num_embeddings_list=None,
                 embedding_dims_list=None,
                 num_cont_features=0,
                 layer_sizes=[64, 32],
                 dropout_rate=0.3,
                 activation_name=nn.ReLU()):
        super().__init__()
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

        layers = []
        in_dim = total_input_dim
        for out_dim in layer_sizes:
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.BatchNorm1d(out_dim))
            layers.append(activation_name)
            layers.append(nn.Dropout(dropout_rate))
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 2))  # 输出 μ, logσ
        self.network = nn.Sequential(*layers)

    def forward(self, x_cont, x_cat=None):
        if self.use_embeddings and x_cat is not None:
            x_embed = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
            x_embed = torch.cat(x_embed, dim=1)
            x_all = torch.cat([x_embed, x_cont], dim=1)
        else:
            x_all = x_cont
        out = self.network(x_all)
        mu = out[:, 0]
        log_sigma = out[:, 1]
        sigma = F.softplus(log_sigma)
        return mu, sigma


# ---------------- 主流程 ----------------
if __name__ == '__main__':
    np.random.seed(42)
    results = {
        'C-index': [],
        'IBS': [],
        'INBLL': [],

    }

    data = pd.read_csv("/home/chunlin/Images/Features/PET_CT_Clinical_merged1.csv")
    split_records=[]
    for j in range(5):

        kfold = KFold(n_splits=5, shuffle=True, random_state=42)

        for fold, (train_idx, test_idx) in enumerate(kfold.split(data)):
            print(f"\n===== Fold {fold + 1} / 5 =====")

            # 数据划分
            train_data = data.iloc[train_idx]
            df_test = data.iloc[test_idx]


            # split_records.append({'Round': j + 1, 'Fold': fold + 1, 'Split': 'Train', 'PatientID': train_idx})
            #
            # split_records.append({'Round': j + 1, 'Fold': fold + 1, 'Split': 'Test', 'PatientID': test_idx})

            # 再从训练集中划出验证集（比如20%）
            data_train, data_val = train_test_split(train_data, test_size=0.2, random_state=42)

            t_test = np.array(df_test['RFS'])
            # === 假设我们有三种模态 ===
            modalities = {
                "pet": [],
                "clinical": [],
                "ct": [],

            }

            clinical = pd.read_csv("/home/chunlin/Images/Features/Clinical_information.csv").drop(
                columns=['RFS', 'Relapse', 'CenterID', 'PatientID']).columns

            modalities['clinical'] = list(clinical)

            modalities['pet'] = pd.read_csv("/home/chunlin/Images/Features/PET_features.csv").drop(
                columns=['RFS', 'Relapse', 'PatientID']).columns
            modalities['ct'] = pd.read_csv("/home/chunlin/Images/Features/CT_features.csv").drop(
                columns=['RFS', 'Relapse', 'PatientID']).columns

            get_target = lambda df: (df['RFS'].values, df['Relapse'].values)
            durations_test, events_test = get_target(df_test)
              # 存放每个模态预测的生存函数
            surv_list = []
            for modality_name, modality_cols in modalities.items():
                t_train = torch.tensor(data_train['RFS'].values, dtype=torch.float32).to(device)
                e_train = torch.tensor(data_train['Relapse'].values, dtype=torch.float32).to(device)
                t_val = torch.tensor(data_val['RFS'].values, dtype=torch.float32).to(device)
                e_val = torch.tensor(data_val['Relapse'].values, dtype=torch.float32).to(device)
                print(f"=== Training LognormalNet for modality: {modality_name} ===")

                x_data = data[modality_cols]
                early_stopping = False
                best_loss = float('inf')
                x_train1 = data_train[modality_cols]
                x_val1 = data_val[modality_cols]
                x_test1 = df_test[modality_cols]

                # ========== 特征处理 ==========
                if modality_name == 'clinical':
                    # 如果有离散变量，可以加在这里

                    x_train_cat, x_train_float, x_val_cat, x_val_float, x_test_cat, x_test_float, num_embeddings = preprocess_features(
                        x_train1, x_val1, x_test1, device
                    )

                    # ========== 模型训练 ==========
                    embedding_dims = num_embeddings // 2
                    in_features = x_train_float.shape[1]
                    batch_size = 128


                    # 简单训练 (只演示，每个模态独立 early stopping)
                    train_dataset = TensorDataset(x_train_float, x_train_cat, t_train, e_train)
                    val_dataset = TensorDataset(x_val_float, x_val_cat, t_val, e_val)
                    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
                    activation_fn = get_activation_fn('relu')
                    model = LognormalNet(num_embeddings, embedding_dims, in_features, [32], dropout_rate=0.5,
                                         activation_name=activation_fn).to(
                        device)
                    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

                    best_loss = float('inf')
                    num = 0
                    early_stopping = False
                    patience = 20

                    for epoch in range(500):
                        model.train()
                        total_loss = 0
                        for x_t, x_c, t_t, e_t in train_loader:
                            mu, hat_sigma = model(x_t, x_c)
                            loss = Lognormal_loss(mu, hat_sigma, t_t, e_t)
                            optimizer.zero_grad()
                            loss.backward()
                            optimizer.step()

                            model.eval()
                        with torch.no_grad():
                            val_losses = []
                            for x_val_f, x_val_c, t_val, e_val in val_loader:
                                mu_val, sigma_val = model(x_val_f, x_val_c)
                                val_loss = Lognormal_loss(mu_val, sigma_val, t_val, e_val).item()
                                val_losses.append(val_loss)
                            vloss = np.mean(val_losses)
                            if vloss < best_loss:
                                best_loss = vloss
                                torch.save(model.state_dict(), 'lognormal_pet.pth')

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
                            print(f"Epoch {epoch + 1}, vLoss: {vloss:.4f}, hat_sigma: {hat_sigma.mean().item():.4f}")

                    model.load_state_dict(torch.load('lognormal_pet.pth'))
                    model.eval()
                    with torch.no_grad():
                        mu, hat_sigma = model(x_test_float, x_test_cat)

                else:
                    x_train, x_val, x_test = preprocess_features(
                        x_train1, x_val1, x_test1, device
                    )

                    in_features = x_train.squeeze(0).shape[1]
                    activation_fn = get_activation_fn('relu')
                    if modality_name == 'pet':
                        model = LognormalNet(None, None, in_features, [256,128, 64], dropout_rate=0.3,
                                             activation_name=activation_fn).to(device)
                        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
                        batch_size = 256

                    else:
                        model = LognormalNet(None, None, in_features, [256,128, 64], dropout_rate=0.4,
                                             activation_name=activation_fn).to(device)
                        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
                        batch_size = 64

                    x_train, x_val, x_test = preprocess_features(
                        x_train1, x_val1, x_test1, device
                    )




                    #  activation_name = trial.suggest_categorical('activation', ['relu', 'elu'])



                    print(x_val.shape,t_val.shape,e_val.shape)
                    val_dataset = TensorDataset(x_val, t_val, e_val)
                    train_dataset = TensorDataset(x_train, t_train, e_train)

                    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
                    counter = 0
                    patience = 20
                    for epoch in range(500):
                        model.train()
                        train_losses = []
                        for x_t, t_t, e_t in train_loader:
                            mu, sigma = model(x_t)
                            loss = Lognormal_loss(mu, sigma, t_t, e_t)
                            train_losses.append(loss.item())
                            optimizer.zero_grad()
                            loss.backward()
                            optimizer.step()
                        train_loss = np.mean(train_losses)
                        model.eval()
                        with torch.no_grad():
                            val_losses = []
                            for x_val, t_val, e_val in val_loader:
                                mu_val, sigma_val = model(x_val)
                                val_loss = Lognormal_loss(mu_val, sigma_val, t_val, e_val).item()
                                val_losses.append(val_loss)
                            vloss = np.mean(val_losses)
                            if vloss < best_loss:
                                best_loss = vloss

                                torch.save(model.state_dict(), 'lognormal_ct.pth')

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
                            print(
                                f"Epoch {epoch + 1}, train_loss: {train_loss:.4f}, vLoss: {vloss:.4f}, hat_sigma: {sigma_val.mean().item():.4f}")

                    model.load_state_dict(torch.load('lognormal_ct.pth'))

                    model.eval()
                    with torch.no_grad():
                        mu, hat_sigma = model(x_test)


                # ========== 模态预测 ==========

                mu = mu.detach().cpu().numpy()
                hat_sigma = hat_sigma.detach().cpu().numpy()

                t = np.linspace(0.001, t_test.max(), 100)
                s = np.array(np.random.randn(len(mu), len(t)))
                for i in range(len(mu)):
                    s[i] = 1 - norm.cdf(np.log(t), mu[i].reshape(-1, 1), hat_sigma[i].reshape(-1, 1))
                surv_df = pd.DataFrame(s.T, index=t)
          #      print(surv_df.shape)

                surv_list.append(surv_df)

            # ========== 融合 (平均) ==========
            surv_fused = sum(surv_list) / len(surv_list)
            surv_fused.iloc[:,:5].plot()

            e_test = np.array(df_test['Relapse'])


            # ========== 评估 ==========
            ev = EvalSurv(surv_fused, t_test, e_test, censor_surv="km")
            time_grid = np.linspace(t_test.min(), t_test.max(), 100)
            results['C-index'].append(ev.concordance_td())
            results['IBS'].append(ev.integrated_brier_score(time_grid))
            results['INBLL'].append(ev.integrated_nbll(time_grid))
            print("Fusion Lognormal:",
                  ev.concordance_td(),
                  ev.integrated_brier_score(time_grid),
                  ev.integrated_nbll(time_grid))
    print("NL_lognormal",np.mean(results['C-index']), np.mean(results['IBS']),
          np.mean(results['INBLL']))
    df_results = pd.DataFrame(results)
  #  df_splits=pd.DataFrame(split_records)
  #  df_splits.to_excel('/home/chunlin/Images/Results/5fold/index.xlsx', index=False)
    df_results.to_excel('/home/chunlin/Images/Results/5fold/Fusion_Lognormal_PET_CT_clinical.xlsx', index=False)