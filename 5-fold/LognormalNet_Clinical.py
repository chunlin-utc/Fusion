from Newsigma.LognormalNet import get_activation_fn
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pycox.evaluation import EvalSurv
from scipy.stats import norm
from Newsigma.LognormalLoss import Lognormal_loss
from Newsigma.Preprocessed import preprocess_features
from sklearn.model_selection import train_test_split, KFold
import torch.nn.functional as F
import torch.nn as nn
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

    def forward(self, x_cat,x_cont):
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

        out = self.network(x_all)  # (batch, 2)
        mu = out[:, 0]
        log_sigma = out[:, 1]
        sigma = F.softplus(log_sigma)
        # sigma = torch.exp(log_sigma)  # 保证 > 0

        return mu, sigma

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if __name__ == '__main__':

    results = {
        'C-index': [],
        'IBS': [],
        'INBLL': [],

    }


    PET = pd.read_csv("/home/chunlin/Images/Features/Clinical_information.csv")

    for j in range(10):

        kfold = KFold(n_splits=5, shuffle=True, random_state=42)

        print(f"{j}")
        for fold, (train_idx, test_idx) in enumerate(kfold.split(PET)):
            print(f"\n===== Fold {fold + 1} / 5 =====")

            # 数据划分
            train_data = PET.iloc[train_idx]
            test_data = PET.iloc[test_idx]

            # 再从训练集中划出验证集（比如20%）

            train_c, valid_c = train_test_split(train_data,test_size=0.2, random_state=42)

            t_test = np.array(test_data['RFS'])
            e_test = np.array(test_data['Relapse'])

            x_train_c = train_c.drop(columns=['PatientID', 'CenterID','RFS', 'Relapse'])
            x_valid_c = valid_c.drop(columns=['PatientID','CenterID', 'RFS', 'Relapse'])
            x_test_c = test_data.drop(columns=['PatientID', 'CenterID','RFS', 'Relapse'])

            t_train = torch.tensor(train_c['RFS'].values, dtype=torch.float32).to(device)
            e_train = torch.tensor(train_c['Relapse'].values, dtype=torch.float32).to(device)
            t_val = torch.tensor(valid_c['RFS'].values, dtype=torch.float32).to(device)
            e_val = torch.tensor(valid_c['Relapse'].values, dtype=torch.float32).to(device)


            batch_size =128


            lr = 0.1


            x_train_cat_c, x_train_float_c, x_val_cat_c, x_val_float_c, x_test_cat_c, x_test_float_c, num_embeddings = preprocess_features(
                x_train_c, x_valid_c, x_test_c, device
            )

            val_dataset = TensorDataset(x_val_cat_c, x_val_float_c, t_val, e_val)
            train_dataset = TensorDataset(x_train_cat_c, x_train_float_c, t_train, e_train)

            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


            embedding_dims = num_embeddings // 2
            # print(x_train_float.shape[1],x_train_float.shape[1])
            # ---- (5) 定义模型 ----
            model = LognormalNet(
                num_embeddings_list=num_embeddings,
                embedding_dims_list=embedding_dims,
                num_cont_features= x_train_float_c.shape[1],
                layer_sizes=[32],
                dropout_rate=0.5,
                activation_name=get_activation_fn('relu')
            ).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

            # 训练循环

            early_stopping = False
            best_loss = float('inf')
            counter = 0
            patience = 20
            for epoch in range(500):
                model.train()
                for x_c_c, x_c_f,  t_t, e_t in train_loader:
                    mu, sigma = model(x_c_c, x_c_f)
                    loss =Lognormal_loss(mu, sigma,t_t, e_t)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_losses = []
                    for x_v_c, x_v_f, t_val, e_val in val_loader:
                        mu_val, sigma_val = model(x_v_c, x_v_f)
                        val_loss =Lognormal_loss(mu_val, sigma_val,t_val, e_val).item()
                        val_losses.append(val_loss)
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
                    print(f"Epoch {epoch + 1}, vLoss: {vloss:.4f}, hat_sigma: {sigma_val.mean().item():.4f}")

            model.load_state_dict(torch.load('lognormal.pth'))
            model.eval()
            with torch.no_grad():
                mu_val, sigma_val = model(x_test_cat_c, x_test_float_c)
            mu = mu_val.detach().cpu().numpy()
            hat_sigma = sigma_val.detach().cpu().numpy()
            t = np.linspace(0.001, t_test.max(), 100)
            s = np.array(np.random.randn(len(mu), len(t)))
            for i in range(len(mu)):
                s[i] = 1 - norm.cdf(np.log(t), mu[i].reshape(-1, 1), hat_sigma[i].reshape(-1, 1))
            surv = pd.DataFrame(s.T, index=t)
            ev = EvalSurv(surv, t_test, e_test, censor_surv="km")
            time_grid = np.linspace(t_test.min(), t_test.max(), 100)

            print(ev.concordance_td(), ev.integrated_brier_score(time_grid), ev.integrated_nbll(time_grid))

            results['C-index'].append(ev.concordance_td())
            results['IBS'].append(ev.integrated_brier_score(time_grid))
            results['INBLL'].append(ev.integrated_nbll(time_grid))


    df_results = pd.DataFrame(results)
        # 文件名
    df_results.to_excel('/home/chunlin/Images/Results/5fold10times/LognormalNet_Clinical.xlsx', index=False)
    print("NL_lognormal",np.mean(results['C-index']), np.mean(results['IBS']),
          np.mean(results['INBLL']))