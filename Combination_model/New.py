import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from pycox.evaluation import EvalSurv

from Newsigma.Preprocessed import preprocess_features
from Newsigma.LognormalNet import get_activation_fn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from Newsigma.LognormalLoss import Lognormal_loss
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
        sigma=F.softplus(log_sigma)
        return mu, sigma

import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------
# 2. Log-normal parametric functions
# --------------------------
def lognormal_pdf_torch(mu, sigma, t, eps=1e-8):
  #  t = torch.clamp(t, min=eps)
    coef = 1.0 / (t * sigma * torch.sqrt(torch.tensor(2*torch.pi, device=t.device)))
    exponent = - (torch.log(t) - mu)**2 / (2*sigma**2)
    return coef * torch.exp(exponent)

def lognormal_surv_torch( mu, sigma,t):
    return 1 - torch.distributions.LogNormal(mu, sigma).cdf(t)

# --------------------------
# 3. Monotone NN survival via hazard integration
# --------------------------
class HazardNet(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
            nn.Softplus()   # ensures g >= 0
        )
    def forward(self, t):
        return self.net(t)

class MonotoneNN(nn.Module):
    def __init__(self, t_grid):
        super().__init__()
        self.g_net = HazardNet()
        self.register_buffer("t_grid", t_grid)
        self.dt = float((t_grid[-1]-t_grid[0])/(len(t_grid)-1))

    def forward(self, t_obs):
        g_grid = self.g_net(self.t_grid)  # (n_grid,1)
        g = g_grid.squeeze(1)
        mid = 0.5*(g[:-1]+g[1:])
        H_cum = torch.cat([g.new_zeros(1), torch.cumsum(mid,dim=0)*self.dt])
        H_grid = H_cum.unsqueeze(1)

        # interpolate H and g at observed times
        alpha = (t_obs - self.t_grid[0]) / self.dt
        alpha = torch.clamp(alpha, 0.0, len(self.t_grid)-2)
        idx = torch.floor(alpha).long()
        frac = (alpha-idx.float()).unsqueeze(1)

        H_t = (1-frac)*H_grid[idx] + frac*H_grid[idx+1]
        g_t = (1-frac)*g_grid[idx] + frac*g_grid[idx+1]

        S_t = torch.exp(-H_t)
        f_t = g_t * S_t
        return f_t, S_t

# --------------------------
# 4. Mixture model
# --------------------------
class MixtureSurvival(nn.Module):
    def __init__(self,t_grid):
        super().__init__()
        self.pi_logit = nn.Parameter(torch.tensor(0.0))
        self.nn_surv = MonotoneNN(t_grid)

    def forward(self,mu,sigma ,t_obs):
        f_param = lognormal_pdf_torch( mu, sigma,t_obs)
        S_param = lognormal_surv_torch(mu, sigma,t_obs)
        f_nn, S_nn = self.nn_surv(t_obs)

        pi = torch.sigmoid(self.pi_logit)
        f_mix = pi*f_param + (1-pi)*f_nn
        S_mix = pi*S_param + (1-pi)*S_nn
        return f_mix, S_mix

# --------------------------
# 5. Loss and training
# --------------------------
def surv_loss(f, S, e, eps=1e-9):
    return -(e*torch.log(f+eps) + (1-e)*torch.log(S+eps)).mean()

if __name__ == '__main__':

    traindata = pd.read_excel("/home/chunlin/Images/Clinical_Information/Splitdataset/trainset" + str(0) + ".xlsx")

    PET = pd.read_csv("/home/chunlin/Images/Features/PET_CT_Clinical_merged.csv")
    data = PET[PET['PatientID'].isin(traindata['PatientID'])]
    test_data = PET[~PET['PatientID'].isin(traindata['PatientID'])]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    Clinical = data.drop(columns=['PatientID', 'RFS', 'Relapse'])

    batch_size = 128

    # lr = trial.suggest_categorical('lr', [0.01,0.1])
    lr = 0.01

    # threshold=trial.suggest_categorical('threshold', [0.8,0.95])

    x_train, x_valid, t_t, t_v = train_test_split(Clinical, data, test_size=0.2, random_state=42)

    t_train = torch.tensor(t_t['RFS'].values, dtype=torch.float32).to(device)
    e_train = torch.tensor(t_t['Relapse'].values, dtype=torch.float32).to(device)
    t_val = torch.tensor(t_v['RFS'].values, dtype=torch.float32).to(device)
    e_val = torch.tensor(t_v['Relapse'].values, dtype=torch.float32).to(device)
    x_train_cat, x_train_float, x_val_cat, x_val_float, x_test_cat, x_test_float, num_embeddings = preprocess_features(
        x_train, x_valid, x_valid, device
    )

    val_dataset = TensorDataset(x_val_cat, x_val_float, t_val, e_val)
    train_dataset = TensorDataset(x_train_cat, x_train_float, t_train, e_train)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    embedding_dims = num_embeddings // 2
    # print(x_train_float.shape[1],x_train_float.shape[1])
    # ---- (5) 定义模型 ----
    model = LognormalNet(
        num_embeddings_list=num_embeddings,
        embedding_dims_list=embedding_dims,
        num_cont_features=x_train_float.shape[1],
        layer_sizes=[256, 128, 64],
        dropout_rate=0.5,
        activation_name=get_activation_fn('relu')
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)



    early_stopping = False
    best_loss = float('inf')
    counter = 0
    patience = 20
    for epoch in range(500):
        model.train()
        for x_c, x_f, t_t, e_t in train_loader:
            mu, sigma = model(x_c, x_f)
            loss = Lognormal_loss(mu, sigma, t_t, e_t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_losses = []
            for x_v_c, x_v_f, t_val, e_val in val_loader:
                mu_val, sigma_val = model(x_v_c, x_v_f)
                val_loss = Lognormal_loss(mu_val, sigma_val, t_val, e_val).item()
                val_losses.append(val_loss)
            vloss = np.mean(val_losses)
            if vloss < best_loss:
                best_loss = vloss
                torch.save(model.state_dict(), 'lognormal2.pth')

                counter = 0
            else:
                counter += 1
                if counter >= patience:
                    print(f"Early stopping triggered after {epoch + 1} epochs.", loss)
                    early_stopping = True
                    break
        if early_stopping:
            break

        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch + 1}, vLoss: {vloss:.4f}, hat_sigma: {sigma_val.mean().item():.4f}")
    model.load_state_dict(torch.load('lognormal2.pth'))
    model.eval()
    with torch.no_grad():
        mu, sigma= model(x_train_cat, x_train_float)


    t_grid = torch.linspace(0.001, 6000, 200).unsqueeze(1).to(device)
    model_mix = MixtureSurvival(t_grid).to(device)
    opt = optim.Adam(model_mix.parameters(), lr=1e-3)

    for epoch in range(20):
        f_mix, S_mix = model_mix(mu,sigma,t_train)
        loss = surv_loss(f_mix, S_mix, e_train)
        opt.zero_grad(); loss.backward(); opt.step()
        if epoch % 400 == 0:
            print(f"Epoch {epoch} loss={loss.item():.4f} mu={mu.mean().item():.3f} sigma={sigma.mean().item():.3f} pi={torch.sigmoid(model_mix.pi_logit).item():.3f}")


    test_mu,test_sigma=model(x_test_cat,x_test_float)

    f_test,S_test=model_mix(test_mu,test_sigma,t_grid)
    surv1=S_test.squeeze(1).detach().cpu().numpy()
    surv=pd.DataFrame(surv1, index=t_grid)
 #   print(surv)
    t_test=np.array(test_data['RFS'])
    e_test=np.array(test_data['Relapse'])
    ev = EvalSurv(surv, t_test, e_test, censor_surv="km")

    time_grid = np.linspace(t_test.min(), t_test.max(), 100)

    print(ev.concordance_td(), ev.integrated_brier_score(time_grid), ev.integrated_nbll(time_grid))


