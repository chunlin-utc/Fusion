# joint_full_survival_pinn.py
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from pycox.evaluation import EvalSurv
import scipy.integrate as integrate

from Newsigma.Preprocessed import preprocess_features

integrate.simps = integrate.simpson

# ---- 你自己的 preprocess_features 实现 ----
# from average_fusion.Preprocessed import preprocess_features
# 预期 sign: preprocess_features(train_df, val_df, test_df, device)
# 返回: x_train_cat, x_train_float, x_val_cat, x_val_float, x_test_cat, x_test_float, num_embeddings_list


# --------------------------
# 1. LognormalNet (feature -> mu, sigma)
# --------------------------
class LognormalNet(nn.Module):
    def __init__(self,
                 num_embeddings_list=None,
                 embedding_dims_list=None,
                 num_cont_features=0,
                 layer_sizes=[64, 32],
                 dropout_rate=0.3,
                 activation_name=nn.ReLU()):
        super().__init__()

        # defensive checks
        if num_embeddings_list is None:
            num_embeddings_list = []
        if embedding_dims_list is None:
            embedding_dims_list = []

      #  self.use_embeddings = bool(num_embeddings_list) and
        if len(num_embeddings_list) > 0:
            self.use_embeddings = True
            # ensure lists have same len
            assert len(num_embeddings_list) == len(embedding_dims_list), \
                "num_embeddings_list and embedding_dims_list must have same length"
            self.embeddings = nn.ModuleList([
                nn.Embedding(num_embeddings, emb_dim)
                for num_embeddings, emb_dim in zip(num_embeddings_list, embedding_dims_list)
            ])
            total_emb_dim = sum(embedding_dims_list)
        else:
            self.embeddings = None
            total_emb_dim = 0

        total_input_dim = total_emb_dim + num_cont_features
        layers = []
        in_dim = total_input_dim if total_input_dim > 0 else 1  # avoid zero-dim
        for out_dim in layer_sizes:
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.BatchNorm1d(out_dim))
            # activation_name might be a class or an instance
            if isinstance(activation_name, type):
                layers.append(activation_name())
            else:
                layers.append(activation_name)
            layers.append(nn.Dropout(dropout_rate))
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 2))  # outputs: mu, log_sigma
        self.network = nn.Sequential(*layers)

    def forward(self, x_cont, x_cat):
        # x_cont: (batch, n_cont) or maybe None if no continuous
        # x_cat: (batch, n_cat) or None
        if self.use_embeddings and x_cat is not None:
            # x_cat expected shape (batch, n_cat)
            x_embed = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
            x_embed = torch.cat(x_embed, dim=1)
            if x_cont is not None:
                x_all = torch.cat([x_embed, x_cont], dim=1)
            else:
                x_all = x_embed
        else:
            x_all = x_cont if x_cont is not None else x_cat

        # If x_all is None (no features) create zeros
        if x_all is None:
            x_all = x_embed.new_zeros((1, 1))

        out = self.network(x_all)  # (batch, 2)
        mu = out[:, 0]
        log_sigma = out[:, 1]
        # softplus for positivity and small epsilon
        sigma = F.softplus(log_sigma) + 1e-6
        return mu, sigma

# --------------------------
# 2. Lognormal PDF / Survival (torch)
# --------------------------
_SQRT_2PI = math.sqrt(2.0 * math.pi)

def lognormal_pdf_torch(mu, sigma, t, eps=1e-9):
    # t may be any shape; ensure no zeros
    t = torch.clamp(t, min=eps)
    coef = 1.0 / (t * sigma * _SQRT_2PI)
    exponent = - (torch.log(t) - mu)**2 / (2.0 * sigma**2)
    return coef * torch.exp(exponent)

def lognormal_surv_torch(mu, sigma, t):
    t = torch.clamp(t, min=1e-9)
    # Torch's LogNormal takes mean and std of underlying normal
    return 1.0 - torch.distributions.LogNormal(mu, sigma).cdf(t)

# --------------------------
# 3. HazardNet & MonotoneNN (nonparametric hazard)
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
            nn.Softplus()  # ensures non-negative hazard g(t)
        )

    def forward(self, t):
        # t shape should be (n,1)
        return self.net(t)

class MonotoneNN(nn.Module):
    def __init__(self, t_grid, hidden=32):
        super().__init__()
        # store t_grid as 1-D tensor (n_grid,)
        self.register_buffer("t_grid", t_grid.squeeze(-1))
        self.g_net = HazardNet(hidden=hidden)
        # dt scalar
        self.dt = float((self.t_grid[-1] - self.t_grid[0]) / (len(self.t_grid) - 1))

    def forward(self, t_obs):
        """
        Two uses:
         - If t_obs is 1-D time grid (n_grid,), compute g_grid and H_grid and return
           f_nn, S_nn as (n_grid,1).
         - If t_obs is per-sample times (n_samples,) or (n_samples,1) return (n_samples,1).
        """
        # Always make sure t_obs is 1-D or (n,1)
        if t_obs.dim() > 1 and t_obs.size(-1) == 1:
            t_obs_1d = t_obs.squeeze(-1)
        elif t_obs.dim() > 1 and t_obs.numel() == t_obs.shape[0]:
            t_obs_1d = t_obs.view(-1)
        else:
            t_obs_1d = t_obs

        # compute grid hazards
        g_grid = self.g_net(self.t_grid.unsqueeze(1)).squeeze(1)  # (n_grid,)
        # numerical trapezoid midpoints to build cumulative hazard
        mid = 0.5 * (g_grid[:-1] + g_grid[1:])                    # (n_grid-1,)
        H_cum = torch.cat([g_grid.new_zeros(1), torch.cumsum(mid, dim=0) * self.dt])  # (n_grid,)
        H_grid = H_cum  # keep 1-D

        # If t_obs_1d matches grid -> return grid outputs
        if t_obs_1d.shape[0] == self.t_grid.shape[0] and torch.allclose(t_obs_1d, self.t_grid, rtol=1e-6, atol=1e-8):
            g_out = g_grid.unsqueeze(1)
            S_out = torch.exp(-H_grid).unsqueeze(1)
            f_out = g_out * S_out
            return f_out, S_out

        # Otherwise treat t_obs_1d as per-sample times
        t_obs_1d = t_obs_1d.to(self.t_grid.device)
        alpha = (t_obs_1d - self.t_grid[0]) / self.dt
        alpha = torch.clamp(alpha, 0.0, len(self.t_grid) - 2)
        idx = torch.floor(alpha).long()      # (n_samples,)
        frac = (alpha - idx.float())         # (n_samples,)

        # gather H and g at idx (1-D indexing returns (n_samples,))
        H_t = (1 - frac) * H_grid[idx] + frac * H_grid[idx + 1]   # (n_samples,)
        g_t = (1 - frac) * g_grid[idx] + frac * g_grid[idx + 1]   # (n_samples,)

        S_t = torch.exp(-H_t)    # (n_samples,)
        f_t = g_t * S_t          # (n_samples,)

        return f_t.unsqueeze(1), S_t.unsqueeze(1)   # (n_samples,1)

# --------------------------
# 4. MixtureSurvival (can handle per-sample times and grid times)
# --------------------------
class MixtureSurvival(nn.Module):
    def __init__(self, t_grid, hidden=32):
        super().__init__()
        self.pi_logit = nn.Parameter(torch.tensor(0.0))
        self.nn_surv = MonotoneNN(t_grid, hidden=hidden)

    def forward(self, mu, sigma, t_obs):
        """
        Cases:
        - training: mu, sigma shape (batch,), t_obs shape (batch,) -> return f_mix,S_mix shaped (batch,1)
        - prediction: mu,sigma shape (n_test,), t_obs shape (n_grid,) -> return (n_grid, n_test)
        """
        pi = torch.sigmoid(self.pi_logit)

        # If t_obs corresponds to grid (len(grid)) then compute parametric part expanded on grid
        if t_obs.dim() == 1 and t_obs.shape[0] == self.nn_surv.t_grid.shape[0]:
            # prediction mode: expand mu,sigma to (1,n_test) and t to (n_grid,1)
            t_expand = t_obs.unsqueeze(1)                # (n_grid,1)
            mu_exp = mu.unsqueeze(0)                     # (1,n_test)
            sigma_exp = sigma.unsqueeze(0)               # (1,n_test)
            f_param = lognormal_pdf_torch(mu_exp, sigma_exp, t_expand)   # (n_grid,n_test)
            S_param = lognormal_surv_torch(mu_exp, sigma_exp, t_expand)  # (n_grid,n_test)

            f_nn, S_nn = self.nn_surv(t_obs)             # (n_grid,1)
            # broadcast nn part across samples
            f_mix = pi * f_param + (1 - pi) * f_nn      # (n_grid, n_test)
            S_mix = pi * S_param + (1 - pi) * S_nn      # (n_grid, n_test)
            return f_mix, S_mix

        else:
            # training/ per-sample mode: t_obs is (batch,)
            # Ensure shapes (batch,)
            if t_obs.dim() > 1 and t_obs.size(-1) == 1:
                t_obs_1d = t_obs.squeeze(-1)
            else:
                t_obs_1d = t_obs

            # parametric per-sample: shapes (batch,)
            f_param = lognormal_pdf_torch(mu, sigma, t_obs_1d)   # (batch,)
            S_param = lognormal_surv_torch(mu, sigma, t_obs_1d)  # (batch,)

            f_nn, S_nn = self.nn_surv(t_obs_1d)   # (batch,1)
            # align shapes: make f_param,S_param -> (batch,1)
            f_param = f_param.unsqueeze(1)
            S_param = S_param.unsqueeze(1)

            f_mix = pi * f_param + (1 - pi) * f_nn   # (batch,1)
            S_mix = pi * S_param + (1 - pi) * S_nn   # (batch,1)
            return f_mix, S_mix

# --------------------------
# 5. FullSurvivalModel: param_net + mixture (end-to-end)
# --------------------------
class FullSurvivalModel(nn.Module):
    def __init__(self, num_embeddings_list, embedding_dims_list, num_cont_features,
                 layer_sizes, dropout_rate, activation_name, t_grid, hidden_nn=32):
        super().__init__()
        self.param_net = LognormalNet(
            num_embeddings_list=num_embeddings_list,
            embedding_dims_list=embedding_dims_list,
            num_cont_features=num_cont_features,
            layer_sizes=layer_sizes,
            dropout_rate=dropout_rate,
            activation_name=activation_name
        )
        self.mix = MixtureSurvival(t_grid, hidden=hidden_nn)

    def forward(self, x_cat, x_cont, t_obs):
        mu, sigma = self.param_net(x_cont, x_cat)   # (batch,)
        f_mix, S_mix = self.mix(mu, sigma, t_obs)   # (batch,1) in training mode
        return f_mix, S_mix, mu, sigma

# --------------------------
# 6. Loss (negative log-likelihood on mixture)
# --------------------------
def surv_loss(f, S, e, eps=1e-9):
    # f, S expected shape (...,1) or (...,)
    f = f.squeeze(-1)
    S = S.squeeze(-1)
    return -(e * torch.log(f + eps) + (1.0 - e) * torch.log(S + eps)).mean()

# --------------------------
# 7. Training / usage (main)
# --------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    results = {
        'C-index': [],
        'IBS': [],
        'INBLL': [],


    }


    traindata = pd.read_excel("/home/chunlin/Images/Clinical_Information/Splitdataset/trainset0.xlsx")  # holds PatientID of training
    PET = pd.read_csv("/home/chunlin/Images/Features/PET_CT_Clinical_merged.csv")
    for i in range(10):
        # split by PatientID listed in traindata
        data = PET[PET['PatientID'].isin(traindata['PatientID'])].reset_index(drop=True)
        test_data = PET[~PET['PatientID'].isin(traindata['PatientID'])].reset_index(drop=True)

        # create train/val splits from data
        train_df, val_df = train_test_split(data, test_size=0.2, random_state=42, shuffle=True)

        # prepare feature dataframes
        x_train_df = train_df.drop(columns=['PatientID', 'RFS', 'Relapse'])
        x_val_df = val_df.drop(columns=['PatientID', 'RFS', 'Relapse'])
        x_test_df = test_data.drop(columns=['PatientID', 'RFS', 'Relapse'])

        # targets
        t_train = torch.tensor(train_df['RFS'].values, dtype=torch.float32)
        e_train = torch.tensor(train_df['Relapse'].values, dtype=torch.float32)
        t_val = torch.tensor(val_df['RFS'].values, dtype=torch.float32)
        e_val = torch.tensor(val_df['Relapse'].values, dtype=torch.float32)

        t_test_np = np.array(test_data['RFS'])
        e_test_np = np.array(test_data['Relapse'])

        # preprocess_features must exist. It should return tensors or numpy arrays.
        if preprocess_features is None:
            raise RuntimeError("preprocess_features is not imported. Please provide implementation and re-run.")

        x_train_cat, x_train_float, x_val_cat, x_val_float, x_test_cat, x_test_float, num_embeddings = \
            preprocess_features(x_train_df, x_val_df, x_test_df, device)

        # Create DataLoader datasets (keep tensors on CPU; we'll move to device in loop)
        batch_size = 64
        train_ds = TensorDataset(x_train_cat, x_train_float, t_train, e_train)
        val_ds = TensorDataset(x_val_cat, x_val_float, t_val, e_val)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        # Embedding dims heuristic
        # if not isinstance(num_embeddings_list, (list, tuple)):
        #     raise RuntimeError("num_embeddings_list must be a list of ints (one per categorical column).")
        embedding_dims_list = num_embeddings//2

        # choose t_grid consistent with full range of train+val+test
        t_max = float(max(t_train.max().item(), t_val.max().item(), t_test_np.max()))
        n_grid = 200
        t_grid = torch.linspace(1e-3, max(1.0, t_max * 1.05), n_grid).to(device)

        full_model = FullSurvivalModel(
            num_embeddings_list=num_embeddings,
            embedding_dims_list=embedding_dims_list,
            num_cont_features=(x_train_float.shape[1] if x_train_float is not None else 0),
            layer_sizes=[256, 128, 64],
            dropout_rate=0.4,
            activation_name=nn.ReLU(),
            t_grid=t_grid,
            hidden_nn=32
        ).to(device)

        optimizer = optim.Adam(full_model.parameters(), lr=0.01, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
        epochs = 500
        best_val = float('inf')
        patience = 20
        counter = 0

        # PINN weights
        lambda_pinn_nn = 0.7
        lambda_pinn_param = 0.3  # smaller weight for forcing parametric -> nn

        for epoch in range(epochs):
            full_model.train()
            train_losses = []
            for x_c, x_f, t_batch, e_batch in train_loader:
                # move to device, handle None
                x_c = x_c.to(device) if (x_c is not None and torch.is_tensor(x_c)) else None
                x_f = x_f.to(device) if (x_f is not None and torch.is_tensor(x_f)) else None
                t_batch = t_batch.to(device)
                e_batch = e_batch.to(device)

                f_mix, S_mix, mu_b, sigma_b = full_model(x_c, x_f, t_batch)  # f_mix: (batch,1)
                nll = surv_loss(f_mix, S_mix, e_batch)

                # PINN local consistency
                t_in = t_batch.unsqueeze(1)
                f_nn, S_nn = full_model.mix.nn_surv(t_in)          # (batch,1)
                g_t = full_model.mix.nn_surv.g_net(t_in)          # (batch,1)
                pinn_local = F.mse_loss(f_nn, g_t * S_nn)

                # parametric consistency (optional)
                f_param = lognormal_pdf_torch(mu_b, sigma_b, t_batch).unsqueeze(1)
                pinn_param = F.mse_loss(f_param, g_t * S_nn)

                phys_loss = lambda_pinn_nn * pinn_local + lambda_pinn_param * pinn_param

                loss = nll + phys_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_losses.append(loss.item())

            # validation
            full_model.eval()
            with torch.no_grad():
                val_losses = []
                for x_v_c, x_v_f, t_v_batch, e_v_batch in val_loader:
                    x_v_c = x_v_c.to(device) if (x_v_c is not None and torch.is_tensor(x_v_c)) else None
                    x_v_f = x_v_f.to(device) if (x_v_f is not None and torch.is_tensor(x_v_f)) else None
                    t_v_batch = t_v_batch.to(device)
                    e_v_batch = e_v_batch.to(device)
                    f_v, S_v, _, _ = full_model(x_v_c, x_v_f, t_v_batch)
                    vloss = surv_loss(f_v, S_v, e_v_batch).item()
                    val_losses.append(vloss)
                mean_val = float(np.mean(val_losses))

            scheduler.step(mean_val)

            if mean_val < best_val - 1e-6:
                best_val = mean_val
                torch.save(full_model.state_dict(), 'lognormal.pth')
                counter = 0
            else:
                counter += 1
                if counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{epochs}  train_loss={np.mean(train_losses):.6f}  val_loss={mean_val:.6f}  best_val={best_val:.6f}")

        # load best model
       # chk = torch.load('full_survival_model.pth', map_location=device)
      #  full_model.load_state_dict(chk['model_state_dict'])
        full_model.load_state_dict(torch.load('lognormal.pth'))
        full_model.eval()

        # ---- Predict on test set: produce (n_grid, n_test) survival matrix ----
        with torch.no_grad():
            # move test features to device
            x_test_cat = x_test_cat.to(device) if (x_test_cat is not None and torch.is_tensor(x_test_cat)) else None
            x_test_float = x_test_float.to(device) if (x_test_float is not None and torch.is_tensor(x_test_float)) else None

            test_mu, test_sigma = full_model.param_net(x_test_float, x_test_cat)  # (n_test,)
            # get survival on grid -> (n_grid, n_test)
            f_test, S_test = full_model.mix(test_mu, test_sigma, t_grid)  # (n_grid, n_test)

        S_test_np = S_test.detach().cpu().numpy()
        t_grid_np = t_grid.detach().cpu().numpy()
        # Ensure times ascending
        order = np.argsort(t_grid_np)
        t_grid_np = t_grid_np[order]
        S_test_np = S_test_np[order, :]

        surv_df = pd.DataFrame(S_test_np, index=t_grid_np)  # shape (n_grid, n_test)

        # prepare t_test,e_test for evaluation (numpy)
        t_test = t_test_np
        e_test = e_test_np

        # pycox expects index (times) sorted ascending and matching numpy times
        ev = EvalSurv(surv_df, t_test, e_test, censor_surv="km")
        try:
            cindex = ev.concordance_td()
            inbll = ev.integrated_nbll(t_grid_np)
            ibs = ev.integrated_brier_score(t_grid_np)
        except Exception as e:
            print("EvalSurv error:", e)
            cindex, inbll, ibs = None, None, None


        print("C-index:", cindex)
        print("Integrated negative log-likelihood:", inbll)
        print("Integrated Brier score:", ibs)

        results['C-index'].append(cindex)
        results['IBS'].append(inbll)
        results['INBLL'].append(ibs)



    df_results_NL_log = pd.DataFrame(results)
        # 文件名
  #  df_results_NL_log.to_excel('/home/chunlin/Images/Results/LognormalNet_fusion_newsigma.xlsx', index=False)
    print("NL_lognormal",np.mean(results['C-index']), np.mean(results['IBS']),
          np.mean(results['INBLL']))