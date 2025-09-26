from torch.distributions import Normal, LogNormal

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
from sklearn.model_selection import train_test_split
class SurvivalLaterFusion(nn.Module):
    """
    基于LognormalNet的生存分析后期融合模型
    融合多个数据源进行生存预测
    """

    def __init__(self,
                 # 临床数据参数

                 # 影像数据参数
                 CT_input_dim=107,

                 # 基因组数据参数
                 PET_input_dim=107,

                 # 融合参数
                 hidden_size=128,
                 fusion_hidden_dim=128,

                 dropout_rate=0.3,
                 activation_name='relu'):
        super().__init__()

        # 1. 临床数据编码器 (基于你的LognormalNet)
        # self.clinical_encoder = LognormalNet(
        #     num_embeddings_list=clinical_embeddings_list,
        #     embedding_dims_list=clinical_embedding_dims_list,
        #     num_cont_features=num_clinical_cont_features,
        #     layer_sizes=layer_sizes,
        #     dropout_rate=dropout_rate,
        #     activation_name=get_activation_fn(activation_name)
        # )
        #
        # 2. 影像数据编码器
        self.CT_encoder = nn.Sequential(
            nn.Linear(CT_input_dim, hidden_size),
            nn.BatchNorm1d(hidden_size),
            get_activation_fn(activation_name),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.BatchNorm1d(hidden_size // 2),
            get_activation_fn(activation_name),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.BatchNorm1d(hidden_size // 4),
            get_activation_fn(activation_name),
            nn.Dropout(dropout_rate),
        )

        # 3. 基因组数据编码器
        self.PET_encoder = nn.Sequential(
            nn.Linear(PET_input_dim, hidden_size),
            nn.BatchNorm1d(hidden_size),
            get_activation_fn(activation_name),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.BatchNorm1d(hidden_size // 2),
            get_activation_fn(activation_name),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size//2, hidden_size //4),
            nn.BatchNorm1d(hidden_size // 4),
            get_activation_fn(activation_name),
            nn.Dropout(dropout_rate),
        )

        # 4. 后期融合层

        fusion_layers = []
        in_dim = hidden_size // 4
        for out_dim in [fusion_hidden_dim, fusion_hidden_dim // 2]:
            fusion_layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                get_activation_fn(activation_name),
                nn.Dropout(dropout_rate)
            ])
            in_dim = out_dim

        # 输出层：生存分布的μ和σ
        fusion_layers.append(nn.Linear(in_dim, 2))
        self.fusion_network = nn.Sequential(*fusion_layers)

        # 模态权重
        self.modal_weights = nn.Parameter(torch.ones(2) / 2)

    def forward(self, PET_data=None, CT_data=None, ):
        """
        前向传播
        """
        # 1. 独立编码每个模态
        # 临床数据
        # clinical_mu, clinical_sigma = self.clinical_encoder(clinical_cont, clinical_cat)
        # clinical_features = clinical_mu  # 使用μ作为特征表示

        # 影像数据
        CT_features = self.CT_encoder(CT_data)

        # 基因组数据
        PET_features = self.PET_encoder(PET_data)

        # 2. 应用Lognormal约束（增强特征稳定性）
        # clinical_features = self._apply_lognormal_constraint(clinical_features)
        CT_features = self._apply_lognormal_constraint(CT_features)
        PET_features = self._apply_lognormal_constraint(PET_features)

        # 3. 自适应模态加权
        weights = torch.softmax(self.modal_weights, dim=0)
        weighted_features = CT_features * weights[0] + PET_features * weights[1]
        # print(weighted_features.shape)

        # 4. 后期融合：拼接所有模态特征
        # fused_features = torch.cat([
        #     clinical_features,
        #     CT_features,
        #     PET_features
        # ], dim=1)
        #
        # 5. 融合网络处理
        output = self.fusion_network(weighted_features)
        mu, sigma = output[:, 0], torch.exp(output[:, 1])

        # return {
        #     'mu': mu,
        #     'sigma': sigma,
        #   #  'clinical_features': clinical_features,
        #     'CT_features': CT_features,
        #     'PET_features': PET_features,
        #     'modal_weights': weights
        # }

        return mu, sigma
        #

    def _apply_lognormal_constraint(self, x):
        """应用Lognormal分布约束"""
        return torch.log1p(torch.abs(x) + 1e-8)


def Lognormal_loss(mu, sigma, t, event):
    log_t = torch.log(t + 1e-6)
    normal = Normal(mu, sigma)
    surv_cdf = 1 - normal.cdf(log_t)
    logNormal = LogNormal(mu, sigma)
    Log_death_pdf = logNormal.log_prob(t + 1e-6)
    eps = 1e-6

    # event = 1 表示观察到事件，=0 表示删失
    loss = - torch.sum(event * Log_death_pdf + (1 - event) * torch.log(surv_cdf + eps)) + torch.mean(
        event * surv_cdf + (1 - event) * (1 - surv_cdf))
    return loss

if __name__ == '__main__':

    results = {
        'C-index': [],
        'IBS': [],
        'INBLL': [],

    }

    traindata = pd.read_excel("/home/chunlin/Images/Clinical_Information/Splitdataset/trainset" + str(0) + ".xlsx")

    PET = pd.read_csv("/home/chunlin/Images/Features/PET_features.csv")
    data = PET[PET['PatientID'].isin(traindata['PatientID'])]
    CT = pd.read_csv("/home/chunlin/Images/Features/CT_features.csv")
    data_CT = CT[CT['PatientID'].isin(traindata['PatientID'])]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_data1 = CT[~CT['PatientID'].isin(traindata['PatientID'])]

    testdata = PET[~PET['PatientID'].isin(traindata['PatientID'])]

    t_test = np.array(testdata['RFS'])
    e_test = np.array(testdata['Relapse'])
    train_data, valid_data, train_data1, valid_data1 = train_test_split(data, data_CT, test_size=0.2, random_state=42)


    for i in range(10):

        x_train = train_data.drop(columns=['PatientID', 'RFS', 'Relapse'])
        x_valid = valid_data.drop(columns=['PatientID', 'RFS', 'Relapse'])
        x_test = testdata.drop(columns=['PatientID', 'RFS', 'Relapse'])


        t_train = torch.tensor(train_data['RFS'].values, dtype=torch.float32).to(device)
        e_train = torch.tensor(train_data['Relapse'].values, dtype=torch.float32).to(device)
        t_val = torch.tensor(valid_data['RFS'].values, dtype=torch.float32).to(device)
        e_val = torch.tensor(valid_data['Relapse'].values, dtype=torch.float32).to(device)


        CT_train = train_data1.drop(columns=['PatientID', 'RFS', 'Relapse'])
        CT_valid = valid_data1.drop(columns=['PatientID', 'RFS', 'Relapse'])
        CT_test = test_data1.drop(columns=['PatientID', 'RFS', 'Relapse'])

        batch_size = 128
        dropout = 0.4

        lr = 0.1

        hidden_size = 256


        x_train_cat, x_val_cat, x_test = preprocess_features(
            x_train, x_valid, x_test, device
        )

        CT_train_cat, CT_valid_cat, CT_test = preprocess_features(
            CT_train, CT_valid, CT_test, device
        )
        val_dataset = TensorDataset(x_val_cat, CT_valid_cat, t_val, e_val)
        train_dataset = TensorDataset(x_train_cat, CT_train_cat, t_train, e_train)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        #  activation_name = trial.suggest_categorical('activation', ['relu', 'elu'])
        activation_fn = get_activation_fn('elu')

        model = SurvivalLaterFusion(

            # 影像数据参数
            CT_input_dim=107,

            # 基因组数据参数
            PET_input_dim=107,
            hidden_size=hidden_size,

            # 融合参数
            fusion_hidden_dim=128,

            dropout_rate=0.4,
            activation_name='relu').to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # 训练循环

        early_stopping = False
        best_loss = float('inf')
        counter = 0
        patience = 20
        for epoch in range(500):
            model.train()
            for x_t, x_c, t_t, e_t in train_loader:
                mu, sigma = model(x_t, x_c)
                loss = Lognormal_loss(mu, sigma, t_t, e_t)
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
                    torch.save(model.state_dict(), 'lognormal_linear_best_support.pth')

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

        model.load_state_dict(torch.load('lognormal_linear_best_support.pth'))

        model.eval()
        with torch.no_grad():
            mu_val, sigma_val = model(x_test,CT_test)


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
   # df_results.to_excel('/home/chunlin/Images/Results/LognormalNet_CT_PET_late_fusion.xlsx', index=False)
    print("NL_lognormal",np.mean(results['C-index']), np.mean(results['IBS']),
          np.mean(results['INBLL']))


