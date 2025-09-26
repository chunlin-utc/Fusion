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

        out = self.network(x_all)  # (batch, 2)
        mu = out[:, 0]
        log_sigma = out[:, 1]
        sigma = F.softplus(log_sigma)
        # sigma = torch.exp(log_sigma)  # 保证 > 0

        return mu, sigma

class SurvivalLaterFusion(nn.Module):
    """
    基于LognormalNet的生存分析后期融合模型
    融合多个数据源进行生存预测
    """

    def __init__(self,
                 # 临床数据参数
                 num_embeddings_list=None,
                 clinical_embedding_dims_list=None,
                 num_clinical_cont_features=0,

                 # 影像数据参数
                 CT_input_dim=107,

                 # 基因组数据参数
                 PET_input_dim=107,
                 dropout_rate=0.3,
                 activation_name='relu'):
        super().__init__()

        # 1. 临床数据编码器 (基于你的LognormalNet)
        self.clinical_Net = LognormalNet(
            num_embeddings_list=num_embeddings_list,
            embedding_dims_list=clinical_embedding_dims_list,
            num_cont_features=num_clinical_cont_features,
            layer_sizes=[32],
            dropout_rate=0.5,
            activation_name=get_activation_fn(activation_name)
        )

        self.PET_Net = LognormalNet(
            num_embeddings_list=None,
            embedding_dims_list=None,
            num_cont_features=PET_input_dim,
            layer_sizes=[256,128,64],
            dropout_rate=0.3,
            activation_name=get_activation_fn(activation_name)
        )

        # 2. 影像数据编码器
        self.CT_Net = LognormalNet(
            num_embeddings_list=None,
            embedding_dims_list=None,
            num_cont_features=CT_input_dim,  # 修正：应该是CT_input_dim
            layer_sizes=[256,128,64],
            dropout_rate=0.4,
            activation_name=get_activation_fn(activation_name)
        )

        # 添加模态权重参数
        self.modal_weights = nn.Parameter(torch.ones(3) / 3)

    def forward(self, clinical_cat=None,clinical_cont=None,  CT_data=None, PET_data=None):
        """
        前向传播
        """
        # 1. 独立编码每个模态
        # 临床数据
        self.clinical_mu, self.clinical_sigma = self.clinical_Net(clinical_cont, clinical_cat)
        self.PET_mu, self.PET_sigma = self.PET_Net(PET_data, None)  # 修正：PET_data作为连续特征
        self.CT_mu, self.CT_sigma = self.CT_Net(CT_data, None)     # 修正：CT_data作为连续特征

        self.weights = torch.softmax(self.modal_weights, dim=0)
        self.fusion_mu = torch.sum(torch.stack([
                self.clinical_mu * self.weights[0],
                self.PET_mu * self.weights[1],
                self.CT_mu * self.weights[2]
            ]), dim=0)

        self.fusion_sigma = torch.sum(torch.stack([
            self.clinical_sigma * self.weights[0],
            self.PET_sigma * self.weights[1],
            self.CT_sigma * self.weights[2]
        ]), dim=0)

        return self.fusion_mu, self.fusion_sigma

    def loss(self, durations, events):
        clinical_loss = Lognormal_loss(self.clinical_mu, self.clinical_sigma, durations, events)
        PET_loss = Lognormal_loss(self.PET_mu, self.PET_sigma, durations, events)
        CT_loss = Lognormal_loss(self.CT_mu, self.CT_sigma, durations, events)
        fusion_loss = Lognormal_loss(self.fusion_mu, self.fusion_sigma, durations, events)
        loss =self.weights[0]* clinical_loss + self.weights[1]* PET_loss + self.weights[2]*CT_loss + 0.4 * fusion_loss
        return loss



if __name__ == '__main__':

    results = {
        'C-index': [],
        'IBS': [],
        'INBLL': [],

    }
    traindata = pd.read_excel("/home/chunlin/Images/Clinical_Information/Splitdataset/trainset" + str(0) + ".xlsx")
    test_c = pd.read_excel("/home/chunlin/Images/Clinical_Information/Splitdataset/testset" + str(0) + ".xlsx")
    PET = pd.read_csv("/home/chunlin/Images/Features/PET_features.csv")
    CT = pd.read_csv("/home/chunlin/Images/Features/CT_features.csv")
    data = PET[PET['PatientID'].isin(traindata['PatientID'])]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    CT_data = CT[CT['PatientID'].isin(traindata['PatientID'])]
    testdata = PET[~PET['PatientID'].isin(traindata['PatientID'])]
    test_data1 = CT[~CT['PatientID'].isin(traindata['PatientID'])]
    t_test = np.array(testdata['RFS'])
    e_test = np.array(testdata['Relapse'])




    for i in range(10):
        train_data, valid_data, train_c, valid_c, train_ct, valid_ct = train_test_split(data, traindata, CT_data,
                                                                                        test_size=0.2, random_state=42)

        x_train = train_data.drop(columns=['PatientID', 'RFS', 'Relapse'])
        x_valid = valid_data.drop(columns=['PatientID', 'RFS', 'Relapse'])
        x_test = testdata.drop(columns=['PatientID', 'RFS', 'Relapse'])

        x_train_c = train_c.drop(columns=['PatientID','CenterID', 'RFS', 'Relapse'])
        x_valid_c = valid_c.drop(columns=['PatientID','CenterID', 'RFS', 'Relapse'])
        x_test_c = test_c.drop(columns=['PatientID','CenterID', 'RFS', 'Relapse'])





        t_train = torch.tensor(train_data['RFS'].values, dtype=torch.float32).to(device)
        e_train = torch.tensor(train_data['Relapse'].values, dtype=torch.float32).to(device)
        t_val = torch.tensor(valid_data['RFS'].values, dtype=torch.float32).to(device)
        e_val = torch.tensor(valid_data['Relapse'].values, dtype=torch.float32).to(device)







        CT_train = train_ct.drop(columns=['PatientID', 'RFS', 'Relapse'])
        CT_valid = valid_ct.drop(columns=['PatientID', 'RFS', 'Relapse'])
        CT_test = test_data1.drop(columns=['PatientID', 'RFS', 'Relapse'])


        batch_size = 128
        dropout = 0.4

        lr = 0.01



        x_train_cat_c, x_train_float_c, x_val_cat_c, x_val_float_c, x_test_cat_c, x_test_float_c, num_embeddings = preprocess_features(
            x_train_c, x_valid_c, x_test_c, device
        )
        x_train_cat, x_val_cat, x_test = preprocess_features(
            x_train, x_valid, x_test, device
        )

        CT_train_cat, CT_valid_cat, CT_test = preprocess_features(
            CT_train, CT_valid, CT_test, device
        )
        val_dataset = TensorDataset(x_val_cat_c, x_val_float_c, x_val_cat, CT_valid_cat, t_val, e_val)
        train_dataset = TensorDataset(x_train_cat_c, x_train_float_c, x_train_cat, CT_train_cat, t_train, e_train)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


        embedding_dims = num_embeddings // 2
        # print(x_train_float.shape[1],x_train_float.shape[1])
        # ---- (5) 定义模型 ----
        model = SurvivalLaterFusion(num_embeddings_list=num_embeddings,
                                    clinical_embedding_dims_list=embedding_dims,
                                    num_clinical_cont_features=x_train_float_c.shape[1],

                                    # 影像数据参数
                                    CT_input_dim=107,

                                    # 基因组数据参数
                                    PET_input_dim=107,



                                    dropout_rate=dropout,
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
            for x_c_c, x_c_f, x_t, x_c, t_t, e_t in train_loader:
                mu, sigma = model(x_c_c, x_c_f, x_t, x_c)
                loss =model.loss(t_t, e_t)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_losses = []
                for x_v_c, x_v_f, x_val_f, x_val_c, t_val, e_val in val_loader:
                    mu_val, sigma_val = model(x_v_c, x_v_f, x_val_f, x_val_c)
                    val_loss = model.loss(t_val, e_val).item()
                    val_losses.append(val_loss)
                vloss = np.mean(val_losses)
                if vloss < best_loss:
                    best_loss = vloss
                    torch.save(model.state_dict(), '../lognormal.pth')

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

        model.load_state_dict(torch.load('../lognormal.pth'))
        model.eval()
        with torch.no_grad():
            mu_val, sigma_val = model(x_test_cat_c, x_test_float_c,x_test,CT_test)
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
    df_results.to_excel('/home/chunlin/Images/Results/LognormalNet_CT_PET_Clinical_late_fusion_multiloss1_sigma.xlsx', index=False)
    print("NL_lognormal",np.mean(results['C-index']), np.mean(results['IBS']),
          np.mean(results['INBLL']))