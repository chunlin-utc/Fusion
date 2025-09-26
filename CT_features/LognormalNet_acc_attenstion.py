import numpy as np
import pandas as pd
import torch
from pycox.evaluation import EvalSurv
from sklearn.model_selection import train_test_split
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import scipy.integrate as integrate
import warnings

from Models.LognormalLoss import Lognormal_loss

warnings.filterwarnings('ignore')

integrate.simps = integrate.simpson
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# Lognormal 损失函数



# 激活函数获取
def get_activation_fn(name):
    if name == 'relu':
        return nn.ReLU()
    elif name == 'elu':
        return nn.ELU()
    elif name == 'leaky_relu':
        return nn.LeakyReLU(0.1)
    elif name == 'tanh':
        return nn.Tanh()
    else:
        raise ValueError(f"Unsupported activation: {name}")


# 优化的简单模型
class OptimizedSimpleLognormalNet(nn.Module):
    def __init__(self,
                 num_cont_features=107,
                 layer_sizes=[32],
                 dropout_rate=0.5,
                 activation_name='relu',
                 use_batch_norm=True):
        super().__init__()

        activation = get_activation_fn(activation_name)
        total_input_dim = num_cont_features

        # 输入层正则化
        self.input_dropout = nn.Dropout(dropout_rate * 0.3)
        self.input_bn = nn.BatchNorm1d(total_input_dim) if use_batch_norm else nn.Identity()

        # 构建简单的MLP
        layers = []
        in_dim = total_input_dim

        for i, out_dim in enumerate(layer_sizes):
            layers.append(nn.Linear(in_dim, out_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(out_dim))
            layers.append(activation)
            layers.append(nn.Dropout(dropout_rate))
            in_dim = out_dim

        # 输出层
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)

        # 可学习的 log(sigma)
        self.log_sigma = nn.Parameter(torch.tensor(0.5))

    def forward(self, x_cont):
        x_all = self.input_bn(x_cont)
        x_all = self.input_dropout(x_all)

        mu = self.network(x_all).squeeze(-1)
        sigma = torch.exp(self.log_sigma)

        return mu, sigma


# 特征预处理函数
def preprocess_features(x_train, x_val, x_test, feature_selection='variance', k_features=50):
    """
    特征预处理：标准化和特征选择
    """
    # 标准化
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)

    # 特征选择
    if feature_selection == 'variance':
        selector = VarianceThreshold(threshold=0.05)
        x_train_selected = selector.fit_transform(x_train_scaled)
        x_val_selected = selector.transform(x_val_scaled)
        x_test_selected = selector.transform(x_test_scaled)
    elif feature_selection == 'kbest' and hasattr(x_train, 'shape'):
        # 需要目标变量y_train，这里假设是回归问题选择特征
        selector = SelectKBest(score_func=f_classif, k=min(k_features, x_train_scaled.shape[1]))
        # 使用伪目标变量（实际应用中应该用真实目标变量）
        pseudo_y = np.random.randn(x_train_scaled.shape[0])
        x_train_selected = selector.fit_transform(x_train_scaled, pseudo_y)
        x_val_selected = selector.transform(x_val_scaled)
        x_test_selected = selector.transform(x_test_scaled)
    else:
        x_train_selected, x_val_selected, x_test_selected = x_train_scaled, x_val_scaled, x_test_scaled

    print(f"特征选择后维度: {x_train_selected.shape[1]}")

    return (torch.FloatTensor(x_train_selected).to(device),
            torch.FloatTensor(x_val_selected).to(device),
            torch.FloatTensor(x_test_selected).to(device))


# 主函数
def main():
    # 设置随机种子以确保可重复性
    torch.manual_seed(42)
    np.random.seed(42)

    results = {
        'C-index': [], 'IBS': [], 'INBLL': [],
        'MSE_log': [], 'MSE_T': [], 'MAE': []
    }

    # 数据加载
    print("加载数据...")
    traindata = pd.read_excel("/home/chunlin/Images/Clinical_Information/Splitdataset/trainset0.xlsx")
    PET = pd.read_csv("/home/chunlin/Images/Features/CT_features.csv")
    data = PET[PET['PatientID'].isin(traindata['PatientID'])]

    print(f"训练数据形状: {data.shape}")

    for i in range(5):  # 减少到5次运行以节省时间
        print(f"\n=== 运行 {i + 1}/5 ===")

        # 数据分割
        data_train, data_val = train_test_split(data, test_size=0.2, random_state=42 + i)
        test_data = PET[~PET['PatientID'].isin(traindata['PatientID'])]

        # 特征和目标分离
        x_train = data_train.drop(columns=['PatientID', 'RFS', 'Relapse']).values
        x_valid = data_val.drop(columns=['PatientID', 'RFS', 'Relapse']).values
        x_test = test_data.drop(columns=['PatientID', 'RFS', 'Relapse']).values

        t_test = test_data['RFS'].values
        e_test = test_data['Relapse'].values

        # 特征预处理
        x_train_tensor, x_val_tensor, x_test_tensor = preprocess_features(
            x_train, x_valid, x_test, feature_selection=None, k_features=50
        )

        # 目标变量
        t_train = torch.tensor(data_train['RFS'].values, dtype=torch.float32).to(device)
        e_train = torch.tensor(data_train['Relapse'].values, dtype=torch.float32).to(device)
        t_val = torch.tensor(data_val['RFS'].values, dtype=torch.float32).to(device)
        e_val = torch.tensor(data_val['Relapse'].values, dtype=torch.float32).to(device)

        # 数据加载器
        batch_size = 64  # 更小的batch size
        train_dataset = TensorDataset(x_train_tensor, t_train, e_train)
        val_dataset = TensorDataset(x_val_tensor, t_val, e_val)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        in_features = x_train_tensor.shape[1]
        print(f"输入特征维度: {in_features}")

        # 模型配置 - 使用非常保守的参数
        model = OptimizedSimpleLognormalNet(
            num_cont_features=in_features,
            layer_sizes=[32,32],  # 单层，更小的隐藏单元
            dropout_rate=0.4,  # 更高的dropout
            activation_name='relu',
            use_batch_norm=True
        ).to(device)

        # 优化器配置
        lr = 0.1  # 更低的学习率
        weight_decay = 1e-4  # 权重衰减
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )

        # 训练循环
        early_stopping = False
        best_loss = float('inf')
        counter = 0
        patience = 20

        print("开始训练...")
        for epoch in range(300):  # 减少训练轮数
            model.train()
            train_losses = []

            for x_batch, t_batch, e_batch in train_loader:
                mu, sigma = model(x_batch)
                loss = Lognormal_loss(mu, sigma, t_batch, e_batch)
                train_losses.append(loss.item())

                optimizer.zero_grad()
                loss.backward()
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            train_loss = np.mean(train_losses)

            # 验证
            model.eval()
            val_losses = []
            with torch.no_grad():
                for x_val_batch, t_val_batch, e_val_batch in val_loader:
                    mu_val, sigma_val = model(x_val_batch)
                    val_loss = Lognormal_loss(mu_val, sigma_val, t_val_batch, e_val_batch).item()
                    val_losses.append(val_loss)

            vloss = np.mean(val_losses)
            scheduler.step(vloss)

            if vloss < best_loss:
                best_loss = vloss
                torch.save(model.state_dict(), 'best_model.pth')
                counter = 0
            else:
                counter += 1
                if counter >= patience:
                    print(f"早停在第 {epoch + 1} 轮")
                    early_stopping = True
                    break

            if (epoch + 1) % 20 == 0:
                print(f"轮次 {epoch + 1}: 训练损失={train_loss:.4f}, 验证损失={vloss:.4f}")

            if early_stopping:
                break

        # 评估模型
        print("评估模型...")
        model.load_state_dict(torch.load('best_model.pth'))
        model.eval()
        with torch.no_grad():
            mu, hat_sigma = model(x_test_tensor)

        mu_np = mu.cpu().numpy()
        hat_sigma_np = hat_sigma.cpu().numpy()

        # 计算生存函数
        t_grid = np.linspace(0.001, t_test.max(), 100)
        survival_probs = np.zeros((len(mu_np), len(t_grid)))

        for i in range(len(mu_np)):
            survival_probs[i] = 1 - norm.cdf((np.log(t_grid) - mu_np[i]) / hat_sigma_np)

        surv_df = pd.DataFrame(survival_probs.T, index=t_grid)
        evaluator = EvalSurv(surv_df, t_test, e_test, censor_surv="km")
        time_grid = np.linspace(t_test.min(), t_test.max(), 100)

        # 计算指标
        c_index = evaluator.concordance_td()
        ibs = evaluator.integrated_brier_score(time_grid)
        inbll = evaluator.integrated_nbll(time_grid)

        # 只对事件样本计算回归指标
        event_mask = (e_test == 1)
        if np.sum(event_mask) > 0:
            MSE_Log = np.mean((mu_np[event_mask] - np.log(t_test[event_mask])) ** 2)
            time_expect = np.exp(mu_np + hat_sigma_np ** 2 / 2)
            MSE_T = np.mean((time_expect[event_mask] - t_test[event_mask]) ** 2)
            MAE = np.mean(np.abs(time_expect[event_mask] - t_test[event_mask]))
        else:
            MSE_Log = MSE_T = MAE = np.nan

        # 存储结果
        results['C-index'].append(c_index)
        results['IBS'].append(ibs)
        results['INBLL'].append(inbll)
        results['MSE_log'].append(MSE_Log)
        results['MSE_T'].append(MSE_T)
        results['MAE'].append(MAE)

        print(f"运行 {i + 1}: C-index={c_index:.4f}, IBS={ibs:.4f}, MAE={MAE:.2f}")

    # 结果汇总
    print("\n=== 最终结果 ===")
    df_results = pd.DataFrame(results)

    for metric in results:
        valid_values = [x for x in results[metric] if not np.isnan(x)]
        if valid_values:
            mean_val = np.mean(valid_values)
            std_val = np.std(valid_values)
            print(f"{metric}: {mean_val:.4f} ± {std_val:.4f}")
        else:
            print(f"{metric}: 无有效值")

    # 保存结果
   # df_results.to_excel('lognormal_results_simple.xlsx', index=False)
    print("结果已保存到 'lognormal_results_simple.xlsx'")


if __name__ == '__main__':
    main()