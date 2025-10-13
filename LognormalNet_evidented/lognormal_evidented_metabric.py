import numpy as np
import pandas as pd
import torch

from pycox.evaluation import EvalSurv

from scipy.stats import norm




from torch.utils.data import TensorDataset, DataLoader
from sklearn_pandas import DataFrameMapper
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PowerTransformer

from LognormalNet_evidented.Predict_RFS import plot_Predict_RFS
from LognormalNet_evidented.compute_information_matrix import compute_information_matrix
from LognormalNet_evidented.plot_calibration_curves import plot_Calibration_curve
from Models.LognormalLoss import Lognormal_loss
from Models.LognormalNet_metabric import LognormalNet
from tools.compute_g_x0 import compute_gradients_per_sample
from tools.make_posdef_and_inv import make_posdef_and_inv

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

if __name__ == '__main__':

    data_train = pd.read_excel('/home/chunlin/metabric_splitset/metabric_trainset.xlsx')
    data_val = pd.read_excel('/home/chunlin/metabric_splitset/metabric_validset.xlsx')
    test_data = pd.read_excel('/home/chunlin/metabric_splitset/metabric_testset.xlsx')


    # 转为 Tensor

    cols_leave = ['x4', 'x5', 'x6', 'x7']
    cols_standardize = ['x0', 'x1', 'x2', 'x3', 'x8']

    standardize = [([col], StandardScaler()) for col in cols_standardize]
    leave = [(col, None) for col in cols_leave]
    x_mapper = DataFrameMapper(standardize + leave)

    x_train = x_mapper.fit_transform(data_train).astype('float32')
    x_val = x_mapper.transform(data_val).astype('float32')
    x_test = x_mapper.transform(test_data).astype('float32')

    x_train = torch.tensor(x_train, dtype=torch.float32).to(device)
    t_train = torch.tensor(np.array(data_train['duration']), dtype=torch.float32).to(device)
    e_train = torch.tensor(np.array(data_train['event']), dtype=torch.float32).to(device)
    x_test = torch.tensor(x_test, dtype=torch.float32).to(device)

    x_val = torch.tensor(x_val, dtype=torch.float32).to(device)
    t_val = torch.tensor(np.array(data_val['duration']), dtype=torch.float32).to(device)
    e_val = torch.tensor(np.array(data_val['event']), dtype=torch.float32).to(device)

    t_test = np.array(np.array(test_data['duration']))
    e_test = np.array(test_data['event'])

    train_dataset = TensorDataset(x_train, t_train, e_train)
    val_dataset = TensorDataset(x_val, t_val, e_val)

    batch_size=256
    lr = 0.1
    dropout = 0.1

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    model = LognormalNet(input_dim=x_train.shape[1], layer_sizes=[128], dropout_rate=dropout, activation_name='elu').to(
        device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss = float('inf')
    num = 0
    early_stopping = False
    for epoch in range(500):
        model.train()
        total_loss = 0
        for x_t, t_t, e_t in train_loader:
            mu, hat_sigma = model(x_t)
            loss = Lognormal_loss(mu, hat_sigma, t_t, e_t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_losses = []
            for x_val_l, t_val_l, e_val_l in val_loader:
                mu_val, sigma_val = model(x_val_l)
                val_loss = Lognormal_loss(mu_val, sigma_val, t_val_l, e_val_l).item()
                val_losses.append(val_loss)
            vloss = np.mean(val_losses)
            if vloss < best_loss:
                best_loss = vloss
                counter = 0
                torch.save(model.state_dict(), 'lognormal_linear_best_model2.pth')
            else:
                counter += 1
                if counter >= 20:
                    early_stopping = True
                    #     print(f"Early stopping triggered after {epoch + 1} epochs.", loss)
                    break

        if early_stopping:
            break

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}, vLoss: {vloss:.4f}, hat_sigma: {hat_sigma.item():.4f}")

    model.load_state_dict(torch.load('lognormal_linear_best_model2.pth'))





    H, v, a = compute_information_matrix(model, x_train, t_train, e_train)
    # a = a * x_train.shape[0]
    # H = H * x_train.shape[0]
    # v = v * x_train.shape[0]
    I_lam = np.block([[H, v.reshape(-1, 1)],
                      [v.reshape(1, -1), a.reshape(1, 1)]])
    newI, I_inv = make_posdef_and_inv(I_lam, eps=1e-6, max_iter=10)
    print(I_inv.max(), I_inv.min())
    size = H.shape[0]
    newH = newI[:size, :size]
    newa = newI[size, size]

    H_inv = np.linalg.inv(newH)
    c = newa - v.T @ (H_inv @ v)
    C = newH - np.outer(v, v) / newa
    C_inv = np.linalg.inv(C)


    x0 = x_test[0].unsqueeze(0)  # shape: (1, input_dim)

    # 设置模型为评估模式，并禁用 dropout/batchnorm 随机性


    g,mu,hat_sigma=compute_gradients_per_sample(model,x_test)


    t_train = t_train.detach().cpu().numpy()
    t = np.linspace(t_train.min(), t_train.max(), 100)
    s = np.array(np.random.randn(len(mu), len(t)))
    for i in range(len(mu)):
        s[i] = 1 - norm.cdf(np.log(t), mu[i].reshape(-1, 1), hat_sigma[0].reshape(-1, 1))
    surv = pd.DataFrame(s.T, index=t)
    # ev = EvalSurv(surv, t_test, e_test, censor_surv="km")
    #
    # time_grid = np.linspace(t_test.min(), t_test.max(), 100)
    ev = EvalSurv(surv, t_test, e_test, censor_surv="km")

    time_grid = np.linspace(t_test.min(), t_test.max(), 100)
    print(ev.concordance_td(), ev.integrated_brier_score(time_grid), ev.integrated_nbll(time_grid))


    print(g.shape,mu.shape,hat_sigma.shape)
    g_x0=g[0]
    print(g_x0.shape)

    alpha = g_x0.T @ C_inv @ g_x0
    gamma = -2 * g_x0.T @ H_inv @ v / c



    # mu = mu.detach().cpu().numpy()
    # sigma = sigma.detach().cpu().numpy()

   # plot_Predict_RFS(mu[0], alpha, hat_sigma[0], gamma, c)
    test_size = x_test.shape[0]

    alpha_x = np.zeros((test_size, 1))


    for i in range(test_size):
        alpha_x[i] = g[i].T @ C_inv @ g[i]

    h_approx = 1.0/(alpha_x+1/c)
    print((h_approx<0).any())


    #plot_Calibration_curve(mu,hat_sigma,h_approx,np.log(np.maximum(t_test,1e-10)),e_test)



