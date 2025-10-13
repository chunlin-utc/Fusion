import numpy as np
import torch

def compute_gradients_per_sample(model, x_data):
    """
    对每个样本计算 mu = f(x) 对模型参数 w 的梯度，即 g(x)。
    返回一个 tensor，大小为 [N, num_params]
    """
    model.eval()
    gradients = []
    mux=[]
    sigma=[]
    for i in range(x_data.shape[0]):
        model.zero_grad()
        x_i = x_data[i].unsqueeze(0)  # shape [1, D]
        mu_i, _ = model(x_i)          # shape [1]
        mu_i = mu_i.squeeze()
        mu_i.backward(retain_graph=True)

        grads = []
        for param in model.network.parameters():
            if param.requires_grad and param.grad is not None:
                grads.append(param.grad.view(-1))
        g_xi = torch.cat(grads)  # shape [num_params]
        gradients.append(g_xi.detach().cpu().numpy()) # detach for safety
        mux.append(mu_i.detach().cpu().numpy())
        sigma.append(_.detach().cpu().numpy())


    return np.stack(gradients),np.stack(mux),np.stack(sigma)  # shape [N, num_params]
