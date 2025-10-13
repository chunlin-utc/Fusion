import torch

from Newsigma.LognormalLoss import Lognormal_loss


def compute_information_matrix(model, x_batch, t_batch, e_batch):
    model.eval()
    for p in model.parameters():
        p.requires_grad = True

    mu, sigma = model(x_batch)

    loss = Lognormal_loss(mu, sigma, t_batch, e_batch)

    # 收集 w（网络参数）和 log_sigma
    weights = [p for name, p in model.named_parameters() if name != "log_sigma"]
    # w_flat = torch.cat([p.view(-1) for p in weights])

    log_sigma = model.log_sigma  # scalar param



    # --------- 一阶导数 ---------
    grad_w = torch.autograd.grad(loss, weights, create_graph=True)

    grad_w_flat = torch.cat([g.contiguous().view(-1) for g in grad_w])  # ∂ℓ/∂w
    grad_sigma = torch.autograd.grad(loss, log_sigma, create_graph=True)[0]  # ∂ℓ/∂σ
    # --------- 二阶导数 ---------
    # H: d²ℓ/dw²
    H_rows = []
    for g in grad_w_flat:
        grad2 = torch.autograd.grad(g, weights, retain_graph=True)
        grad2_flat = torch.cat([g2.view(-1) for g2 in grad2])
        H_rows.append(grad2_flat)
    H = torch.stack(H_rows)


    # v: d²ℓ/dw dσ
    v = torch.autograd.grad(grad_sigma, weights, retain_graph=True)
    v = torch.cat([g.view(-1) for g in v])


    # a: d²ℓ/dσ²
    a = torch.autograd.grad(grad_sigma, log_sigma, retain_graph=True)[0]

    # 取负，符合 Fisher 信息矩阵定义
    H = H.detach().cpu().numpy()
    v = v.detach().cpu().numpy()
    a = a.detach().cpu().numpy()

    # 拼接信息矩阵

    return H, v, a
