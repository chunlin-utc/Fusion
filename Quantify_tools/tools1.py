import torch

from Newsigma.LognormalLoss import Lognormal_loss


def compute_samplewise_grads(model, x_batch,x1):
    mu, sigma = model(x_batch,x1)  # shape [N, 1] or [N]
    params = [p for p in model.parameters() if p.requires_grad]

    grads_mu = []
    grads_sigma = []

    for i in range(mu.shape[0]):
        # 取单个样本的 mu_i, sigma_i
        mu_i = mu[i]
        sigma_i = sigma[i]

        # ∂mu_i/∂w
        grad_mu_i = torch.autograd.grad(mu_i, params, retain_graph=True)
        grad_mu_i = torch.cat([g.reshape(-1) for g in grad_mu_i])
        grads_mu.append(grad_mu_i)

        # ∂sigma_i/∂w
        grad_sigma_i = torch.autograd.grad(sigma_i, params, retain_graph=True)
        grad_sigma_i = torch.cat([g.reshape(-1) for g in grad_sigma_i])
        grads_sigma.append(grad_sigma_i)

    grads_mu = torch.stack(grads_mu)       # shape [N, num_params]
    grads_sigma = torch.stack(grads_sigma) # shape [N, num_params]

    return grads_mu, grads_sigma



import torch
def _flatten_tensors(tensor_list):
    flat = torch.cat([t.reshape(-1) for t in tensor_list])
    shapes = [t.shape for t in tensor_list]
    sizes = [t.numel() for t in tensor_list]
    return flat, sizes, shapes

def _unflatten_vector(flat, sizes, shapes, device=None):
    parts = []
    idx = 0
    for s, sh in zip(sizes, shapes):
        part = flat[idx:idx+s].view(sh).to(device)
        parts.append(part)
        idx += s
    return parts

def hvp_from_loss(loss, params, v_flat):
    grad_list = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True)
    _, sizes, shapes = _flatten_tensors(params)
    v_parts = _unflatten_vector(v_flat, sizes, shapes, device=v_flat.device)

    Hv_parts = torch.autograd.grad(
        grad_list,
        params,
        grad_outputs=v_parts,
        retain_graph=True
    )

    Hv_flat = torch.cat([h.reshape(-1) for h in Hv_parts])
    return Hv_flat

def solve_hessian_linear_system_adaptive_debug(model, x_batch,x1, t_batch, e_batch, a_flat,
                                                lambda_init=1e-6, lambda_factor=4,
                                                lambda_max=1e3, cg_tol=1e-3, cg_maxiter=500,
                                                verbose=True):
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]

    # 前向计算 loss（保留计算图）
    mu, sigma = model(x_batch,x1)
    loss = Lognormal_loss(mu, sigma, t_batch, e_batch)
    torch.autograd.grad(loss, params, create_graph=True)

    flat_params, sizes, shapes = _flatten_tensors(params)

    def A_mv(v_flat, lam):
        Hv = hvp_from_loss(loss, params, v_flat)
        return Hv + lam * v_flat

    b = a_flat.to(device)
    lam = lambda_init

    for adapt_iter in range(20):  # 最多尝试 10 次调整 λ
        if verbose:
            print(f"[λ调整] 第 {adapt_iter+1} 次尝试: λ = {lam}")

        x = torch.zeros_like(b, device=device)
        r = b.clone()
        p = r.clone()
        rsold = torch.dot(r, r)

        for i in range(cg_maxiter):
            Ap = A_mv(p, lam)
            alpha = rsold / (torch.dot(p, Ap) + 1e-16)
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.dot(r, r)
            if torch.sqrt(rsnew) < cg_tol:
                if verbose:
                    print(f"  CG 收敛: iter = {i+1}, res_norm = {torch.sqrt(rsnew).item():.6f}")
                break
            p = r + (rsnew / (rsold + 1e-16)) * p
            rsold = rsnew

        a_dot_x = torch.dot(a_flat.to(device), x).item()
        if verbose:
            print(f"  aᵀx = {a_dot_x:.6f}, cg_iters = {i+1}, res_norm = {torch.sqrt(rsnew).item():.6f}")

        # 检查收敛性和正定性
        if a_dot_x > 0 and torch.sqrt(rsnew) < cg_tol:
            if verbose:
                print(f"✅ 找到合适 λ = {lam}")
            return x.detach(), a_dot_x, {'cg_iters': i+1, 'res_norm': torch.sqrt(rsnew).item(), 'lambda': lam}

        # 如果不满足，增大 λ 并重试
        lam *= lambda_factor
        if lam > lambda_max:
            if verbose:
                print(f"⚠️ λ 超过最大值 {lambda_max}, 停止调整")
            break

    # 如果自适应失败，返回最后一次结果
    if verbose:
        print(f"❌ 未找到合适 λ，使用 λ = {lam}")
    return x.detach(), a_dot_x, {'cg_iters': i+1, 'res_norm': torch.sqrt(rsnew).item(), 'lambda': lam}
