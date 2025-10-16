import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def hessian_vector_product(loss, model, v):

    params = [p for p in model.parameters() if p.requires_grad]
    grad = torch.autograd.grad(loss, params, create_graph=True)
    grad_flat = torch.cat([g.contiguous().view(-1) for g in grad])
    hvp = torch.autograd.grad(grad_flat, params, grad_outputs=v, retain_graph=True)
    hvp_flat = torch.cat([h.contiguous().view(-1) for h in hvp])
    return hvp_flat

# 低秩近似（仅保存U和lambda，不保存H_inv）
def low_rank_hessian_factors(loss, model, k=50, n_iter=20):
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    Vs = []
    lambdas = []
    v = torch.randn(n_params).to(device)
    v = v / torch.norm(v)

    for _ in range(k):
        for _ in range(n_iter):
            Hv = hessian_vector_product(loss, model, v)
            v = Hv / (torch.norm(Hv) + 1e-12)
        lam = (v @ hessian_vector_product(loss, model, v)).item()
        lambdas.append(lam)
        Vs.append(v.clone())
        # 正交化
        for u in Vs[:-1]:
            v -= (u @ v) * u
        v = v / (torch.norm(v) + 1e-12)

    U = torch.stack(Vs, dim=1).to(device)  # [n_params, k]
    Lambda_inv = 1.0 / (torch.tensor(lambdas,device=device) + 1e-12)
    return U, Lambda_inv

# 隐式乘法：y = H_inv_approx @ v
def h_inv_approx_mul(v, U, Lambda_inv, eps=1e-6,scale=1):
    proj = U.T @ v                          # shape [k]
    weighted =scale* Lambda_inv * proj            # Λ⁻¹ Uᵀ v
    return U @ weighted + eps * v           # U Λ⁻¹ Uᵀ v + εv

# gamma/C/D 计算
def compute_gamma_C_D_lowrank(loss, model, gradmu_list, gradsigma_list, k=50):
    U, Lambda_inv = low_rank_hessian_factors(loss, model, k=k)
    gamma_list, C_list, D_list = [], [], []

    for gmu, gsig in zip(gradmu_list, gradsigma_list):
        gmu=gmu.to(device)
        gsig=gsig.to(device)
        x = gmu @ h_inv_approx_mul(gmu, U, Lambda_inv)
        z = gsig @ h_inv_approx_mul(gsig, U, Lambda_inv)
        gamma_list.append(x.detach().cpu().numpy())
        C_list.append(z.detach().cpu().numpy())

    return gamma_list, C_list