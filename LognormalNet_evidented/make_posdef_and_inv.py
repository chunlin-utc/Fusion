import numpy as np

def make_posdef_and_inv(H, eps=1e-6, max_iter=10):
    """
    如果 H 不满秩或不是正定矩阵，就在对角线上加 eps*I 修正
    最多迭代 max_iter 次
    """
    # 先对称化，避免数值误差
    H = 0.5 * (H + H.T)

    # 检查是否满秩
    if np.linalg.matrix_rank(H) < H.shape[0]:
        print("⚠️ H is singular or near-singular")

    # 逐步尝试加大 eps，直到正定
    I = np.eye(H.shape[0])
    for k in range(max_iter):
        try:
            # 尝试 Cholesky 分解
            np.linalg.cholesky(H)
            print("✅ H is positive definite (after correction)" if k > 0 else "✅ H is already positive definite")
            return H, np.linalg.inv(H)
        except np.linalg.LinAlgError:
            min_eig=np.min(np.linalg.eigvalsh(H))
            if min_eig<=0:
                eps_add=max(eps,-min_eig+1e-8)
            else:
                eps_add=eps
            # 加强正则化
            H = H + eps * I
            eps =eps_add # 每次增大 eps
            continue

    raise ValueError("❌ Cannot make H positive definite after max_iter corrections")
