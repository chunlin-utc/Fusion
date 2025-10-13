import numpy as np


def pl_contour(x, mu, sig,h):
    """
    计算 Gaussian random fuzzy number 的等高线函数值。

    参数：
      x: torch.Tensor，横坐标（可以是向量）
      GRFN: dict，包含键 "mu", "sig", "h"

    返回：
      torch.Tensor，与 x 同形状，表示对应的 pl_contour 值。
    """
    if h == 0:
        return np.ones_like(x)
    else:
        Z2 = h * (sig ** 2) + 1

        return 1 / np.sqrt(Z2) * np.exp(-0.5 * h * ((x - mu) ** 2) / Z2)