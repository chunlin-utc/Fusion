import numpy as np
from scipy.stats import norm

from GRFN.pl_contour import pl_contour


def Pl(x, y, mu, sig,h):
    """
    计算给定 GRFN 对区间 [x, y] 的 plausibility（似然性）值。

    参数：
      x: torch.Tensor 或标量，区间下界。
      y: torch.Tensor 或标量，区间上界。
      GRFN: dict，包含 "mu", "sig", "h"（Gaussian random fuzzy number）。

    返回：
      torch.Tensor，表示区间 [x, y] 的似然性。

    实现公式：
      sig1 = sig * sqrt(h*sig^2 + 1)
      A = pnorm(y, mu, sig) - pnorm(x, mu, sig)
      B = pl_contour(x, GRFN) * pnorm(x, mu, sig1)
      C = pl_contour(y, GRFN) * (1 - pnorm(y, mu, sig1))
      pl = A + B + C
    """
    # 转换 GRFN 参数为 tensor

    # 计算 sig1
    sig1 = sig * np.sqrt(h * (sig ** 2) + 1)

    # 使用 torch.distributions.Normal 计算正态分布的 CDF（相当于 R 中的 pnorm）
    normal_main = norm(mu, sig)
    normal_sig1 = norm(mu, sig1)

    A = normal_main.cdf(y) - normal_main.cdf(x)
    B = pl_contour(x, mu,sig,h) * normal_sig1.cdf(x)
    C = pl_contour(y, mu,sig,h) * (1 - normal_sig1.cdf(y))

    pl_value = A + B + C
    return pl_value

