import numpy as np
from scipy.stats import norm

from GRFN.pl_contour import pl_contour


def Bel(x, y, mu, sig,h):
    """
    计算区间 [x, y] 的信念程度（degree of belief），对应于给定的 Gaussian random fuzzy number。

    """

    # 计算 sig1 和 epsi
    sig1 = sig * np.sqrt(h * (sig ** 2) + 1)
    epsi = h * (sig ** 2)

    # 使用 np.distributions.Normal 计算正态分布的累积分布函数
    normal_main = norm(mu, sig)
    A = normal_main.cdf(y) - normal_main.cdf(x)

    normal_sig1 = norm(mu, sig1)

    # 为避免浮点数精度问题，这里使用一个容差判断 epsi 是否等于1
    if abs(epsi - 1) < 1e-6:
        B = pl_contour(x, mu,sig,h) * (normal_sig1.cdf(y * (1 + epsi) / 2) - normal_sig1.cdf(x))
        C = pl_contour(y, mu,sig,h) * (normal_sig1.cdf(y) - normal_sig1.cdf(x * (1 + epsi) / 2))
    else:
        B = pl_contour(x, mu,sig,h) * (normal_sig1.cdf(x * (1 - epsi) / 2 + y * (1 + epsi) / 2) - normal_sig1.cdf(x))
        C = pl_contour(y, mu,sig,h) * (normal_sig1.cdf(y) - normal_sig1.cdf(x * (1 + epsi) / 2 + y * (1 - epsi) / 2))

    # 信念值 bel = max(0, A - B - C)
    bel = np.maximum(A - B - C, 0.0)
    return bel


