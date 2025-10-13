import numpy as np
from scipy.optimize import root_scalar
from scipy.stats import norm

from GRFN.Bel import Bel


#Finds a belief interval centered on mu for a Gaussian random fuzzy number
#{Belint} find an interval of the form [mu-r,mu+r] with specified degree of belief
# for a Gaussian random fuzzy number.

def Belint(level, mu,sig,h): # Belief interval
    alpha = level

    # 计算初始区间 [a, b]
    a = -sig * norm.ppf((1 - alpha) / 2)

    b = 2 * a

 #   print("initial",a, b)

    # 扩展区间直到 Bel(mu - b, mu + b) >= alpha
    while Bel(mu - b, mu + b, mu,sig,h) < alpha:
        b *= 2

    # 使用 root_scalar 找到满足 Bel(mu - r, mu + r) = alpha 的 r
    def equation(r):
        return Bel(mu - r, mu + r, mu,sig,h) - alpha

#print("final",a,b)

    res = root_scalar(equation, bracket=[a.item(), b.item()])  #在区间内求解方程的根
    r = res.root
   # print("r",r)

    return np.array([mu - r, mu + r])

