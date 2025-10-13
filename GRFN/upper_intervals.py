from scipy.stats import norm
from sklearn.datasets import fetch_openml

from GRFN.Belint import Belint
from GRFN.Pl import Pl

import numpy as np
#Computation of prediction intervals from a trained ENNreg model
#computes probabilistic and belief prediction intervals from a prediction object
#' returned by function \code{\link{predict.ENNreg}}.

def coverage(INT, y,label):
    n=len(y)
    z=0
    for i in range(n):

        z+=((y[i] >= INT[i, 0]) & (y[i] <= INT[i, 1])).astype(int)

 #   z=(y >= INT[:, 0]) & (y <= INT[:, 1])
    cov=z/n
    return cov


def intervals(x,mut, sig,h,level, yt,label): # pred means Prediction object returned by function \code{\link{predict.ENNreg}}.
    p = level


    nt = len(mut)

    # Probabilistic intervals

    L = mut + sig * norm.ppf((1 - p) / 2)
    U = mut - sig * norm.ppf((1 - p) / 2)

    INTP =np.array([L,U]).T
#    print(INTP)


    # Belief intervals
    INTBel = np.zeros((nt,2)) #{Matrix (n,2) of belief prediction intervals.}

    Pl_Bel = 0.0

    for i in range(nt):
       # print(Pl(-np.inf,mut[i], mut[i],sig,h))
        INTBel[i] = np.array([-np.inf,Pl(-np.inf,mut[i], mut[i],sig,h).item()])
       # print(INTBel)

        Pl_Bel+= Pl(INTBel[i, 0], INTBel[i, 1], mut[i],sig,h)
     #   print(Pl_Bel)
    Pl_Bel/=nt #{Mean plausibility of the belief intervals.}


    if yt is not None:
        coverage_P = coverage(INTP, yt,label) #{Estimated coverage rate of the probabilistic intervals (if yt is provided).}
        coverage_Bel = coverage(INTBel, yt,label) #{Estimated coverage rate of the belief intervals (if yt is provided).}
    else:
        coverage_P = None
        coverage_Bel = None

    return {
        'INTP': INTP,
        'INTBel': INTBel,
        'coverage_P': coverage_P,
        'coverage_Bel': coverage_Bel,
        'Pl_Bel': Pl_Bel
    }


