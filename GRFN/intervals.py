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
    uncensored_n=0
    for i in range(n):
        if label[i]==1:
            z+=((y[i] >= INT[i, 0]) & (y[i] <= INT[i, 1])).astype(int)
            uncensored_n+=1
    print("z, uncensored", z, uncensored_n)
    cov=z/uncensored_n
    return cov


def intervals(mut, sig,h,level, yt,label): # pred means Prediction object returned by function \code{\link{predict.ENNreg}}.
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
    number=0
    for i in range(nt):
        if label[i]==1:
            INTBel[i] = Belint(p, mut[i],sig[i],h[i])

            Pl_Bel+= Pl(INTBel[i, 0], INTBel[i, 1], mut[i],sig[i],h[i])
            number+=1

    Pl_Bel/=number #{Mean plausibility of the belief intervals.}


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


