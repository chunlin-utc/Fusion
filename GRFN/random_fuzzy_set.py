import numpy as np
from matplotlib import pyplot as plt

from GRFN.Gaussian_fuzzy_number import gaussian_fuzzy_number


def gaussian_random_fuzzy_number(x_values,mu,sigma,h,size=100000):

    M_samples= np.random.normal(mu, sigma, size)

# Create an array of x values


# Compute the membership degrees for each sample M
    membership_degrees = np.array([gaussian_fuzzy_number( x_values,M, h) for M in M_samples])

    return membership_degrees

if __name__ == '__main__':
    x= np.linspace(-3,10,100)
    t=gaussian_random_fuzzy_number(x,3,5,0.5,10)
    for i in range(len(t)):
        plt.plot(x,t[i],linestyle='--',color='black')
    t=t.mean(axis=0)
    plt.plot(x,t,color='red',linewidth=2)
    plt.show()