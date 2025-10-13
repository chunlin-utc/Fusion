import numpy as np
from matplotlib import pyplot as plt

from scipy.stats import norm
from sympy.abc import sigma

from random_fuzzy_set import gaussian_random_fuzzy_number


def contour_function(x,mu,sigma,h):
    if h==0:
        pl=1
    else:
        variance=sigma**2
        denom=1+variance*h
        part1=1/np.sqrt(denom)
        numerator=h*(x-mu)**2
        expo=np.exp(-numerator/(2*denom))
        pl=part1*expo
    return pl

def belief_interval(x,y,mu, sigma,h ):
    variance=sigma**2
    sigma1 = sigma * np.sqrt(1 + h * variance)
    epsi = variance * h


    y_standard=norm.cdf(y,mu,sigma)
    x_standard=norm.cdf(x,mu,sigma)
    A=y_standard-x_standard

    pl_x = contour_function(x, mu, sigma, h)
    pl_y = contour_function(y, mu, sigma, h)

    x_standard1 = norm.cdf(x, mu, sigma1)
    y_standard1 = norm.cdf(y, mu, sigma1)

    if epsi==1:
        B=pl_x*(norm.cdf(y*(1+epsi)/2,mu,sigma1)-x_standard1)
        C=pl_y*(y_standard1-norm.cdf(x*(1+epsi)/2,mu,sigma1))
    else:
        mean_standard=norm.cdf(x * (1 - epsi) / 2 + y * (1 + epsi) / 2,mu,sigma1)
        #mean_standard = norm.cdf((x+y)/2, mu, sigma1) from another paper
        B=pl_x*(mean_standard-x_standard1)
        mean_standard1 = norm.cdf(x * (1 + epsi) / 2 + y * (1 - epsi) / 2, mu, sigma1)

        C=pl_y * (y_standard1 - mean_standard1)

    bel=A-B-C


    return bel



def plausibility_interval( x,y,mu, sigma,h):

    variance=sigma**2
    sigma1 = sigma * np.sqrt(1 + h * variance)

    pl_x=contour_function(x, mu, sigma, h)
    pl_y=contour_function(y, mu, sigma, h)
    x_standard=norm.cdf(x,mu,sigma)
    y_standard=norm.cdf(y,mu,sigma)

    x_standard1=norm.cdf(x,mu,sigma1)

    y_standard1=norm.cdf(y,mu,sigma1)
    Pl=y_standard-x_standard+pl_x*x_standard1+pl_y*(1-y_standard1)
    return Pl


def main():
    x=np.linspace(-5,8,200)
    size=10
    z = gaussian_random_fuzzy_number(x, 0, 0.2, 0.5, size)
    z1 = gaussian_random_fuzzy_number(x, 5, 1, 5, size)
    for i in range(size):  # Plot 5 random membership degrees
        plt.plot(x, z[i], color='red')
        plt.plot(x, z1[i], color='blue')
    contour_function1=contour_function(x,0,0.2,0.5)
    contour_function2=contour_function(x,5,1,5)
    plt.plot(x,contour_function1,color='green')
    plt.plot(x,contour_function2,color='green')

    low_cdf=belief_interval(-np.inf,x,0,0.2,0.5)
    upp_cdf=plausibility_interval(-np.inf,x,0,0.2,0.5)
    plt.plot(x,low_cdf,color='red',linestyle='--')
    plt.plot(x,upp_cdf,color='red',linestyle='--')

    lower_cdf1=belief_interval(-np.inf,x,5,1,5)
    upper_cdf1=plausibility_interval(-np.inf,x,5,1,5)
    plt.plot(x,lower_cdf1,color='blue',linestyle='--')
    plt.plot(x,upper_cdf1,color='blue',linestyle='--')

    plt.show()

if __name__ == '__main__':
  #  main()

    print(belief_interval(1,2,2,1,2))

