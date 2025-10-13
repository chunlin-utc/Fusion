import numpy as np
from matplotlib import pyplot as plt

from scipy.stats import norm

from GRFN.random_fuzzy_set import gaussian_random_fuzzy_number


def contour_function(x,mu,sigma,h):
    variance=sigma**2
    denom=1+variance*h
    part1=1/np.sqrt(denom)
    numerator=h*(x-mu)**2
    expo=np.exp(-numerator/(2*denom))
    pl=part1*expo
    return pl

def belief_interval(mu, sigma,h, x,y):
    variance=sigma**2
    y_standard=norm.cdf((y-mu)/sigma)
    x_standard=norm.cdf((x-mu)/sigma)
    sigma1=sigma*np.sqrt(1+h*variance)
    mean_standard=norm.cdf(((x+y)/2-mu)/sigma1)
    pl_x=contour_function(x, mu, sigma, h)
    pl_y=contour_function(y, mu, sigma, h)
    x_standard1=norm.cdf((x-mu)/sigma1)
    y_standard1=norm.cdf((y-mu)/sigma1)
    bel=(y_standard-x_standard-pl_x*(mean_standard-x_standard1)-
         pl_y*(y_standard1-x_standard1))
    return bel

def Plausibility_interval(mu, sigma,h, x,y):

    variance=sigma**2
    pl_x=contour_function(x, mu, sigma, h)
    pl_y=contour_function(y, mu, sigma, h)
    x_standard=norm.cdf((x-mu)/sigma)
    y_standard=norm.cdf((y-mu)/sigma)
    sigma1=sigma*np.sqrt(1+h*variance)
    x_standard1=norm.cdf((x-mu)/sigma1)
    y_standard1=norm.cdf((y-mu)/sigma1)
    Pl=y_standard-x_standard+pl_x*x_standard1+pl_y*(1-y_standard1)
    return Pl

def upper_cdf(x, mu, sigma,h):
    bel=lower_cdf(x,mu,sigma,h)
    pl=contour_function(x,mu,sigma,h)
    results=bel+pl
    return results

def lower_cdf(x, mu, sigma,h):

    variance=sigma**2
    sigma1=sigma*np.sqrt(1+h*variance)
    x_standard=norm.cdf((x-mu)/sigma)
    x_standard1=norm.cdf((x-mu)/sigma1)
    pl=contour_function(x,mu,sigma,h)
    Bel=x_standard-pl*x_standard1
    return Bel

def lower_expectation(mu, sigma,h):
    variance=sigma**2
    new_h=1/np.sqrt(h)
    part1=norm.pdf(new_h)-new_h*(1-norm.cdf(new_h))
    expo=np.exp(mu+variance/2+1/(2*h))
    expect=np.sqrt(2*np.pi)*expo*part1
    return expect


def upper_expectation(mu, sigma,h):
    variance=sigma**2
    new_h=1/np.sqrt(h)
    part1=norm.pdf(new_h)+new_h*norm.cdf(new_h)
    expo=np.exp(mu+variance/2+1/(2*h))
    expect=np.sqrt(2*np.pi)*expo*part1
    return expect

def main():
    x=np.linspace(-5,5,100)
    size=10
    x1=x
    mu=0
    sigma=1
    h=0.5
    z = gaussian_random_fuzzy_number(x1, mu, sigma, h, size)
    # t=norm.pdf(x,loc=mu,scale= sigma)
    # plt.plot(x,t, 'b')
   # z1 = gaussian_random_fuzzy_number(x1, 2, 0.01, 2, size)
    for i in range(size):  # Plot h random membership degrees

        plt.plot(x, z[i], color='black',linewidth=0.5,linestyle='-')

   #     plt.plot(x, z1[i], color='blue')
  #  contour_function1=contour_function(x1,mu,sigma,h)
   # contour_function2=contour_function(x1,2,0.01,2)
   # plt.plot(x,contour_function1,color='blue')
  #  plt.plot(x,contour_function2,color='green')

    # low_cdf=lower_cdf(x1,mu,sigma,h)
    # upp_cdf=upper_cdf(x1,mu,sigma,h)
    # plt.plot(x,low_cdf,color='red',linestyle='--')
    # plt.plot(x,upp_cdf,color='red',linestyle='--')

    # lower_cdf1=lower_cdf(x,2,0.01,2)
    # upper_cdf1=upper_cdf(x,2,0.01,2)
    # plt.plot(x,lower_cdf1,color='blue',linestyle='--')
    # plt.plot(x,upper_cdf1,color='blue',linestyle='--')

    # lower_expect=lower_expectation(mu,sigma,h)
    # upper_expect=upper_expectation(mu,sigma,h)
    # plt.axvline(lower_expect,color='green',linestyle='--')
    # plt.axvline(upper_expect,color='green',linestyle='--')


    plt.show()

if __name__ == '__main__':
    main()