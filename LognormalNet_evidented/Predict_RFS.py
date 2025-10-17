# The lower and upper cdf’s of the GRFN
import numpy as np
from matplotlib import pyplot as plt
from sympy.printing.pretty.pretty_symbology import line_width
import scipy.stats as stats
from GRFN.Interval_log import contour_function,upper_cdf,lower_cdf
from GRFN.Interval_normal_approx import lower_cdf_GFN, upper_cdf_GFN
from GRFN.Gaussian_fuzzy_number import gaussian_fuzzy_number



def plot_Predict_RFS(mu,sigma,h):



    x = np.linspace(0.1, 6000, 100)
    x_plot = np.concatenate(([0], x))
    x_vals1 = np.log(x)

    n=np.log(x)-mu
    z=n/sigma
    death=stats.norm.cdf(z)
    death = np.concatenate(([1], 1-death))
    plt.plot(x_plot, death, color="blue", linewidth=2,label='Predict')



    low_y = lower_cdf(x_vals1, mu, sigma, h)
    low_y = low_y.reshape(-1, 1)
    low_y_plot = np.vstack([[1], 1-low_y])
    plt.plot(x_plot, low_y_plot, color="red",linewidth=2,linestyle='--',label='Upper')
    up_y = upper_cdf(x_vals1, mu, sigma, h)
    up_y = up_y.reshape(-1, 1)
    up_y_plot = np.vstack([[1], 1-up_y])

    plt.plot(x_plot, up_y_plot, color="green",linewidth=2,linestyle='--',label='Lower')



    area=np.trapz(low_y_plot.flatten()-up_y_plot.flatten(),x_plot)
    print(area)
    x_vals1 = x_vals1.reshape(1, -1)
    print(x_vals1.shape,h.shape)

    plt.ylim(0, 1.1)

    # 正确设置y轴刻度 - 从0到1，步长为0.2
    plt.yticks(np.arange(0, 1.1, 0.2))

    plt.legend()
    plt.xlabel('T')
    plt.ylabel('belief/plausibility')
   # plt.savefig('Nlower_cdfsx=0.png',dpi=300)
    plt.show()

if __name__ == '__main__':
    plot_Predict_RFS(8.3,2.2,0.316)