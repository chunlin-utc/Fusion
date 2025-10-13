# The lower and upper cdf’s of the GRFN
import numpy as np
from matplotlib import pyplot as plt
from sympy.printing.pretty.pretty_symbology import line_width
import scipy.stats as stats
from GRFN.Interval_log import contour_function,upper_cdf,lower_cdf
from GRFN.Interval_normal_approx import lower_cdf_GFN, upper_cdf_GFN
from GRFN.Gaussian_fuzzy_number import gaussian_fuzzy_number



def plot_Predict_RFS(mu,alpha,sigma,gamma,c):

    print(mu,alpha,sigma,gamma,c)

    # s = np.array(np.random.randn(len(mu), len(t)))
    # for i in range(len(mu)):
    #     s[i] = 1 - norm.cdf(np.log(t), mu[i].reshape(-1, 1), sigma.reshape(-1, 1))
    # surv = pd.DataFrame(s.T, index=t)

    # u = np.random.randn(100000)
    # h_exact = 1 / (alpha.item() + gamma * u + u ** 2 * 1 / c)
    # print(h_exact.mean())
    h_approx = 1 / (alpha.item() + 1 / c)

    print("mu,simga,h_approx",mu,sigma,h_approx)

    # 最后乘以 1/c

    # m = mu + sigma * u
    # h_exact = h_exact.reshape(-1, 1)
    # m = m.reshape(-1, 1)
    # print(h_exact.shape, m.shape)


    x = np.linspace(0.1, 350, 200)
    x_plot = np.concatenate(([0], x))
    x_vals1 = np.log(x)

    n=np.log(x)-mu
    z=n/sigma
    death=stats.norm.cdf(z)
    death = np.concatenate(([0], death))
    plt.plot(x_plot, death, color="green", linestyle='--', linewidth=2)



    low_y = lower_cdf(x_vals1, mu, sigma, h_approx)
    low_y = low_y.reshape(-1, 1)
    low_y_plot = np.vstack([[0], low_y])
    plt.plot(x_plot, low_y_plot, color="blue",linestyle='--', linewidth=2)
    up_y = upper_cdf(x_vals1, mu, sigma, h_approx)
    up_y = up_y.reshape(-1, 1)
    up_y_plot = np.vstack([[0], up_y])
    plt.plot(x_plot, up_y_plot, color="blue",linestyle='--', linewidth=2)


    #用来compare
    contour = contour_function(x_vals1, mu, sigma, h_approx)
    contour = contour.reshape(-1, 1)
    contour_plot = np.vstack([[0], contour])
    plt.plot(x_plot, contour_plot, color="red",linewidth=2)

    # x_vals1 = x_vals1.reshape(1, -1)
    # print(x_vals1.shape,m.shape,h_approx.shape)
    #
    # z = lower_cdf_GFN(x_vals1, m, h_exact)
    # low = z.mean(axis=0)

    # low_plot = np.concatenate(([0], low))
    # plt.plot(x_plot, low_plot, linestyle='--', color="blue",linewidth=2)
    #
    # con = gaussian_fuzzy_number(x_vals1, m, h_exact)
    # con = con.mean(axis=0)
    # con_plot = np.concatenate(([0], con))
    # plt.plot(x_plot, con_plot, linestyle='--', color="red",linewidth=2)
    #
    # up_y1 = upper_cdf_GFN(x_vals1, m, h_exact)
    # up_y1 = up_y1.mean(axis=0)
    # up_y1_plot = np.concatenate(([0], up_y1))
    # plt.plot(x_plot, up_y1_plot, linestyle='--', color="blue",linewidth=2)

    plt.xlabel('T')
    plt.ylabel('belief/plausibility')
    plt.savefig('Nlower_cdfsx=0.png',dpi=300)
    plt.show()