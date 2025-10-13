import numpy as np
from matplotlib import pyplot as plt

from GRFN.intervals import  intervals


def plot_Calibration_curve(mux,sig,h,y_test,label):




    # cv=ENNreg_cv(x_train, y_train, K=30, batch=True,  XI=[0.1, 0.01, 0], RHO=[0.1, 0.01, 0])
    #  print(cv)

    A = np.linspace(0.1, 0.9, int((0.9 - (0.1)) / 0.1) + 1)  # linspace 适用于精确个数
    n = len(A)

    #   xt=A, dtype=np.float64).unsqueeze(1)

    probbel = np.zeros(n)
    plbel = np.zeros(n)
    prob=np.zeros(n)

    for i in range(n):
        result = intervals(mux,sig,h, A[i], y_test,label)
        probbel[i] = result['coverage_Bel']
        prob[i] = result['coverage_P']
        plbel[i] = result['Pl_Bel'].item()


    x_plot = np.concatenate(([0], A, [1]))
    plbel_plot = np.concatenate(([0], plbel, [1]))
    probbel_plot = np.concatenate(([0], probbel, [1]))
    prob_plot = np.concatenate(([0], prob, [1]))

    # 3. 绘图部分：绘制两条曲线和对应散点，同时绘制 45° 对角线
    plt.figure(figsize=(8, 8))
    plt.plot(x_plot, prob_plot, color="green", linewidth=2, label="coverage.P")
    plt.scatter(x_plot, prob_plot, color="green", s=60, marker='s')  # 使用圆形标记

    plt.plot(x_plot, probbel_plot, color="blue", linewidth=2, label="coverage.Bel")
    plt.scatter(x_plot, probbel_plot, color="blue", s=60, marker='o')  # 使用正方形标记

    plt.plot(x_plot, plbel_plot, color="red", linewidth=2, label="Pl_Bel")
    plt.scatter(x_plot, plbel_plot, color="red", s=60, marker='s')  # 使用圆形标记

    # 绘制 45° 对角线
    plt.plot([0, 1], [0, 1], linestyle="dashed", color="black")

    plt.xlabel("level", fontsize=12)
    plt.ylabel("coverage rate", fontsize=12)
    plt.legend()
    plt.axis('equal')  # 设置正方形绘图区
    plt.legend()
    plt.title("Calibration performance")
    plt.savefig("Lognormal_Calibration_curve.png",dpi=300)
    plt.show()
