# -------------------------------
# 模型定义
# -------------------------------
import torch
from torch import nn
from torch.distributions import Normal, LogNormal


class LognormalNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(

            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1)
        )
        self.log_sigma = nn.Parameter(torch.tensor(0.0))  # 可学习的 log(sigma)

    def forward(self, x):
        mu = self.network(x).squeeze(-1)  # shape: (batch,)
        sigma = torch.exp(self.log_sigma)
        return mu, sigma



