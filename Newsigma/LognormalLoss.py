# -------------------------------
# 损失函数（负对数似然）
# -------------------------------
import torch
from torch.distributions import Normal,LogNormal


def Lognormal_loss_sum(mu, sigma, t, event):
    log_t = torch.log(t+1e-6)
    normal = Normal(mu, sigma)
    surv_cdf = 1-normal.cdf(log_t)
    logNormal=LogNormal(mu, sigma)
    Log_death_pdf =logNormal.log_prob(t+1e-6)
    eps=1e-6

    # event = 1 表示观察到事件，=0 表示删失
    loss = - torch.sum(event * Log_death_pdf + (1 - event) * torch.log(surv_cdf+eps))
    return loss


def Lognormal_loss(mu, sigma, t, event):
    log_t = torch.log(t+1e-6)
    normal = Normal(mu, sigma)
    surv_cdf = 1-normal.cdf(log_t)
    logNormal=LogNormal(mu, sigma)
    Log_death_pdf =logNormal.log_prob(t+1e-6)
    eps=1e-6

    # event = 1 表示观察到事件，=0 表示删失
    loss = - torch.sum(event * Log_death_pdf + (1 - event) * torch.log(surv_cdf+eps))
    return loss

def Lognormal_loss_median(mu, sigma, t, event,lam):
    log_t = torch.log(t+1e-6)
    normal = Normal(mu, sigma)
    surv_cdf = 1-normal.cdf(log_t)
    logNormal=LogNormal(mu, sigma)
    Log_death_pdf =logNormal.log_prob(t+1e-6)
    eps=1e-6

    # event = 1 表示观察到事件，=0 表示删失
    median=torch.exp(mu)
    minus =torch.log(median)  - torch.log(t)
    term = torch.sum(event * torch.sqrt(minus ** 2)) / torch.sum(event == 1)

    loss = - torch.mean(event * Log_death_pdf + (1 - event) * torch.log(surv_cdf+eps))+lam*term
    return loss

def Lognormal_loss_lnt(mu, sigma, log_t, event):
    # print(sigma)
    eps = 1e-8
    normal = Normal(mu, sigma)
    surv_cdf = torch.log(1 - normal.cdf(log_t) + eps)

    Log_death_pdf = normal.log_prob(log_t)

    # event = 1 表示观察到事件，=0 表示删失
    loss = - torch.sum(event * Log_death_pdf + (1 - event) * surv_cdf)
    return loss
def Lognormal_loss_MAE_log(mu, sigma, log_t, event,lam):
    # L+(log predict_t - log t)
    eps = 1e-8
    normal = Normal(mu, sigma)
    surv_cdf = torch.log(1 - normal.cdf(log_t) + eps)

    Log_death_pdf = normal.log_prob(log_t)
    minus =mu - log_t
    term = torch.sum(event * torch.sqrt(minus ** 2)) / torch.sum(event == 1)

    # event = 1 表示观察到事件，=0 表示删失
    loss = - torch.mean(event * Log_death_pdf + (1 - event) * surv_cdf)+lam*term
    return loss


def Lognormal_loss_MSE_log(mu, sigma, log_t, event,lam):
    # L+(log predict_t - log t)
    eps = 1e-8
    normal = Normal(mu, sigma)
    surv_cdf = torch.log(1 - normal.cdf(log_t) + eps)

    Log_death_pdf = normal.log_prob(log_t)
    minus =mu - log_t
    term = torch.sum(event * (minus ** 2))/ torch.sum(event == 1)

    # event = 1 表示观察到事件，=0 表示删失
    loss = - torch.mean(event * Log_death_pdf + (1 - event) * surv_cdf)+lam*term
    return loss

def Lognormal_loss_EMAE(mu, sigma,log_t, event,lam,eta):
    # L+(log predict_t - log t)
    eps = 1e-8
    normal = Normal(mu, sigma)
    surv_cdf = torch.log(1 - normal.cdf(log_t) + eps)

    Log_death_pdf = normal.log_prob(log_t)
    minus =torch.sqrt((mu - log_t) ** 2)
    term = torch.sum(torch.exp(-minus/eta))/torch.sum(event == 1)

    # event = 1 表示观察到事件，=0 表示删失
    loss = - torch.mean(event * Log_death_pdf + (1 - event) * surv_cdf)-lam*term
    return loss

def Lognormal_loss_EMSE(mu, sigma,log_t, event,lam,eta):
    # L+(log predict_t - log t)
    eps = 1e-8
    normal = Normal(mu, sigma)
    surv_cdf = torch.log(1 - normal.cdf(log_t) + eps)

    Log_death_pdf = normal.log_prob(log_t)
    minus =(mu - log_t) ** 2
    term = torch.sum(torch.exp(-minus/eta))/torch.sum(event == 1)

    # event = 1 表示观察到事件，=0 表示删失
    loss = - torch.mean(event * Log_death_pdf + (1 - event) * surv_cdf)-lam*term
    return loss
