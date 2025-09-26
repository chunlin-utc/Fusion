import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scipy.integrate as integrate
from pycox.models.cox_time import MLPVanillaCoxTime
from pycox.preprocessing.feature_transforms import OrderedCategoricalLong
from scipy.stats import yeojohnson
from sklearn.model_selection import train_test_split

integrate.simps = integrate.simpson
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn_pandas import DataFrameMapper

import torch
import torchtuples as tt

from pycox.datasets import support
from pycox.models import CoxPH
from pycox.evaluation import EvalSurv
from scipy.integrate import trapz
from lifelines import utils

if __name__ == '__main__':

    # CoxPH Support [32,32] {'dropout': 0.2, 'lr': 0.1, 'batch_size': 256}
    results = {
        'C-index': [],
        'IBS': [],
        'INBLL': [],

    }

    traindata= pd.read_excel('/home/chunlin/Images/Clinical_Information/Splitdataset/trainset0.xlsx')

    PET = pd.read_csv("/home/chunlin/Images/Features/CT_features.csv")
    data = PET[PET['PatientID'].isin(traindata['PatientID'])]
    df_train, df_val = train_test_split(data, test_size=0.2,random_state=42)
    df_test =PET[~PET['PatientID'].isin(traindata['PatientID'])]
    x_data = data.drop(columns=['PatientID', 'RFS', 'Relapse'])

    for i in range(10):

        cols_leave = ['Treatment', 'Gender']
        cols_categorical = ['Tobacco Consumption', 'Alcohol Consumption', 'Performance Status', 'M-stage']
        cols_standardize = [c for c in x_data.columns if c not in cols_leave + cols_categorical]

        standardize = [([col], StandardScaler()) for col in cols_standardize]


        x_mapper_float = DataFrameMapper(standardize)



        x_train = x_mapper_float.fit_transform(df_train).astype('float32')
        x_val = x_mapper_float.transform(df_val).astype('float32')
        x_test = x_mapper_float.transform(df_test).astype('float32')

        get_target = lambda df: (df['RFS'].values, df['Relapse'].values)
        y_train = get_target(df_train)
        y_val = get_target(df_val)
        durations_test, events_test = get_target(df_test)
        val = tt.tuplefy(x_val, y_val)



        in_features = x_train.shape[1]
        num_nodes = [64]
        out_features = 1
        batch_norm = True
        dropout = 0.3
        batch_size = 64
        lr=0.01
        epochs = 512
        output_bias = False


        net = tt.practical.MLPVanilla(in_features, num_nodes, out_features, batch_norm,
                                      dropout, output_bias=output_bias)


        callbacks = [tt.callbacks.EarlyStopping()]
        verbose = True

        model_PH = CoxPH(net, tt.optim.Adam)

        model_PH.optimizer.set_lr(lr)

        model_PH.fit(x_train, y_train, batch_size, epochs, callbacks, verbose,
                     val_data=val)

        _ = model_PH.compute_baseline_hazards()
        surv_PH = model_PH.predict_surv_df(x_test)

        ev = EvalSurv(surv_PH, durations_test, events_test, censor_surv='km')
        # print("c-index", ev.concordance_td())
        time_grid = np.linspace(durations_test.min(), durations_test.max(), 100)
        #
        # print("integrated_brier_score", ev.integrated_brier_score(time_grid))
        # print("integrated_nbll", ev.integrated_nbll(time_grid))
        results['C-index'].append(ev.concordance_td())
        results['IBS'].append(ev.integrated_brier_score(time_grid))
        results['INBLL'].append(ev.integrated_nbll(time_grid))

    df_results_coxPh = pd.DataFrame(results)
    # 文件名
    df_results_coxPh.to_excel('/home/chunlin/Images/Results/Deep_surv_CT.xlsx', index=False)
    print("CoxPH",np.mean(results['C-index']), np.mean(results['IBS']),
              np.mean(results['INBLL']))
