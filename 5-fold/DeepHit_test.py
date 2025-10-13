import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scipy.integrate as integrate
from pycox.preprocessing.feature_transforms import OrderedCategoricalLong
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn_pandas import DataFrameMapper
import scipy.integrate as integrate
from pycox.models.cox_time import MLPVanillaCoxTime
from pycox.preprocessing.feature_transforms import OrderedCategoricalLong
from scipy.stats import yeojohnson
from sklearn.model_selection import train_test_split

integrate.simps = integrate.simpson
import torch
import torchtuples as tt

from pycox.models import DeepHitSingle
from pycox.evaluation import EvalSurv

import ast

if __name__ == '__main__':
    np.random.seed(42)
    results = {
        'C-index': [],
        'IBS': [],
        'INBLL': [],
    }
    PET = pd.read_csv("/home/chunlin/Images/Features/PET_CT_Clinical_merged1.csv")
    split_records = []

    for j in range(1,11):


        idx = pd.read_csv('/home/chunlin/Images/Results/5fold10times/index.csv')
        mask_train = (idx['Round'] == j) & (idx['Fold'] == 1) & (idx['Split'] == 'Train')
        train_idx = ast.literal_eval(idx.loc[mask_train, 'PatientID'].values[0])

        mask_test = (idx['Round'] ==j) & (idx['Fold'] == 1) & (idx['Split'] == 'test')
        test_idx = ast.literal_eval(idx.loc[mask_train, 'PatientID'].values[0])
        # 数据划分


        train_data = PET.iloc[train_idx]
        test_data = PET.iloc[test_idx]

        # 再从训练集中划出验证集（比如20%）
        df_train, df_val = train_test_split(train_data, test_size=0.2, random_state=42)



        t_test = np.array(test_data['RFS'])
        # === 假设我们有三种模态 ===
        modalities = {
            "pet_clinical": [],
            "ct": [],

        }


        clinical = pd.read_csv("/home/chunlin/Images/Features/Clinical_information.csv").drop(
            columns=['RFS', 'Relapse', 'CenterID', 'PatientID']).columns
        pet_cols = pd.read_csv("/home/chunlin/Images/Features/PET_features.csv").drop(columns=['RFS', 'Relapse', 'PatientID']).columns
        modalities['pet_clinical'] = list(clinical) + list(pet_cols)


        modalities['ct'] = pd.read_csv("/home/chunlin/Images/Features/CT_features.csv").drop(
            columns=['RFS', 'Relapse', 'PatientID']).columns
        get_target = lambda df: (df['RFS'].values, df['Relapse'].values)
        durations_test, events_test = get_target(test_data)

        surv_list = []  #
    # === 分别训练每个模态 ===
        for modality_name, modality_cols in modalities.items():
            print(f"=== Training CoxPH for modality: {modality_name} ===")

            x_data = PET[modality_cols]
            print(x_data.shape)
            cols_leave = ['Treatment', 'Gender']
            cols_categorical = ['Tobacco Consumption', 'Alcohol Consumption', 'Performance Status', 'M-stage']

            if modality_name == 'pet_clinical':
                   # 如果有离散变量，可以加在这里
                cols_standardize = [c for c in x_data.columns if c not in cols_leave + cols_categorical]

                standardize = [([col], StandardScaler()) for col in cols_standardize]
                leave = [(col, None) for col in cols_leave]
                categorical = [(col, OrderedCategoricalLong()) for col in cols_categorical]

                x_mapper_float = DataFrameMapper(standardize + leave)
                x_mapper_long = DataFrameMapper(categorical)

                x_fit_transform = lambda df: tt.tuplefy(
                    x_mapper_float.fit_transform(df[modality_cols]).astype('float32'),
                    x_mapper_long.fit_transform(df[modality_cols]).astype('int64')
                )
                x_transform = lambda df: tt.tuplefy(
                    x_mapper_float.transform(df[modality_cols]).astype('float32'),
                    x_mapper_long.transform(df[modality_cols]).astype('int64')
                )
            else:
                cols_standardize = [c for c in x_data.columns if c not in cols_leave + cols_categorical]

                standardize = [([col], StandardScaler()) for col in cols_standardize]

                x_mapper_float = DataFrameMapper(standardize)

                x_fit_transform = lambda df: tt.tuplefy(
                    x_mapper_float.fit_transform(df[modality_cols]).astype('float32'),
                )
                x_transform = lambda df: tt.tuplefy(
                    x_mapper_float.transform(df[modality_cols]).astype('float32'))

            num_durations=400
            x_train = x_fit_transform(df_train)
            x_val = x_transform(df_val)
            x_test = x_transform(test_data)
            labtrans = DeepHitSingle.label_transform(num_durations)
            get_target = lambda df: (df['RFS'].values, df['Relapse'].values)
            y_train = labtrans.fit_transform(*get_target(df_train))
            y_val = labtrans.transform(*get_target(df_val))

            val = tt.tuplefy(x_val, y_val)

            # === 定义网络 ===
            if modality_name == 'pet_clinical':
                in_features = x_train[0].shape[1]
                num_embeddings = x_train[1].max(0) + 1 if x_train[1].shape[1] > 0 else torch.tensor([])
                embedding_dims = num_embeddings // 2 if x_train[1].shape[1] > 0 else torch.tensor([])
                batch_size = 64
                dropout = 0.2
                lr = 0.01
                # threshold=trial.suggest_categorical('threshold', [0.8,0.95])

                num_nodes = [128]

                epochs = 512
                out_features = labtrans.out_features
                batch_norm = True
                output_bias = False

                net = tt.practical.MixedInputMLP(
                    in_features, num_embeddings, embedding_dims,
                    num_nodes, out_features, batch_norm, dropout,
                    output_bias=output_bias
                )

                callbacks = [tt.callbacks.EarlyStopping()]
                verbose = True
                model=DeepHitSingle(net, tt.optim.Adam, alpha=0.1, sigma=1, duration_index=labtrans.cuts)
                model.optimizer.set_lr(lr)

                # === 训练 ===
                model.fit(x_train, y_train, batch_size, epochs, callbacks, verbose, val_data=val)



              #  print(survival.index)


            else:
                in_features = x_train[0].shape[1]
                num_nodes = [64,32]
                batch_norm = True
                dropout = 0.1
                batch_size = 128
                lr = 0.01
                epochs = 512
                output_bias = False
                out_features = labtrans.out_features
                net = tt.practical.MLPVanilla(in_features, num_nodes, out_features, batch_norm,
                                              dropout, output_bias=output_bias)



                model = DeepHitSingle(net, tt.optim.Adam, alpha=0.2, sigma=0.5, duration_index=labtrans.cuts)
                model.optimizer.set_lr(lr)

                verbose = True
                model.fit(x_train, y_train, batch_size, epochs, callbacks, val_data=val)

                callbacks = [tt.callbacks.EarlyStopping()]
                verbose = True



                # === 训练 ===
                model.fit(x_train, y_train, batch_size, epochs, callbacks, verbose, val_data=val)

            # === 预测生存函数 ===


            survival = model.predict_surv_df(x_test)


            surv_list.append(survival)

        # === 融合 (平均) ===
        # 取所有模态的平均生存函数
        surv_fused = sum(surv_list) / len(surv_list)
        print(surv_fused.shape)
        # === 评估 ===
        ev = EvalSurv(surv_fused, durations_test, events_test, censor_surv='km')
        time_grid = np.linspace(durations_test.min(), durations_test.max(), 100)


        results['C-index'].append(ev.concordance_td('antolini'))
        results['IBS'].append(ev.integrated_brier_score(time_grid))
        results['INBLL'].append(ev.integrated_nbll(time_grid))
        print(ev.concordance_td(),ev.integrated_brier_score(time_grid),ev.integrated_nbll(time_grid))

    df_results = pd.DataFrame(results)
    df_results.to_excel('/home/chunlin/Images/Results/5fold10times/DeepHit_fused_new1.xlsx', index=False)


    print("Late Fusion CoxPH:",np.mean(results['C-index']), np.mean(results['IBS']),
          np.mean(results['INBLL']))

