import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from pycox.evaluation import EvalSurv
import scipy.integrate as integrate
integrate.simps = integrate.simpson
if __name__ == '__main__':
    np.random.seed(42)

    # ======================
    # 1. 读取数据
    # ======================
    data = pd.read_csv("/home/chunlin/Images/Features/PET_CT_Clinical_merged1.csv")
    data = data.drop(columns=['PatientID'])

    # ======================
    # 2. 定义模态
    # ======================
    clinical_cols = pd.read_csv("/home/chunlin/Images/Features/Clinical_information.csv").drop(
        columns=['RFS', 'Relapse', 'CenterID', 'PatientID']).columns.tolist()
    pet_cols = pd.read_csv("/home/chunlin/Images/Features/PET_features.csv").drop(
        columns=['RFS', 'Relapse', 'PatientID']).columns.tolist()
    ct_cols = pd.read_csv("/home/chunlin/Images/Features/CT_features.csv").drop(
        columns=['RFS', 'Relapse', 'PatientID']).columns.tolist()

    modalities = {
        "pet_clinical": clinical_cols + pet_cols,
        "ct": ct_cols
    }

    results = {
        'C-index': [], 'IBS': [], 'INBLL': []
    }

    # ======================
    # 3. KFold
    # ======================
    for j in range(10):
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)

        for fold, (train_idx, test_idx) in enumerate(kfold.split(data)):
            print(f"\n===== Fold {fold+1} / 5 =====")

            df_train = data.iloc[train_idx].reset_index(drop=True)
            df_test = data.iloc[test_idx].reset_index(drop=True)

            # 可选：从训练集中划验证集
            df_train, df_val = train_test_split(df_train, test_size=0.2, random_state=42)

            # ======================
            # 4. 每个模态训练 CoxPH
            # ======================
            surv_list = []

            for modality_name, modality_cols in modalities.items():
                print(f"--- Training CoxPH for modality: {modality_name} ---")

                # 提取该模态列
                train_mod = df_train[modality_cols + ['RFS', 'Relapse']].copy()
                test_mod = df_test[modality_cols + ['RFS', 'Relapse']].copy()

                # 分类列示例
                categorical_cols = ['Gender', 'Treatment', 'Tobacco Consumption',
                                    'Alcohol Consumption', 'Performance Status', 'M-stage']
                categorical_cols = [c for c in categorical_cols if c in train_mod.columns]

                # 连续列
                continuous_cols = [c for c in modality_cols if c not in categorical_cols]

                # 标准化连续列
                scaler = StandardScaler()
                if continuous_cols:
                    train_mod[continuous_cols] = scaler.fit_transform(train_mod[continuous_cols])
                    test_mod[continuous_cols] = scaler.transform(test_mod[continuous_cols])

                # 分类变量 one-hot 编码，确保 train/test 列一致
                if categorical_cols:
                    combined = pd.concat([train_mod, test_mod], axis=0, ignore_index=True)
                    combined_encoded = pd.get_dummies(combined, columns=categorical_cols, drop_first=True)
                    train_mod = combined_encoded.iloc[:len(train_mod)].reset_index(drop=True)
                    test_mod = combined_encoded.iloc[len(train_mod):].reset_index(drop=True)

                # 方差过滤
                selector = VarianceThreshold(threshold=0.01)
                X_train = selector.fit_transform(train_mod.drop(columns=['RFS','Relapse']))
                X_test = selector.transform(test_mod.drop(columns=['RFS','Relapse']))
                selected_cols = train_mod.drop(columns=['RFS','Relapse']).columns[selector.get_support()]

                train_final = pd.DataFrame(X_train, columns=selected_cols)
                train_final['RFS'] = train_mod['RFS'].values
                train_final['Relapse'] = train_mod['Relapse'].values

                test_final = pd.DataFrame(X_test, columns=selected_cols)
                test_final['RFS'] = test_mod['RFS'].values
                test_final['Relapse'] = test_mod['Relapse'].values

                # CoxPH
                cph = CoxPHFitter(penalizer=0.5, l1_ratio=1)
                cph.fit(train_final, duration_col='RFS', event_col='Relapse', show_progress=False)

                # 预测生存函数
                surv_pred = cph.predict_survival_function(test_final)
                surv_list.append(surv_pred)

            # ======================
            # 5. 融合生存函数（平均）
            # ======================
            # 确保所有 surv_df 行索引一致
        #    common_index = surv_list[0].index
         #   surv_list_aligned = [s.reindex(common_index, method='nearest') for s in surv_list]
            surv_fused = sum(surv_list) / len(surv_list)

            # ======================
            # 6. 评估
            # ======================
            durations_test = df_test['RFS'].values
            events_test = df_test['Relapse'].values
            ev = EvalSurv(surv_fused, durations_test, events_test, censor_surv='km')
            time_grid = np.linspace(durations_test.min(), durations_test.max(), 100)

            results['C-index'].append(ev.concordance_td())
            results['IBS'].append(ev.integrated_brier_score(time_grid))
            results['INBLL'].append(ev.integrated_nbll(time_grid))

            print(ev.concordance_td(), ev.integrated_brier_score(time_grid), ev.integrated_nbll(time_grid))

    df_results = pd.DataFrame(results)
    df_results.to_excel("/home/chunlin/Images/Results/5fold10times/Fusion_Cox_results.xlsx", index=False)

    print("Late Fusion CoxPH:", np.mean(results['C-index']), np.mean(results['IBS']), np.mean(results['INBLL']))
