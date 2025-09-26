import torch
from pycox.preprocessing.feature_transforms import OrderedCategoricalLong
from sklearn.preprocessing import StandardScaler
from sklearn_pandas import DataFrameMapper
import torchtuples as tt

def preprocess_features(X_tr_raw, X_val_raw, X_test_raw, device):
    cols_leave = ['Treatment', 'Gender']
    cols_categorical = ['Tobacco Consumption', 'Alcohol Consumption', 'Performance Status', 'M-stage']

    exist_cols_leave = [col for col in cols_leave if col in X_tr_raw.columns]
    exist_cols_categorical = [col for col in cols_categorical if col in X_tr_raw.columns]

    cols_standardize = [c for c in X_tr_raw.columns if c not in cols_leave + cols_categorical]

    standardize = [([col], StandardScaler()) for col in cols_standardize]

    if len(exist_cols_leave) | len(exist_cols_categorical):
        leave = [(col, None) for col in exist_cols_leave]
        categorical = [(col, OrderedCategoricalLong()) for col in exist_cols_categorical]

        x_mapper_float = DataFrameMapper(standardize + leave)
        x_mapper_long = DataFrameMapper(categorical)

        x_fit_transform = lambda df: tt.tuplefy(x_mapper_float.fit_transform(df), x_mapper_long.fit_transform(df))
        x_transform = lambda df: tt.tuplefy(x_mapper_float.transform(df), x_mapper_long.transform(df))

        x_train = x_fit_transform(X_tr_raw)
        x_val = x_transform(X_val_raw)
        x_test = x_transform(X_test_raw)

        embeddings = x_train[1].max(0) + 1

        x_train_float = torch.tensor(x_train[0], dtype=torch.float32).to(device)
        x_train_cat = torch.tensor(x_train[1], dtype=torch.long).to(device)
        x_val_float = torch.tensor(x_val[0], dtype=torch.float32).to(device)
        x_val_cat = torch.tensor(x_val[1], dtype=torch.long).to(device)
        x_test_float = torch.tensor(x_test[0], dtype=torch.float32).to(device)
        x_test_cat = torch.tensor(x_test[1], dtype=torch.long).to(device)

        return x_train_cat, x_train_float, x_val_cat, x_val_float, x_test_cat, x_test_float, embeddings

    else:

        #    print("No cont")

        x_mapper = DataFrameMapper(standardize)

        x_train = x_mapper.fit_transform(X_tr_raw)
        x_val = x_mapper.transform(X_val_raw)
        x_test = x_mapper.transform(X_test_raw)

        x_train = torch.tensor(x_train, dtype=torch.float32).to(device)

        x_val = torch.tensor(x_val, dtype=torch.float32).to(device)

        x_test = torch.tensor(x_test, dtype=torch.float32).to(device)

        return x_train, x_val, x_test
