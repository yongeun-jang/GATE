import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)

def split_data(filepath: str, target_column: str, random_state: int):
    print("\n" + "="*20 + " 1. Splitting Data into Raw Sets " + "="*20)
    df = pd.read_csv(filepath)
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")
    
    y_raw = df[target_column]
    X_raw = df.drop(target_column, axis=1)

    y_encoder = LabelEncoder()
    y_processed = y_encoder.fit_transform(y_raw)

    # 1차 분할
    X_train_val_raw, X_test_raw, y_train_val, y_test = train_test_split(
        X_raw, y_processed, test_size=0.3, random_state=random_state, stratify=y_processed
    )
    
    # 2차 분할
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_train_val_raw, y_train_val, test_size=2/7, random_state=random_state, stratify=y_train_val
    )
    
    print(f"Data split complete: Train={len(X_train_raw)}, Validation={len(X_val_raw)}, Test={len(X_test_raw)}")
    return (X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test, y_encoder)

def preprocess_and_create_tensors(
    X_train_raw, X_val_raw, X_test_raw, 
    y_train, y_val, y_test, y_encoder,
    model_type: str, label_ratio: float = 1.0
):
    print(f"... Preprocessing for {model_type.upper()} models")
    
    numerical_cols = X_train_raw.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X_train_raw.select_dtypes(exclude=np.number).columns.tolist()
    
    info = {
        'num_classes': len(y_encoder.classes_), 
        'y_encoder': y_encoder, 
        'num_numerical': len(numerical_cols)
    }

    if model_type == 'transformer':
        scaler = StandardScaler()
        X_train_num = pd.DataFrame(scaler.fit_transform(X_train_raw[numerical_cols]), columns=numerical_cols, index=X_train_raw.index) if numerical_cols else pd.DataFrame(index=X_train_raw.index)
        X_val_num = pd.DataFrame(scaler.transform(X_val_raw[numerical_cols]), columns=numerical_cols, index=X_val_raw.index) if numerical_cols else pd.DataFrame(index=X_val_raw.index)
        X_test_num = pd.DataFrame(scaler.transform(X_test_raw[numerical_cols]), columns=numerical_cols, index=X_test_raw.index) if numerical_cols else pd.DataFrame(index=X_test_raw.index)

        label_encoders = {col: LabelEncoder().fit(X_train_raw[col]) for col in categorical_cols}
        
        X_train_cat = X_train_raw[categorical_cols].apply(lambda x: label_encoders[x.name].transform(x)) if categorical_cols else pd.DataFrame(index=X_train_raw.index)
        X_val_cat = X_val_raw[categorical_cols].apply(lambda x: x.map(lambda s: s if s in label_encoders[x.name].classes_ else '<unknown>')) if categorical_cols else pd.DataFrame(index=X_val_raw.index)
        X_test_cat = X_test_raw[categorical_cols].apply(lambda x: x.map(lambda s: s if s in label_encoders[x.name].classes_ else '<unknown>')) if categorical_cols else pd.DataFrame(index=X_test_raw.index)
        
        for col in categorical_cols:
            if '<unknown>' not in label_encoders[col].classes_:
                label_encoders[col].classes_ = np.append(label_encoders[col].classes_, '<unknown>')
        
        X_val_cat = X_val_cat.apply(lambda x: label_encoders[x.name].transform(x)) if categorical_cols else pd.DataFrame(index=X_val_raw.index)
        X_test_cat = X_test_cat.apply(lambda x: label_encoders[x.name].transform(x)) if categorical_cols else pd.DataFrame(index=X_test_raw.index)

        X_train = pd.concat([X_train_num, X_train_cat], axis=1).values
        X_val = pd.concat([X_val_num, X_val_cat], axis=1).values
        X_test = pd.concat([X_test_num, X_test_cat], axis=1).values
        
        info['categorical_cardinalities'] = [len(le.classes_) for le in label_encoders.values()]
        info['input_dim'] = X_train.shape[1]

    elif model_type == 'mlp':
        preprocessor = ColumnTransformer(transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ], remainder='passthrough')
        
        X_train = preprocessor.fit_transform(X_train_raw)
        X_val = preprocessor.transform(X_val_raw)
        X_test = preprocessor.transform(X_test_raw)
        
        info['cat_features_onehot_dim'] = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_cols).shape[0] if categorical_cols else 0
        info['input_dim'] = X_train.shape[1]
    else:
        raise ValueError("model_type must be either 'transformer' or 'mlp'")

    if label_ratio == 1.0:
        X_labeled, y_labeled = X_train, y_train
        X_unlabeled, y_unlabeled = np.array([]), np.array([])
    else:
        if len(np.unique(y_train)) > 1:
             X_labeled, X_unlabeled, y_labeled, y_unlabeled = train_test_split(X_train, y_train, train_size=label_ratio, random_state=42, stratify=y_train)
        else:
             X_labeled, y_labeled = np.array([]), np.array([])
             X_unlabeled, y_unlabeled = X_train, y_train

    data_tensors = {
        'X_labeled': torch.tensor(X_labeled, dtype=torch.float32), 
        'y_labeled': torch.tensor(y_labeled, dtype=torch.long),
        'X_unlabeled': torch.tensor(X_unlabeled, dtype=torch.float32), 
        'y_unlabeled': torch.tensor(y_unlabeled, dtype=torch.long),
        'X_train': torch.tensor(X_train, dtype=torch.float32),
        'X_val': torch.tensor(X_val, dtype=torch.float32), 
        'y_val': torch.tensor(y_val, dtype=torch.long),
        'X_test': torch.tensor(X_test, dtype=torch.float32), 
        'y_test': torch.tensor(y_test, dtype=torch.long),
    }
    
    print(f"Labeled training data for fine-tuning: {len(X_labeled)}")
    return data_tensors, info