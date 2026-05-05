import xgboost as xgb
from sklearn.metrics import classification_report
import pandas as pd
import numpy as np

def xgboost_pipeline(
    labeled_dataset,
    val_loader,
    test_loader, 
    y_test, 
    info,
    n_estimators=500,
    patience=10
):
    print("\n" + "#"*25 + " XGBoost PIPELINE " + "#"*25)

    # 1. 데이터 준비 (Tensor -> Numpy)
    X_labeled, y_labeled = labeled_dataset.tensors[0].numpy(), labeled_dataset.tensors[1].numpy()
    X_val, y_val = val_loader.dataset.tensors[0].numpy(), val_loader.dataset.tensors[1].numpy()
    X_test = test_loader.dataset.tensors[0].numpy()

    if len(X_labeled) == 0:
        print("WARNING: No labeled data available for training. Skipping.")
        return None, {}

    # 클래스 개수에 따라 eval_metric 자동 설정
    eval_metric = 'mlogloss' if info['num_classes'] > 2 else 'logloss'
    print(f"--- Task Type: {'Multi-class' if info['num_classes'] > 2 else 'Binary'} Classification (eval_metric='{eval_metric}') ---")
    
    eval_set = [(X_val, y_val)]
    
    # 2. 모델 생성 및 학습
    model = xgb.XGBClassifier(
        use_label_encoder=False, 
        eval_metric=eval_metric, 
        n_estimators=n_estimators,
        early_stopping_rounds=patience,
        random_state=0
    )
    
    print(f"--- Starting XGBoost Training on {len(X_labeled)} labeled samples ---")
    model.fit(X_labeled, y_labeled, eval_set=eval_set, verbose=False)

    # ==========================================================
    # [추가] XGBoost Params 및 FLOPs 계산 로직
    # ==========================================================
    # 1. Params 계산: 모든 트리의 총 노드(분기점 + 리프) 수 합계
    booster = model.get_booster()
    dump_list = booster.get_dump()
    total_params = sum([len(d.strip().split('\n')) for d in dump_list])
    
    # 2. FLOPs 계산 (근사치): 추론 시 샘플당 발생하는 평균 연산 횟수
    # 트리당 평균 깊이(log2(노드수)) * 트리 개수 * 특징 차원(비교 연산)
    num_trees = len(dump_list)
    input_dim = X_labeled.shape[1]
    avg_nodes_per_tree = total_params / num_trees if num_trees > 0 else 0
    # 트리당 약 log2(N)번의 특징값 비교 연산이 발생한다고 가정
    approx_flops = float(num_trees * np.log2(avg_nodes_per_tree + 1))
    
    print(f"\n[XGBoost Stats] Total Nodes (Params): {total_params}, Approx FLOPs: {approx_flops:.2f}")
    # ==========================================================

    # 3. 최종 평가
    print("\n" + "="*20 + " FINAL EVALUATION " + "="*20)
    y_pred = model.predict(X_test)
    
    report = classification_report(
        y_test.numpy(), y_pred, 
        target_names=[str(c) for c in info['y_encoder'].classes_], 
        output_dict=True, 
        zero_division=0
    )
    
    # 모델 성능 지표에 Params와 FLOPs 추가 (다른 모델과 통일된 키값 사용)
    report['model_stats'] = {
        'params': float(total_params),
        'flops': float(approx_flops)
    }

    print("\n--- Classification Report: XGBoost on Test Set ---")
    print(pd.DataFrame(report).transpose().round(4))

    class XGBoostWrapper:
        def __init__(self, model):
            self.model = model
        def get_embedding(self, x):
            return x.cpu()

    return XGBoostWrapper(model), report