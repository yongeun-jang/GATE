import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
import copy
from utils.data_utils import set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# --- 헬퍼(Helper) 함수 및 클래스 정의 ---

def entmax15(x, dim=-1):
    """
    논문에서 사용하는 entmax 활성화 함수 (alpha=1.5).
    미분 가능한 희소 확률 분포를 만듭니다.
    """
    _p = x / 2.0
    _p_sorted, _ = torch.sort(_p, descending=True, dim=dim)
    _p_cumsum = _p_sorted.cumsum(dim=dim) - 1
    _k = torch.arange(1, x.shape[dim] + 1, device=x.device).view(
        [1] * (x.dim() - 1) + [-1]
    )
    _p_check = _p_sorted > _p_cumsum / _k
    _k_max = _k.where(_p_check, torch.tensor(0.0, device=x.device)).max(
        dim=dim, keepdim=True
    ).values
    # k_max가 0이 되는 경우를 방지하기 위해 clamp(min=1) 추가
    _k_max = _k_max.clamp(min=1)
    _tau_indices = (_k_max - 1).long()
    _tau = _p_cumsum.gather(dim=dim, index=_tau_indices) / _k_max
    
    return torch.relu(_p - _tau)

class NODE(nn.Module):
    """ Neural Oblivious Decision Ensembles (NODE) 모델 (벡터화 수정 버전) """
    def __init__(self, input_dim, num_classes, num_trees=8, depth=6, feature_dim=None):
        super().__init__()
        self.num_trees = num_trees
        self.depth = depth
        self.num_leaves = 2 ** depth
        
        if feature_dim is None:
            # feature_dim을 input_dim보다 작거나 같게 설정하여 정보 압축 유도
            feature_dim = input_dim 

        self.feature_layer = nn.Linear(input_dim, feature_dim * num_trees)
        
        # <<<---!!! 중요 수정 사항 !!!--->>>
        # 개별적인 Linear 레이어 리스트 대신, 가중치와 편향을 하나의 파라미터로 정의하여 벡터화 연산을 준비합니다.
        # 가중치: [num_trees, depth, output_features(2), input_features]
        self.decision_weights = nn.Parameter(
            torch.randn(num_trees, depth, 2, feature_dim)
        )
        # 편향: [num_trees, depth, output_features(2)]
        self.decision_biases = nn.Parameter(
            torch.randn(num_trees, depth, 2)
        )
        # <<<------------------------------------>>>
        
        self.response_layer = nn.Parameter(
            torch.randn(num_trees, self.num_leaves, num_classes)
        )

    def forward(self, x):
        batch_size = x.size(0)
        
        # 1. Input Layer 통과
        features = self.feature_layer(x)
        features = features.view(batch_size, self.num_trees, -1) # [B, T, F]

        # 2. 트리 앙상블 통과
        leaf_probs = torch.ones(batch_size, self.num_trees, 1).to(device)

        for d in range(self.depth):
            # <<<---!!! 중요 수정 사항 !!!--->>>
            # for-loop을 사용한 비효율적인 방식 대신, torch.einsum을 사용한 벡터화 연산으로 변경합니다.
            # 이를 통해 모든 트리에 대한 분기 계산을 한 번에 수행하여 배치 크기 문제를 해결하고 속도를 향상시킵니다.
            
            # features: [B, T, F], decision_weights[:, d, :, :]: [T, 2, F]
            # einsum 연산: 배치 내 각 샘플(b)에 대해, 각 트리(t)의 피처(f)와
            # 해당 깊이(d)의 결정 가중치(tcf, c=2)를 곱하여 분기 로짓(btc)을 계산합니다.
            branch_logits = torch.einsum('btf,tcf->btc', features, self.decision_weights[:, d, :, :]) + self.decision_biases[:, d, :]
            
            # entmax를 통과하여 분기 확률 계산
            branch_probs = entmax15(branch_logits, dim=-1) # [B, T, 2]
            # <<<------------------------------------>>>
            
            # 경로 확률 업데이트
            leaf_probs = leaf_probs.unsqueeze(-1) * branch_probs.unsqueeze(-2)
            leaf_probs = leaf_probs.view(batch_size, self.num_trees, -1)

        # 3. 최종 예측 생성
        final_preds = torch.einsum('btl,tlc->bc', leaf_probs, self.response_layer)
        
        return final_preds

# --- NODE 파이프라인 ---

def node_pipeline(
    labeled_loader, val_loader, test_loader,
    input_dim, num_classes, y_test, info, # 데이터 및 정보
    num_trees=8, depth=6, # NODE 하이퍼파라미터
    epochs=150, patience=10 # 학습 설정
):
    """NODE 모델의 전체 학습 및 평가 파이프라인"""
    print("\n" + "#"*25 + " NODE PIPELINE " + "#"*25)

    set_seed(42)
    
    # 1. 모델, 옵티마이저, 손실 함수 초기화
    model = NODE(input_dim=input_dim, num_classes=num_classes, num_trees=num_trees, depth=depth).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    # 2. 학습 시작 (조기 종료 포함)
    best_val_loss = float('inf')
    wait = 0
    best_model_state = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        if len(labeled_loader) == 0: break
        for x_l, y_l in labeled_loader:
            x_l, y_l = x_l.to(device), y_l.to(device)
            y_pred = model(x_l)
            loss = loss_fn(y_pred, y_l)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        total_val_loss = 0
        if len(val_loader) == 0: continue
        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v, y_v = x_v.to(device), y_v.to(device)
                y_pred_v = model(x_v)
                total_val_loss += loss_fn(y_pred_v, y_v).item()
        
        avg_val_loss = total_val_loss / len(val_loader)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss, best_model_state, wait = avg_val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch+1}"); break
    
    print("--- Training complete. ---")
    model.load_state_dict(best_model_state)

    # --- 최종 평가 ---
    print("\n" + "="*20 + " FINAL EVALUATION ON TEST SET " + "="*20)
    model.eval()
    all_preds = []
    with torch.no_grad():
        for x_b, _ in test_loader:
            x_b = x_b.to(device)
            preds = torch.argmax(model(x_b), dim=1)
            all_preds.extend(preds.cpu().numpy())
            
    report = classification_report(y_test.cpu().numpy(), all_preds, target_names=[str(c) for c in info.get('y_encoder',{}).classes_], output_dict=True, zero_division=0)
    print(pd.DataFrame(report).transpose().round(4))
    
    return model, report