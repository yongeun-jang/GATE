import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import copy
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report
import numpy as np
import pandas as pd
from utils.data_utils import set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- t-softmax 활성화 함수 (논문 Eq. 6) ----
def t_softmax(a, t):
    """
    t-softmax 활성화 함수.
    Args:
        a (Tensor): 입력 텐서.
        t (float): 스파스 정도를 조절하는 파라미터.
    Returns:
        Tensor: t-softmax가 적용된 텐서.
    """
    w_t = F.relu(a + t - a.max())
    return F.softmax(a + torch.log(w_t + 1e-8), dim=-1)

# ---- Gated Feature Learning Unit (GFLU) (논문 Section 3.1) ----
class GFLU(nn.Module):
    def __init__(self, input_dim, hidden_dim, init_sparsity=0.3):
        super().__init__()
        # F_n: 특징 마스크 생성을 위한 학습 가능한 파라미터 (논문 Eq. 7)
        self.feature_mask_param = nn.Parameter(torch.empty(input_dim))
        
        # t: t-softmax를 위한 학습 가능한 스파스 파라미터 (논문 Eq. 6)
        self.t = nn.Parameter(torch.tensor(0.0))
        
        # W_n^z, W_n^r: 업데이트 및 리셋 게이트를 위한 가중치 (논문 Eq. 10, 12)
        # GRU와 유사하게 하나의 행렬로 구현하여 효율성 증대
        self.gate_linear = nn.Linear(hidden_dim + input_dim, hidden_dim * 2)
        
        # W_n^o: 후보 특징 표현을 위한 가중치 (논문 Eq. 11)
        self.candidate_linear = nn.Linear(hidden_dim + input_dim, hidden_dim)
        
        self.init_sparsity = init_sparsity
        self.reset_parameters()

    def reset_parameters(self):
        """논문에서 제안된 초기화 방식 적용 (Section 3.2)"""
        # Beta 분포를 이용한 마스크 파라미터 초기화
        alpha = np.random.uniform(0.5, 10)
        beta = np.random.uniform(0.5, 10)
        self.feature_mask_param.data = torch.tensor(np.random.beta(alpha, beta, size=self.feature_mask_param.shape), dtype=torch.float32)
        
        # r-softmax를 이용한 t 초기화 (논문 Eq. 16)
        with torch.no_grad():
            t_r = -torch.quantile(self.feature_mask_param, self.init_sparsity) + self.feature_mask_param.max()
            self.t.data.fill_(t_r)

        nn.init.xavier_uniform_(self.gate_linear.weight)
        nn.init.zeros_(self.gate_linear.bias)
        nn.init.xavier_uniform_(self.candidate_linear.weight)
        nn.init.zeros_(self.candidate_linear.bias)

    def forward(self, x, h_prev):
        # x: 원본 입력 특징 [B, D_in]
        # h_prev: 이전 단계의 은닉 상태 (특징 표현) [B, D_hidden]

        # 1. 특징 선택 (Feature Selection) (논문 Section 3.1.1)
        # M_n: t-softmax를 이용한 특징 마스크 생성 (논문 Eq. 7)
        feature_mask = t_softmax(self.feature_mask_param, self.t)
        # x_n: 마스킹된 특징 (논문 Eq. 8)
        x_masked = feature_mask * x

        # 2. 게이팅 메커니즘 (Gating Mechanism) (논문 Section 3.1.2)
        # z_n, r_n: 업데이트 및 리셋 게이트 계산 (논문 Eq. 10, 12)
        combined_for_gates = torch.cat([h_prev, x_masked], dim=1)
        z, r = torch.sigmoid(self.gate_linear(combined_for_gates)).chunk(2, dim=1)

        # H_tilde_n: 후보 특징 표현 계산 (논문 Eq. 11)
        # 중요: 논문에 따라 게이트는 마스킹된 특징(x_masked)을,
        # 후보 표현은 원본 특징(x)을 사용
        combined_for_candidate = torch.cat([r * h_prev, x], dim=1)
        h_tilde = torch.tanh(self.candidate_linear(combined_for_candidate))

        # H_n: 최종 은닉 상태 (새로운 특징 표현) 업데이트 (논문 Eq. 9)
        h_next = (1 - z) * h_prev + z * h_tilde
        
        return h_next, feature_mask

# ---- GANDALF 네트워크 아키텍처 (논문 Section 3.2) ----
class GANDALF_Network(nn.Module):
    def __init__(self, num_numerical, cat_cardinalities, cat_embed_dim,
                 gflu_dim, num_gflu_stages, mlp_hidden_dims, output_dim,
                 init_sparsity=0.3):
        super().__init__()
        self.num_numerical = num_numerical
        
        # 범주형 특징을 위한 임베딩 레이어
        self.cat_embedders = nn.ModuleList([
            nn.Embedding(card, cat_embed_dim) for card in cat_cardinalities
        ])
        
        input_dim = num_numerical + len(cat_cardinalities) * cat_embed_dim
        
        # GFLU 스테이지들을 순차적으로 쌓음
        self.gflu_stages = nn.ModuleList()
        # [오류 수정 1] 모든 GFLU 스테이지는 동일한 차원의 원본 특징을 입력으로 받음
        for _ in range(num_gflu_stages):
            self.gflu_stages.append(GFLU(input_dim, gflu_dim, init_sparsity))

        # 최종 예측을 위한 MLP 헤드
        mlp_layers = []
        in_dim = gflu_dim
        for hidden_dim in mlp_hidden_dims:
            mlp_layers.append(nn.Linear(in_dim, hidden_dim))
            mlp_layers.append(nn.ReLU())
            in_dim = hidden_dim
        mlp_layers.append(nn.Linear(in_dim, output_dim))
        self.mlp_head = nn.Sequential(*mlp_layers)
        
        self.initial_hidden_state = nn.Parameter(torch.randn(1, gflu_dim))

    def forward(self, x):
        x = x.to(torch.float32)
        x_num = x[:, :self.num_numerical]
        x_cat = x[:, self.num_numerical:].long() if x.shape[1] > self.num_numerical else None

        # 범주형 특징 임베딩 및 결합
        cat_embs = []
        if self.cat_embedders and x_cat is not None and x_cat.shape[1] > 0:
            for i, emb in enumerate(self.cat_embedders):
                cat_embs.append(emb(x_cat[:, i]))
            x_cat_emb = torch.cat(cat_embs, dim=1)
            features = torch.cat([x_num, x_cat_emb], dim=1)
        else:
            features = x_num

        # GFLU 스테이지 순차 처리
        h = self.initial_hidden_state.expand(x.size(0), -1)
        feature_importances = []
        # [오류 수정 2] 각 스테이지는 이전 단계의 출력(h)을 받지만, 입력 특징은 항상 원본(features)을 사용
        for stage in self.gflu_stages:
            h, mask = stage(features, h)
            feature_importances.append(mask.unsqueeze(0))

        # 최종 MLP 헤드를 통한 예측
        output = self.mlp_head(h)
        
        # 논문 Eq. 17: 특징 중요도 계산
        self.feature_importances_ = torch.cat(feature_importances, dim=0).sum(dim=0)

        return output

# ---- 학습 파이프라인 ----
def gandalf_pipeline(
    labeled_dataset, labeled_loader, val_loader, test_loader, y_test, info,
    *, epochs=100, patience=15, lr=1e-3, verbose=True
):
    set_seed(42)

    print("\n" + "#"*25 + " GANDALF (논문 반영) PIPELINE " + "#"*25)
    
    # --- 모델 정의 ---
    model = GANDALF_Network(
        num_numerical=info['num_numerical'],
        cat_cardinalities=info['categorical_cardinalities'],
        cat_embed_dim=16,
        gflu_dim=64,
        num_gflu_stages=4,
        mlp_hidden_dims=[32, 16],
        output_dim=info['num_classes'],
        init_sparsity=0.3
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float('inf')
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        for x_b, y_b in labeled_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            outputs = model(x_b)
            loss = criterion(outputs, y_b)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        # --- 검증 ---
        model.eval()
        total_val_loss = 0.0
        total_val = 0
        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v, y_v = x_v.to(device), y_v.to(device)
                val_outputs = model(x_v)
                val_loss = criterion(val_outputs, y_v)
                total_val_loss += val_loss.item() * x_v.size(0)
                total_val += x_v.size(0)
        avg_val_loss = total_val_loss / total_val if total_val > 0 else 0
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Validation Loss: {avg_val_loss:.4f}")
            
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            
        if wait >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        
    # --- 평가 ---
    model.eval()
    preds = []
    with torch.no_grad():
        for x_b, _ in test_loader:
            x_b = x_b.to(device)
            out = model(x_b)
            preds.extend(torch.argmax(out, dim=1).cpu().numpy())
            
    report = classification_report(y_test.cpu().numpy(), preds,
                                   target_names=[str(c) for c in info.get('y_encoder').classes_],
                                   output_dict=True, zero_division=0)
    print("\n--- Classification Report: GANDALF (Paper Impl.) on Test Set ---")
    print(pd.DataFrame(report).transpose().round(4))
    
    # --- 특징 중요도 출력 ---
    print("\n--- Feature Importance (논문 Eq. 17) ---")
    # 정규화된 중요도 출력
    importances = model.feature_importances_.cpu().numpy()
    normalized_importances = importances / importances.sum()
    
    # 특징 이름 가져오기 (예시, 실제 데이터에 맞게 수정 필요)
    feature_names = info.get('feature_names', [f'feature_{i}' for i in range(len(importances))])
    
    imp_df = pd.DataFrame({'feature': feature_names, 'importance': normalized_importances})
    print(imp_df.sort_values('importance', ascending=False).round(4))

    return model, report
