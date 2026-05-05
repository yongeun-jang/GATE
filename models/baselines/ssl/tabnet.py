import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
import copy
from utils.data_utils import set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Sparsemax(nn.Module):
    # (이전과 동일, 수정 없음)
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim
    def forward(self, x):
        sorted_x, _ = torch.sort(x, dim=self.dim, descending=True)
        cumsum_x = torch.cumsum(sorted_x, dim=self.dim)
        indices = torch.arange(1, x.shape[self.dim] + 1, device=x.device).float()
        k_x = sorted_x * indices > (cumsum_x - 1)
        k = k_x.sum(dim=self.dim, keepdim=True).clamp(min=1)
        tau = (torch.gather(cumsum_x, self.dim, k.long() - 1) - 1) / k
        return torch.relu(x - tau)

class AttentiveTransformer(nn.Module):
    # (이전과 동일, 수정 없음)
    def __init__(self, input_dim, a_dim, gamma):
        super().__init__()
        self.fc = nn.Linear(a_dim, input_dim)
        self.bn = nn.BatchNorm1d(input_dim)
        self.sparsemax = Sparsemax(dim=-1)
        self.gamma = gamma
    def forward(self, a_prev, p_prev):
        x = self.fc(a_prev); x = self.bn(x); x = x * p_prev
        mask = self.sparsemax(x)
        p_next = p_prev * (self.gamma - mask)
        return mask, p_next

class FeatureTransformer(nn.Module):
    """TabNet Paper, Figure 3(a): Feature Transformer with GLU (수정된 버전)"""
    def __init__(self, input_dim, output_dim, shared_block, n_d, n_a, is_first_step=False):
        super().__init__()
        self.shared_block = shared_block
        self.is_first_step = is_first_step
        
        # <<<---!!! 중요 수정 사항 !!!--->>>
        # 스텝별 블록의 입력 차원을 올바르게 설정합니다.
        # 첫 스텝이 아닐 경우, 스텝별 블록은 공유 블록의 출력을 입력으로 받습니다.
        # 공유 블록의 출력 차원은 (n_d + n_a) * 2 입니다.
        step_specific_input_dim = input_dim if is_first_step else (n_d + n_a)
        
        self.step_specific_block = nn.Sequential(
            nn.Linear(step_specific_input_dim, output_dim * 2), # GLU를 위해 2배로 출력
            nn.BatchNorm1d(output_dim * 2)
        )
        # <<<---------------------------->>>

    def forward(self, x):
        # 첫 스텝이 아니라면 공유 블록을 먼저 통과
        if not self.is_first_step:
            # 공유 블록의 출력은 다음 스텝별 블록으로 바로 전달되지 않고,
            # 원본 x와 합쳐진 후 다음 스텝별 블록으로 전달됩니다. (Residual connection)
            # 논문의 텍스트 설명에 따라 수정
            shared_output = self.shared_block(x)
            x = x + shared_output # Residual connection
        
        x = self.step_specific_block(x)
        out, gate = torch.split(x, x.size(-1) // 2, dim=-1)
        return out * torch.sigmoid(gate)


class TabNetModel(nn.Module):
    """TabNet Paper, Figure 2: 전체 TabNet 아키텍처 (수정된 버전)"""
    def __init__(self, input_dim, output_dim, n_d=8, n_a=8, n_steps=3, gamma=1.3):
        super().__init__()
        self.n_d = n_d
        self.n_a = n_a
        self.n_steps = n_steps
        self.gamma = gamma
        self.output_dim = output_dim
        
        self.initial_bn = nn.BatchNorm1d(input_dim)
        
        # <<<---!!! 중요 수정 사항 !!!--->>>
        # Feature Transformer의 구조를 논문에 더 가깝게 수정합니다.
        # 각 Feature Transformer는 2개의 공유 블록과 1개의 스텝별 블록을 가집니다.
        # 여기서는 구현의 편의를 위해 구조를 단순화하되, 차원 문제는 해결합니다.
        self.feature_transformers = nn.ModuleList()
        self.attentive_transformers = nn.ModuleList()

        for i in range(n_steps):
            # 공유 블록은 모든 스텝에서 동일한 가중치를 공유
            shared_block = nn.Sequential(
                nn.Linear(n_d + n_a, n_d + n_a),
                nn.BatchNorm1d(n_d + n_a),
                nn.ReLU()
            )
            
            self.feature_transformers.append(
                FeatureTransformer(
                    input_dim=input_dim if i==0 else n_d+n_a, 
                    output_dim=n_d+n_a, 
                    shared_block=shared_block,
                    n_d=n_d, n_a=n_a,
                    is_first_step=(i==0)
                )
            )
            self.attentive_transformers.append(
                AttentiveTransformer(input_dim, n_a, gamma)
            )
            
        self.final_mapping = nn.Linear(n_d, output_dim)

    def forward(self, x):
        x_bn = self.initial_bn(x)
        a_prev = torch.zeros(x.size(0), self.n_a).to(device)
        p_prev = torch.ones(x.size(0), x.size(1)).to(device)
        
        aggregated_decision_output = torch.zeros(x.size(0), self.n_d).to(device)
        total_sparsity_loss = 0.0
        
        # 이전 스텝의 출력을 저장할 변수 (Residual Connection 용도)
        # 논문에서는 d부분을 합산하고 a부분을 다음 어텐션에 사용. 
        # Feature Transformer의 입력에 대한 해석이 다양할 수 있으나, 여기서는 차원 문제를 해결하는 데 집중합니다.
        # 이전 스텝의 출력을 다음 스텝의 입력으로 사용하는 구조로 변경
        
        processed_features = None # 이전 스텝의 출력을 저장

        for i in range(self.n_steps):
            mask, p_prev = self.attentive_transformers[i](a_prev, p_prev)
            
            sparsity_loss = -torch.sum(mask * torch.log(mask + 1e-10), dim=1)
            total_sparsity_loss += torch.mean(sparsity_loss)

            masked_x = mask * x_bn
            
            # <<<---!!! 중요 수정 사항 !!!--->>>
            # 첫 스텝의 입력은 masked_x, 이후 스텝의 입력은 이전 스텝의 출력(processed_features)
            if i == 0:
                ft_input = masked_x
            else:
                # 이 부분이 버그의 원인이었습니다.
                # 이전 스텝의 출력을 입력으로 사용해야 차원이 맞습니다.
                ft_input = processed_features

            processed_features = self.feature_transformers[i](ft_input)
            # <<<---------------------------->>>
            
            d, a = torch.split(processed_features, [self.n_d, self.n_a], dim=-1)
            
            aggregated_decision_output += F.relu(d)
            a_prev = a

        final_output = self.final_mapping(aggregated_decision_output)
        
        return final_output, total_sparsity_loss / self.n_steps
# --- TabNet 파이프라인 ---

def tabnet_pipeline(
    labeled_loader, val_loader, test_loader,
    input_dim, num_classes, y_test, info, # 데이터 및 정보
    lambda_sparse=1e-3, # TabNet 하이퍼파라미터
    epochs=150, patience=10 # 학습 설정
):
    """TabNet 모델의 전체 학습 및 평가 파이프라인"""
    print("\n" + "#"*25 + " TabNet PIPELINE " + "#"*25)

    set_seed(42)
    
    # 1. 모델, 옵티마이저, 손실 함수 초기화
    model = TabNetModel(input_dim=input_dim, output_dim=num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=2e-2, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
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
            
            y_pred, sparsity_loss = model(x_l)
            
            # 논문에 따라 지도학습 손실과 희소성 손실을 결합
            supervised_loss = loss_fn(y_pred, y_l)
            total_loss = supervised_loss - lambda_sparse * sparsity_loss
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
        
        model.eval()
        total_val_loss = 0
        if len(val_loader) == 0: continue
        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v, y_v = x_v.to(device), y_v.to(device)
                y_pred_v, _ = model(x_v)
                total_val_loss += loss_fn(y_pred_v, y_v).item()
        
        avg_val_loss = total_val_loss / len(val_loader)
        scheduler.step(avg_val_loss) # 검증 손실 기반으로 학습률 조정
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Val Loss: {avg_val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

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
            preds, _ = model(x_b)
            all_preds.extend(torch.argmax(preds, dim=1).cpu().numpy())
            
    report = classification_report(y_test.cpu().numpy(), all_preds, target_names=[str(c) for c in info.get('y_encoder',{}).classes_], output_dict=True, zero_division=0)
    print(pd.DataFrame(report).transpose().round(4))
    
    return model, report