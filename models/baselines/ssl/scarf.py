import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
import copy
from utils.data_utils import set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def scarf_corruption(x, c=0.6):
    """
    SCARF의 핵심인 피처 손상 함수.
    논문 Section 3에 따라, 각 샘플의 피처 중 c 비율만큼을
    배치 내 다른 샘플의 동일 피처 값으로 무작위 교체합니다.
    """
    batch_size, num_features = x.shape
    num_to_corrupt = int(num_features * c)
    
    corrupted_x = x.clone()
    
    for i in range(batch_size):
        # 손상시킬 피처 인덱스를 무작위로 선택
        indices_to_corrupt = np.random.choice(num_features, num_to_corrupt, replace=False)
        
        # 교체할 값을 배치 내에서 무작위로 선택
        random_row_indices = torch.randint(0, batch_size, (num_to_corrupt,), device=x.device)
        
        # 선택된 인덱스의 피처 값을 다른 샘플의 값으로 교체
        corrupted_x[i, indices_to_corrupt] = x[random_row_indices, indices_to_corrupt]
        
    return corrupted_x

class InfoNCELoss(nn.Module):
    """InfoNCE 손실 함수 (NT-Xent Loss)"""
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature
        self.cosine_similarity = nn.CosineSimilarity(dim=-1)

    def forward(self, z_i, z_j):
        batch_size = z_i.shape[0]
        z = torch.cat([z_i, z_j], dim=0)
        
        sim_matrix = self.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0)) / self.temperature
        
        # 자기 자신과의 유사도를 제외하기 위한 마스크
        mask = torch.eye(batch_size * 2, device=z.device, dtype=torch.bool)
        sim_matrix = sim_matrix.masked_fill(mask, -float('inf'))
        
        # Positive 쌍 (i, i+B) 과 (i+B, i)
        labels = torch.cat([torch.arange(batch_size, 2 * batch_size), torch.arange(batch_size)]).to(z.device)
        
        loss = F.cross_entropy(sim_matrix, labels, reduction='mean')
        return loss

class SCARFEncoder(nn.Module):
    """인코더 f (논문 Section 4.3): 4-layer ReLU MLP"""
    def __init__(self, input_dim, hidden_dim=256, output_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    def forward(self, x):
        return self.net(x)

class SCARFPretrainHead(nn.Module):
    """사전학습 헤드 g (논문 Section 4.3): 2-layer ReLU MLP"""
    def __init__(self, input_dim=256, hidden_dim=256, output_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    def forward(self, x):
        x = self.net(x)
        return F.normalize(x, dim=1) # 논문 지침: L2-normalize the outputs

class SCARFClassifier(nn.Module):
    """분류 헤드 h (논문 Section 4.3): 2-layer ReLU MLP"""
    def __init__(self, input_dim=256, hidden_dim=256, output_dim=None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    def forward(self, x):
        return self.net(x)

def scarf_pipeline(
    unlabeled_loader, labeled_loader, val_loader, test_loader, y_test, info,
    *, pretrain_epochs=100, finetune_epochs=100, patience=15, lr=1e-3
):
    print("\n" + "#"*25 + " SCARF PIPELINE " + "#"*25)
    
    set_seed(42)
    
    # SCARF는 one-hot 인코딩된 데이터를 사용하므로 MLP용 info를 사용
    input_dim = info['input_dim']
    num_classes = info['num_classes']
    
    # --- [Stage 1] 자기지도 사전학습 ---
    print("--- [Stage 1] SCARF Pre-training ---")
    encoder = SCARFEncoder(input_dim=input_dim).to(device)
    pretrain_head = SCARFPretrainHead().to(device)
    pretrain_model = nn.Sequential(encoder, pretrain_head)
    
    optimizer_pre = optim.Adam(pretrain_model.parameters(), lr=lr)
    criterion_pre = InfoNCELoss(temperature=1.0)
    
    for epoch in range(pretrain_epochs):
        pretrain_model.train()
        total_loss = 0
        for (x_batch,) in unlabeled_loader:
            x_batch = x_batch.to(device).float()
            
            # 원본 view (논문에서는 corrupt하지 않은 view를 사용하지 않음)
            # 논문 Figure 1은 Unchanged View를 사용하나, Alg 1과 Section 3는 두 개의 corrupt된 view를 사용
            # 여기서는 두 개의 다른 corrupt된 view를 생성하는 방식을 따름
            view1 = scarf_corruption(x_batch)
            view2 = scarf_corruption(x_batch)
            
            z1 = pretrain_model(view1)
            z2 = pretrain_model(view2)
            
            loss = criterion_pre(z1, z2)
            
            optimizer_pre.zero_grad()
            loss.backward()
            optimizer_pre.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            print(f"Pre-train Epoch {epoch+1}/{pretrain_epochs} | Loss: {total_loss/len(unlabeled_loader):.4f}")

    # --- [Stage 2] 지도 미세조정 ---
    print("\n--- [Stage 2] Supervised Fine-tuning ---")
    finetune_model = nn.Sequential(
        encoder, 
        SCARFClassifier(output_dim=num_classes)
    ).to(device)
    
    optimizer_ft = optim.Adam(finetune_model.parameters(), lr=lr)
    criterion_ft = nn.CrossEntropyLoss()
    
    best_val_loss, best_state, wait = float('inf'), None, 0
    
    for epoch in range(finetune_epochs):
        finetune_model.train()
        if not labeled_loader.dataset: break
        for x_b, y_b in labeled_loader:
            x_b, y_b = x_b.to(device).float(), y_b.to(device)
            loss = criterion_ft(finetune_model(x_b), y_b)
            optimizer_ft.zero_grad()
            loss.backward()
            optimizer_ft.step()
            
        finetune_model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v, y_v = x_v.to(device).float(), y_v.to(device)
                total_val_loss += criterion_ft(finetune_model(x_v), y_v).item() * x_v.size(0)
        avg_val_loss = total_val_loss / len(val_loader.dataset) if val_loader.dataset else float('inf')
        
        if (epoch + 1) % 10 == 0:
            print(f"Fine-tune Epoch {epoch+1}/{finetune_epochs} | Val Loss: {avg_val_loss:.4f}")
            
        if avg_val_loss < best_val_loss:
            best_val_loss, best_state, wait = avg_val_loss, copy.deepcopy(finetune_model.state_dict()), 0
        else:
            wait += 1
        if wait >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_state: finetune_model.load_state_dict(best_state)
        
    # --- 최종 평가 ---
    finetune_model.eval()
    preds = []
    with torch.no_grad():
        for x_b, _ in test_loader:
            preds.extend(torch.argmax(finetune_model(x_b.to(device).float()), dim=1).cpu().numpy())
            
    report = classification_report(y_test.cpu().numpy(), preds,
                                   target_names=[str(c) for c in info.get('y_encoder').classes_],
                                   output_dict=True, zero_division=0)
    print("\n--- Classification Report: SCARF on Test Set ---")
    print(pd.DataFrame(report).transpose().round(4))
    
    return finetune_model, report