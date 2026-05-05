import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report
import copy
import math
import typing as ty
from utils.data_utils import set_seed

class MLP(nn.Module):
    """PTaRL의 Backbone으로 사용될 MLP (수정된 버전)"""
    def __init__(
        self,
        num_numerical: int, 
        d_layers: ty.List[int], 
        dropout: float,
        categories: ty.Optional[ty.List[int]], 
        d_embedding: int
    ) -> None:
        super().__init__()
        self.categories = categories
        self.num_numerical = num_numerical

        d_in_total = num_numerical
        if categories:
            d_in_total += len(categories) * d_embedding
            # 카디널리티의 누적 합계를 계산하여 오프셋으로 사용
            category_offsets = torch.tensor(np.insert(categories, 0, 0)[:-1]).cumsum(0)
            self.register_buffer('category_offsets', category_offsets)
            self.category_embeddings = nn.Embedding(sum(categories), d_embedding)
            nn.init.kaiming_uniform_(self.category_embeddings.weight, a=math.sqrt(5))

        self.layers = nn.ModuleList(
            [nn.Linear(d_layers[i - 1] if i else d_in_total, x) for i, x in enumerate(d_layers)]
        )
        self.dropout = dropout

    def forward(self, x_num, x_cat):
        x = []
        if x_num is not None and self.num_numerical > 0: x.append(x_num)
        if self.categories and x_cat is not None:
            # 임베딩 시 오프셋을 더해줌
            x.append(
                self.category_embeddings((x_cat + self.category_offsets[None]).long()).view(x_cat.size(0), -1)
            )
        x = torch.cat(x, dim=-1)
        for layer in self.layers:
            x = F.relu(layer(x))
            if self.dropout: x = F.dropout(x, self.dropout, self.training)
        return x

class PTaRL(nn.Module):
    """논문을 바탕으로 재구성한 PTaRL 모델"""
    def __init__(self, num_numerical, out_dim, categories, n_clusters, cluster_centers_, d_layers, dropout, d_embedding):
        super().__init__()
        self.encoder = MLP(num_numerical, d_layers, dropout, categories, d_embedding)
        self.prototypes = nn.Parameter(torch.tensor(cluster_centers_, dtype=torch.float32), requires_grad=True)
        self.coordinator = nn.Linear(d_layers[-1], n_clusters)
        self.final_head = nn.Linear(d_layers[-1], out_dim)

    def forward(self, x_num, x_cat):
        base_embedding = self.encoder(x_num, x_cat)
        logits = self.final_head(base_embedding)
        return logits, base_embedding

    def classify(self, x_num, x_cat):
        logits, _ = self.forward(x_num, x_cat)
        return logits
        
    def get_embedding(self, x_num, x_cat):
        _, base_embedding = self.forward(x_num, x_cat)
        return base_embedding

# -----------------
# 4. PTaRL 파이프라인 함수
# -----------------
def ptarl_pipeline(train_full_dataset, labeled_dataset, labeled_loader, val_loader, test_loader, y_test, info, *, epochs, patience=10, lr=1e-3):
    print("\n" + "#"*25 + " PTaRL PIPELINE " + "#"*25)

    set_seed(42)
    
    # --- 1단계: 프로토타입 초기화 ---
    print("--- Initializing prototypes using K-Means ---")
    n_clusters = info.get('num_classes', 10)
    d_layers = [128, 128]
    # 레이블된 데이터의 수치형 부분만 사용하여 클러스터링
    kmeans_data = labeled_dataset.tensors[0][:, :info['num_numerical']]
    if len(kmeans_data) < n_clusters:
        print(f"Warning: K-Means samples ({len(kmeans_data)}) < clusters ({n_clusters}). Using random init.")
        cluster_centers = np.random.rand(n_clusters, d_layers[-1])
    else:
        kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10).fit(kmeans_data)
        # K-Means 중심점 차원과 모델의 프로토타입 차원을 맞추기
        temp_mlp = nn.Linear(kmeans.cluster_centers_.shape[1], d_layers[-1])
        cluster_centers = temp_mlp(torch.tensor(kmeans.cluster_centers_, dtype=torch.float32)).detach().numpy()
    
    # --- 2단계: 준지도 학습을 위한 데이터 준비 ---
    is_semi_supervised = len(labeled_dataset) < len(train_full_dataset)
    final_train_loader = labeled_loader
    
    if is_semi_supervised and len(labeled_dataset) > 0:
        print("--- Running in Semi-Supervised Mode: Generating Pseudo-Labels ---")
        initial_model = PTaRL(
            num_numerical=info['num_numerical'], out_dim=info['num_classes'],
            categories=info.get('categorical_cardinalities'), n_clusters=n_clusters,
            cluster_centers_=cluster_centers, d_layers=d_layers, dropout=0.1, d_embedding=32
        ).to(device)
        optimizer_init = optim.AdamW(initial_model.parameters(), lr=lr)
        criterion_init = nn.CrossEntropyLoss()
        for _ in range(15):
            for x_batch, y_batch in labeled_loader:
                x_num, x_cat = x_batch[:, :info['num_numerical']], x_batch[:, info['num_numerical']:]
                logits, _ = initial_model(x_num.to(device), x_cat.to(device))
                loss = criterion_init(logits, y_batch.to(device))
                optimizer_init.zero_grad(); loss.backward(); optimizer_init.step()
        
        initial_model.eval()
        with torch.no_grad():
            unlabeled_data = train_full_dataset.tensors[0]
            unlabeled_num, unlabeled_cat = unlabeled_data[:, :info['num_numerical']], unlabeled_data[:, info['num_numerical']:]
            pseudo_logits, _ = initial_model(unlabeled_num.to(device), unlabeled_cat.to(device))
            pseudo_labels = torch.argmax(pseudo_logits, dim=1).cpu()

        # 원본 레이블과 의사 레이블을 합쳐 새로운 학습 데이터셋 구성
        combined_y = pseudo_labels
        combined_y[:len(labeled_dataset)] = labeled_dataset.tensors[1] # 실제 레이블 부분은 유지
        final_train_dataset = TensorDataset(train_full_dataset.tensors[0], combined_y)
        final_train_loader = DataLoader(final_train_dataset, batch_size=128, shuffle=True)
    else:
        print("--- Running in Supervised Mode ---")

    # --- 3단계: 최종 모델 학습 ---
    print(f"--- Starting Final PTaRL Training ({epochs} Epochs) ---")
    model = PTaRL(
        num_numerical=info['num_numerical'], out_dim=info['num_classes'],
        categories=info.get('categorical_cardinalities'), n_clusters=n_clusters,
        cluster_centers_=cluster_centers, d_layers=d_layers, dropout=0.1, d_embedding=32
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    ce_criterion, ot_criterion = nn.CrossEntropyLoss(), nn.MSELoss()
    best_val_loss, patience_counter, best_model_state = float('inf'), 0, None

    for epoch in range(epochs):
        model.train()
        for x_batch, y_batch in final_train_loader:
            x_num, x_cat = x_batch[:, :info['num_numerical']], x_batch[:, info['num_numerical']:]
            x_num, x_cat, y_b = x_num.to(device), x_cat.to(device), y_batch.to(device)
            logits, base_emb = model(x_num, x_cat)
            
            ce_loss = ce_criterion(logits, y_b)
            prototypes_norm = F.normalize(model.prototypes, p=2, dim=1)
            identity = torch.eye(n_clusters, device=device)
            ortho_loss = torch.mean((torch.matmul(prototypes_norm, prototypes_norm.T) - identity) ** 2)
            target_prototypes = model.prototypes[y_b]
            ot_loss = ot_criterion(base_emb, target_prototypes)

            loss = ce_loss + 0.1 * ortho_loss + 0.1 * ot_loss
            optimizer.zero_grad(); loss.backward(); optimizer.step()

        # 검증
        model.eval(); current_val_loss = 0
        with torch.no_grad():
            for x_val_batch, y_val_batch in val_loader:
                x_v_num, x_v_cat = x_val_batch[:, :info['num_numerical']], x_val_batch[:, info['num_numerical']:]
                logits_val, _ = model(x_v_num.to(device), x_v_cat.to(device))
                val_loss = ce_criterion(logits_val, y_val_batch.to(device))
                current_val_loss += val_loss.item()
        
        avg_val_loss = current_val_loss / len(val_loader) if len(val_loader) > 0 else 0
        if (epoch + 1) % 10 == 0: print(f"Epoch {epoch+1}/{epochs}, Val Loss: {avg_val_loss:.4f}")
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss; best_model_state = copy.deepcopy(model.state_dict()); patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= patience: print(f"Early stopping at epoch {epoch+1}"); break
            
    if best_model_state: model.load_state_dict(best_model_state)
    
    # --- 최종 평가 ---
    print("\n" + "="*20 + " FINAL EVALUATION " + "="*20)
    model.eval(); all_preds = []
    with torch.no_grad():
        for x_b, _ in test_loader:
            x_num, x_cat = x_b[:, :info['num_numerical']], x_b[:, info['num_numerical']:]
            preds = torch.argmax(model.classify(x_num.to(device), x_cat.to(device)), dim=1)
            all_preds.extend(preds.cpu().numpy())
            
    report = classification_report(y_test.numpy(), all_preds, target_names=[str(c) for c in info['y_encoder'].classes_], output_dict=True, zero_division=0)
    print("\n--- Classification Report: PTaRL on Test Set ---")
    print(pd.DataFrame(report).transpose().round(4))

    return model, report