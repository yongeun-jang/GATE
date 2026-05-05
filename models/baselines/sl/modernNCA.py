import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
import copy
from utils.data_utils import set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PLREncoding(nn.Module):
    """ModernNCA의 수치형 데이터 인코더"""
    def __init__(self, num_numerical_features, embedding_dim, n_freqs=16):
        super().__init__()
        self.linear = nn.Linear(2 * n_freqs, embedding_dim)
        self.freqs = nn.Parameter(torch.randn(num_numerical_features, n_freqs), requires_grad=False)

    def forward(self, x_num):
        x_proj = x_num.unsqueeze(-1) * self.freqs
        x_periodic = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
        return nn.functional.relu(self.linear(x_periodic))

class EnhancedEncoder(nn.Module):
    """ModernNCA의 MLP 기반 인코더"""
    def __init__(self, num_numerical, num_onehot_cat, plr_embedding_dim, num_layers, hidden_dim, output_dim):
        super().__init__()
        self.num_numerical = num_numerical
        self.plr_encoding = PLREncoding(num_numerical, plr_embedding_dim)
        full_input_dim = (num_numerical * plr_embedding_dim) + num_onehot_cat
        layers = []
        current_dim = full_input_dim
        for _ in range(num_layers):
            layers.extend([
                nn.BatchNorm1d(current_dim), nn.Linear(current_dim, hidden_dim),
                nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim, current_dim)
            ])
        layers.append(nn.Linear(current_dim, output_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        x_num = x[:, :self.num_numerical]
        x_cat = x[:, self.num_numerical:]
        x_num_embedded = self.plr_encoding(x_num).view(x.size(0), -1)
        x_full = torch.cat([x_num_embedded, x_cat], dim=1)
        return self.mlp(x_full)

class ModernNCAModel(nn.Module):
    """ModernNCA 모델 래퍼"""
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head
    def forward(self, x):
        return self.head(self.encoder(x))
    def get_embedding(self, x):
        return self.forward(x)
    def classify(self, x): # 평가 시 t-SNE를 위한 공용 인터페이스
        return self.forward(x)


# -----------------
# 4. ModernNCA 파이프라인 함수 (수정된 버전)
# -----------------
def modern_nca_pipeline(labeled_dataset, labeled_loader, val_loader, test_loader, y_test, info, *, total_epochs, patience=10, lr=1e-3):
    print("\n" + "#"*25 + " ModernNCA PIPELINE " + "#"*25)
    
    set_seed(42)
    
    PLR_DIM, HIDDEN_DIM, OUT_DIM = 32, 128, 64
    
    encoder = EnhancedEncoder(
        num_numerical=info['num_numerical'], num_onehot_cat=info['cat_features_onehot_dim'],
        plr_embedding_dim=PLR_DIM, num_layers=2, hidden_dim=HIDDEN_DIM, output_dim=OUT_DIM
    )
    model = ModernNCAModel(encoder, nn.Identity()).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    
    y_labeled_onehot = nn.functional.one_hot(labeled_dataset.tensors[1], num_classes=info['num_classes']).float().to(device)
    
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    print(f"--- Starting ModernNCA Training ({total_epochs} epochs) on {len(labeled_dataset)} labeled samples ---")
    for epoch in range(total_epochs):
        model.train()
        for x_batch, y_batch_indices in labeled_loader:
            x_batch = x_batch.to(device)
            num_neighbors = int(len(labeled_dataset) * 0.5)
            neighbor_indices = torch.randperm(len(labeled_dataset))[:num_neighbors]
            x_neighbors = labeled_dataset.tensors[0][neighbor_indices].to(device)
            y_neighbors_onehot_sampled = y_labeled_onehot[neighbor_indices]
            
            phi_x_batch = model(x_batch)
            with torch.no_grad():
                phi_x_neighbors = model(x_neighbors)
            
            dist_matrix = torch.cdist(phi_x_batch, phi_x_neighbors)
            y_batch_onehot = nn.functional.one_hot(y_batch_indices, num_classes=info['num_classes']).float().to(device)
            pred_probs = torch.matmul(nn.functional.softmax(-dist_matrix, dim=1), y_neighbors_onehot_sampled)
            loss = - (y_batch_onehot * torch.log(pred_probs + 1e-8)).sum(dim=1).mean()
            
            optimizer.zero_grad(); loss.backward(); optimizer.step()

        # 검증
        model.eval(); current_val_loss = 0
        with torch.no_grad():
            train_embeddings = model(labeled_dataset.tensors[0].to(device))
            for x_val_batch, y_val_batch in val_loader:
                val_emb = model(x_val_batch.to(device))
                val_labels_onehot = nn.functional.one_hot(y_val_batch, num_classes=info['num_classes']).float().to(device)
                dist_matrix_val = torch.cdist(val_emb, train_embeddings)
                pred_probs_val = torch.matmul(nn.functional.softmax(-dist_matrix_val, dim=1), y_labeled_onehot)
                val_loss = - (val_labels_onehot * torch.log(pred_probs_val + 1e-8)).sum(1).mean()
                current_val_loss += val_loss.item()
        
        avg_val_loss = current_val_loss / len(val_loader) if len(val_loader) > 0 else 0
        print(f"Epoch {epoch+1:3d}/{total_epochs:3d} | Validation Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss; best_model_state = copy.deepcopy(model.state_dict()); patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}"); break
            
    # 최종 평가
    print("\n--- Evaluating with Best Model on Test Set ---")
    if best_model_state:
        model.load_state_dict(best_model_state)
    
    model.eval(); all_preds = []
    with torch.no_grad():
        train_embeddings = model(labeled_dataset.tensors[0].to(device))
        # 💡 [수정] 인자로 전달받은 test_loader를 직접 사용합니다.
        for x_b, _ in test_loader:
            test_embeddings = model(x_b.to(device))
            dist_mat = torch.cdist(test_embeddings, train_embeddings)
            weights = nn.functional.softmax(-dist_mat, dim=1)
            pred_probs = torch.matmul(weights, y_labeled_onehot)
            all_preds.extend(torch.argmax(pred_probs, dim=1).cpu().numpy())
            
    report = classification_report(y_test.numpy(), all_preds, target_names=[str(c) for c in info['y_encoder'].classes_], output_dict=True, zero_division=0)
    print("\n--- Classification Report: ModernNCA on Test Set ---")
    print(pd.DataFrame(report).transpose().round(4))
    
    return model, report