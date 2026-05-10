# -----------------
# 1. 라이브러리 임포트 및 기본 설정
# -----------------
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report
import copy
import os
import warnings
from utils.data_utils import set_seed

# 경고 메시지 무시
warnings.filterwarnings('ignore')

# GPU 사용 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# -----------------
# 2. 모델 하이퍼파라미터 Config
# -----------------
class OursConfig:
    def __init__(self):
        # Architecture
        self.embed_dim = 128
        self.cat_embed_dim = 128
        self.depth = 4
        self.n_heads = 8
        self.dropout = 0.1
        
        # Pre-training (DINO)
        self.dino_out_dim = 256
        self.global_keep_ratio = 0.9
        self.local_keep_ratio = 0.4
        self.noise_std = 0.01
        self.ema_momentum = 0.996
        self.pretrain_lr = 1e-3
        
        # Fine-tuning (SoftNCA)
        self.final_embed_dim = 128
        self.nca_sample_ratio = 0.4
        self.finetune_lr = 1e-4
        
        # Pseudo-labeling
        self.confidence_threshold = 0.95

# ---------------------------------------------------------
# 3. Model Architecture (GATE Encoder & Layers)
# ---------------------------------------------------------
class GATE_Layer(nn.Module):
    def __init__(self, dim, n_heads=8, dropout=0.1):
        super().__init__()
        self.norm_attn = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(embed_dim=dim, num_heads=n_heads, batch_first=True, dropout=dropout)
        self.value_proj = nn.Linear(dim, dim)
        self.gate_proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU())
        self.norm_out = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x_norm = self.norm_attn(x)
        attn_out, _ = self.attention(x_norm, x_norm, x_norm)
        value = self.value_proj(x)
        gate = self.gate_proj(attn_out)
        gated_signal = value * gate
        out = self.norm_out(x + self.dropout(gated_signal))
        return out

class AttentionPooling(nn.Module):
    def __init__(self, embed_dim, n_heads=4):
        super().__init__()
        self.query_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=n_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x_tokens):
        batch_size = x_tokens.size(0)
        query = self.query_token.expand(batch_size, -1, -1)
        attn_output, _ = self.attention(query, x_tokens, x_tokens)
        return self.norm(attn_output).squeeze(1)

class GATE_Encoder(nn.Module):
    def __init__(self, num_numerical, cat_cardinalities, config: OursConfig): 
        super().__init__()
        self.num_numerical = num_numerical
        
        self.cat_embedders = nn.ModuleList([nn.Embedding(card, config.cat_embed_dim) for card in cat_cardinalities])
        self.num_projectors = nn.ModuleList([nn.Linear(1, config.embed_dim) for _ in range(num_numerical)])
        self.cat_projectors = nn.ModuleList([nn.Linear(config.cat_embed_dim, config.embed_dim) for _ in cat_cardinalities])
        
        self.layers = nn.ModuleList([
            GATE_Layer(dim=config.embed_dim, n_heads=config.n_heads, dropout=config.dropout)
            for _ in range(config.depth)
        ])
        
        self.pooling = AttentionPooling(config.embed_dim, n_heads=config.n_heads)

    def forward(self, x, return_attention=False):
        x_num = x[:, :self.num_numerical]
        x_cat = x[:, self.num_numerical:].long()
        
        num_tokens = [proj(x_num[:, i].unsqueeze(-1)).unsqueeze(1) for i, proj in enumerate(self.num_projectors)]
        cat_tokens = [proj(emb(x_cat[:, i])).unsqueeze(1) for i, (emb, proj) in enumerate(zip(self.cat_embedders, self.cat_projectors))]
        
        tokens = torch.cat(num_tokens + cat_tokens, dim=1)
        for layer in self.layers: tokens = layer(tokens)
        pooled_output = self.pooling(tokens)
        
        if return_attention: return pooled_output, None
        return pooled_output

class DINOHead(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out_dim))
    def forward(self, x): return self.net(x)

class DINOPretrainModel(nn.Module):
    def __init__(self, encoder, head):
        super().__init__(); self.encoder, self.head = encoder, head
    def forward(self, x, return_attention=False):
        encoder_output = self.encoder(x, return_attention=return_attention)
        if return_attention:
            embedding, attn_weights = encoder_output
            return self.head(embedding), attn_weights
        else:
            embedding = encoder_output
            return self.head(embedding)

class MetricLearningModel(nn.Module):
    def __init__(self, encoder, embed_dim, final_embed_dim):
        super().__init__()
        self.encoder = encoder
        self.embedding_head = nn.Linear(embed_dim, final_embed_dim)
        self.softnca_temperature = nn.Parameter(torch.tensor(0.1, device=device), requires_grad=True)
    def forward(self, x):
        embedding = self.embedding_head(self.encoder(x))
        return F.normalize(embedding, p=2, dim=-1)
    def get_embedding(self, x):
        return self.forward(x)

class SoftNCALoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, batch_embeddings, batch_labels, neighbor_embeddings, neighbor_labels, temperature):
        distances = torch.cdist(batch_embeddings, neighbor_embeddings, p=2)
        self_mask = (distances < 1e-5)
        logits = -distances / (temperature + 1e-8)
        logits = logits.masked_fill(self_mask, -1e9)
        similarities = F.softmax(logits, dim=1)
        mask = (batch_labels.unsqueeze(1) == neighbor_labels.unsqueeze(0)).float()
        pos_probs = (similarities * mask).sum(dim=1)
        loss = -torch.log(pos_probs + 1e-8).mean()
        return loss

def get_all_embeddings_batched(model, data_x, batch_size=1024):
    model.eval()
    all_embeddings = []
    dataset = TensorDataset(data_x)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (x_batch,) in loader:
            x_batch = x_batch.to(device)
            embeddings = model.get_embedding(x_batch)
            all_embeddings.append(embeddings.cpu())
    return torch.cat(all_embeddings, dim=0).to(device)

# ---------------------------------------------------------
# 4. Final Pipeline
# ---------------------------------------------------------
def gate_pipeline(
    train_full_loader, labeled_dataset, labeled_loader, unlabeled_dataset, unlabeled_loader,
    val_loader, test_loader, y_test, info, *,
    pretrain_epochs, finetune_epochs, patience=10,
    label_ratio, config: OursConfig = None
):
    if config is None: config = OursConfig()
    set_seed(42)

    def stage1_dino_pretrain(epochs, lr):
        print(f"--- [Step 1] DINO Pre-training ({epochs} epochs) ---")
        encoder = GATE_Encoder(info['num_numerical'], info['categorical_cardinalities'], config)
        student = DINOPretrainModel(copy.deepcopy(encoder), DINOHead(config.embed_dim, config.dino_out_dim)).to(device)
        teacher = DINOPretrainModel(copy.deepcopy(encoder), DINOHead(config.embed_dim, config.dino_out_dim)).to(device)
        teacher.load_state_dict(student.state_dict())
        
        class DINOLoss(nn.Module):
            def __init__(self, out_dim):
                super().__init__(); self.s_temp, self.t_temp = 0.1, 0.04
                self.c_momentum = 0.9
                self.register_buffer("center", torch.zeros(1, out_dim))
            def forward(self, s_out, t_out):
                s_sm = F.log_softmax(s_out / self.s_temp, dim=-1); t_sm = F.softmax((t_out - self.center) / self.t_temp, dim=-1).detach()
                loss = -(t_sm * s_sm).sum(dim=-1).mean()
                with torch.no_grad(): self.center.mul_(self.c_momentum).add_(torch.mean(t_out.detach(), dim=0, keepdim=True) * (1 - self.c_momentum))
                return loss
                
        optimizer = optim.AdamW(student.parameters(), lr=lr)
        loss_fn = DINOLoss(config.dino_out_dim).to(device)

        def random_feature_drop(x, keep_ratio):
            batch_size, num_feats = x.shape
            k = max(1, int(keep_ratio * num_feats))
            
            # 1. 유지할 변수 선택 (마스크 생성)
            indices_to_keep = torch.argsort(torch.rand(batch_size, num_feats, device=x.device), dim=1)[:, :k]
            mask = torch.zeros_like(x, dtype=torch.bool).scatter_(1, indices_to_keep, True)
            
            x_view = x.clone()
            num_num = info['num_numerical']
            cat_cards = info['categorical_cardinalities']
            
            # 2. 연속형 변수 처리 (0 ~ num_num - 1)
            # 마스킹된 부분은 0.0 (평균)으로 대치하고, 살아남은 변수에 가우시안 노이즈 추가
            if num_num > 0:
                num_mask = mask[:, :num_num]
                x_view[:, :num_num] = torch.where(num_mask, x[:, :num_num], torch.zeros_like(x[:, :num_num]))
                x_view[:, :num_num] += torch.randn_like(x_view[:, :num_num]) * config.noise_std
                
            # 3. 범주형 변수 처리 (num_num ~ 끝)
            # 마스킹된 부분은 0이 아닌 <unknown> 토큰 인덱스(card - 1)로 명확히 대치하고, 실수 노이즈는 제외
            if len(cat_cards) > 0:
                for i, card in enumerate(cat_cards):
                    col_idx = num_num + i
                    col_mask = mask[:, col_idx]
                    mask_idx_val = float(card - 1) # <unknown> 클래스의 인덱스
                    x_view[:, col_idx] = torch.where(col_mask, x[:, col_idx], torch.full_like(x[:, col_idx], mask_idx_val))
            
            return x_view

            
        for epoch in range(epochs):
            for x_batch in train_full_loader:
                x = x_batch[0].to(device)
                student.train()
                global_view = random_feature_drop(x, keep_ratio=config.global_keep_ratio)
                local_view = random_feature_drop(x, keep_ratio=config.local_keep_ratio)
                s_out_local, _ = student(local_view, return_attention=True)
                with torch.no_grad(): t_out_global, _ = teacher(global_view, return_attention=True)
                loss = loss_fn(s_out_local, t_out_global)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                with torch.no_grad():
                    for p_t, p_s in zip(teacher.parameters(), student.parameters()): 
                        p_t.data.mul_(config.ema_momentum).add_(p_s.data * (1 - config.ema_momentum))
        return student.encoder.eval()

    def stage2_modern_nca_finetune(name, pretrained_encoder, epochs, lr, train_dataset, train_loader):
        print(f"--- {name} ({epochs} epochs) ---")
        model = MetricLearningModel(copy.deepcopy(pretrained_encoder), config.embed_dim, config.final_embed_dim).to(device)
        if len(train_dataset) == 0: return model.eval()
        loss_fn = SoftNCALoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr)
        
        all_train_x, all_train_y = train_dataset.tensors[0], train_dataset.tensors[1].to(device)
        best_val_loss = float('inf'); best_model_state = None; wait = 0
        
        for epoch in range(epochs):
            model.train()
            all_train_embeddings = get_all_embeddings_batched(model, all_train_x)
            
            for x_b, y_b in train_loader:
                x_b, y_b = x_b.to(device), y_b.to(device).long()
                optimizer.zero_grad()
                z_b = model.get_embedding(x_b)
                num_neighbors = len(all_train_embeddings)
                num_to_sample = int(num_neighbors * config.nca_sample_ratio)
                if num_to_sample > 0:
                    sampled_indices = torch.randperm(num_neighbors, device=all_train_y.device)[:num_to_sample]
                    loss = loss_fn(z_b, y_b, all_train_embeddings[sampled_indices], all_train_y[sampled_indices], model.softnca_temperature)
                    loss.backward()
                    optimizer.step()
                    
            model.eval(); total_val_loss = 0.0
            with torch.no_grad():
                val_all_train_x, val_all_train_y = labeled_dataset.tensors[0], labeled_dataset.tensors[1].to(device)
                if len(val_all_train_x) > 0 and len(val_loader.dataset) > 0:
                    all_train_embeddings_val = get_all_embeddings_batched(model, val_all_train_x)
                    for x_v, y_v in val_loader:
                        x_v, y_v = x_v.to(device), y_v.to(device)
                        embeddings_v = model.get_embedding(x_v)
                        total_val_loss += loss_fn(embeddings_v, y_v.long(), all_train_embeddings_val, val_all_train_y, model.softnca_temperature).item() * len(x_v)
            avg_val_loss = total_val_loss / len(val_loader.dataset) if len(val_loader.dataset) > 0 else 0
            if (epoch + 1) % 10 == 0:
                print(f"Fine-tune Epoch {epoch+1}/{epochs} | Val Loss {avg_val_loss:.4f}")
            if avg_val_loss < best_val_loss:
                best_val_loss, best_model_state, wait = avg_val_loss, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= patience: 
                    print(f"Early stopping at epoch {epoch+1}"); break
        
        if best_model_state: model.load_state_dict(best_model_state)
        return model.eval()

    if label_ratio >= 1.0:
        print("\n>>> Running in FULLY-SUPERVISED mode...")
        pretrained_encoder = stage1_dino_pretrain(pretrain_epochs, config.pretrain_lr) if pretrain_epochs > 0 else GATE_Encoder(info['num_numerical'], info['categorical_cardinalities'], config).to(device)
        final_model = stage2_modern_nca_finetune("Fine-tuning on 100% Labeled Data", pretrained_encoder, finetune_epochs, config.finetune_lr, labeled_dataset, labeled_loader)
    else:
        print("\n>>> Running in SEMI-SUPERVISED mode (Pseudo-Labeling)...")
        def generate_pseudo_labels(model, unlabeled_loader):
            print(f"--- [Step 3] Generating Pseudo-Labels ---")
            model.eval()
            pseudo_labels, pseudo_features = [], []
            all_train_x, all_train_y = labeled_dataset.tensors[0], labeled_dataset.tensors[1].to(device)
            if len(all_train_x) == 0: 
                print("No labeled data available to generate pseudo-labels."); return None, None
            
            with torch.no_grad():
                all_train_embeddings = get_all_embeddings_batched(model, all_train_x)
                for x_batch in unlabeled_loader:
                    x_unlabeled = x_batch[0].to(device)
                    distances = torch.cdist(model.get_embedding(x_unlabeled), all_train_embeddings)
                    similarities = F.softmax(-distances / model.softnca_temperature.item(), dim=1)
                    pred_probs = torch.zeros(len(x_unlabeled), info['num_classes'], device=device)
                    pred_probs.scatter_add_(1, all_train_y.unsqueeze(0).expand(len(x_unlabeled), -1), similarities)
                    max_probs, preds = torch.max(pred_probs, dim=1)
                    confident_mask = max_probs > config.confidence_threshold
                    if confident_mask.sum() > 0:
                        pseudo_features.append(x_unlabeled[confident_mask].cpu())
                        pseudo_labels.append(preds[confident_mask].cpu())

            if len(pseudo_features) > 0:
                X_pseudo, y_pseudo = torch.cat(pseudo_features, dim=0), torch.cat(pseudo_labels, dim=0)
                print(f"Generated {len(y_pseudo)} pseudo-labels.")
                return X_pseudo, y_pseudo
            else:
                print("No pseudo-labels generated."); return None, None




        pretrained_encoder = stage1_dino_pretrain(pretrain_epochs, config.pretrain_lr) if pretrain_epochs > 0 else GATE_Encoder(info['num_numerical'], info['categorical_cardinalities'], config).to(device)
        initial_model = stage2_modern_nca_finetune("[Step 2] 1st Fine-tuning", pretrained_encoder, finetune_epochs, config.finetune_lr, labeled_dataset, labeled_loader)
        
        X_pseudo, y_pseudo = generate_pseudo_labels(initial_model, unlabeled_loader)
        
        if X_pseudo is None:
            final_model = initial_model
        else:
            X_combined = torch.cat([labeled_dataset.tensors[0], X_pseudo], dim=0)
            y_combined = torch.cat([labeled_dataset.tensors[1], y_pseudo], dim=0)
            combined_loader = DataLoader(TensorDataset(X_combined, y_combined.long()), batch_size=labeled_loader.batch_size, shuffle=True)
            final_model = stage2_modern_nca_finetune("[Step 4 & 5] 2nd Fine-tuning", copy.deepcopy(initial_model.encoder), finetune_epochs, config.finetune_lr, combined_loader.dataset, combined_loader)

    final_model.eval(); all_preds = []
    with torch.no_grad():
        all_train_x_eval, all_train_y_eval = labeled_dataset.tensors[0], labeled_dataset.tensors[1].to(device)
        if len(all_train_x_eval) == 0:
            report = classification_report(y_test.cpu().numpy(), np.zeros_like(y_test.cpu().numpy()), output_dict=True, zero_division=0)
        else:
            all_train_embeddings = get_all_embeddings_batched(final_model, all_train_x_eval)
            for x_b, _ in test_loader:
                x_b = x_b.to(device)
                distances = torch.cdist(final_model.get_embedding(x_b), all_train_embeddings)
                similarities = F.softmax(-distances / final_model.softnca_temperature.item(), dim=1)
                pred_probs = torch.zeros(len(x_b), info['num_classes'], device=device)
                pred_probs.scatter_add_(1, all_train_y_eval.unsqueeze(0).expand(len(x_b), -1), similarities)
                all_preds.extend(torch.argmax(pred_probs, dim=1).cpu().numpy())
            report = classification_report(y_test.cpu().numpy(), all_preds, output_dict=True, zero_division=0)
        
    print("\n--- Classification Report: Ours on Test Set ---")
    print(pd.DataFrame(report).transpose().round(4))
    
    return final_model, report
