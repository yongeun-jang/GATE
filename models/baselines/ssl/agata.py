import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import copy
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, TensorDataset
import copy
from utils.data_utils import set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------
# SAINT 아키텍처 (AGATa 백본)
# -----------------
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim), nn.Dropout(dropout)
        )
    def forward(self, x): return self.net(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.1):
        super().__init__()
        self.heads, self.scale = heads, (dim // heads) ** -0.5
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim)
    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.reshape(b, n, h, -1).transpose(1, 2), qkv)
        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        self.attention_scores = dots.softmax(dim=-1)
        out = torch.einsum('bhij,bhjd->bhid', self.attention_scores, v)
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, mlp_dim, dropout=0.1):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim), MultiHeadAttention(dim, heads, dropout)
        self.norm2, self.ff = nn.LayerNorm(dim), FeedForward(dim, mlp_dim, dropout)
    def forward(self, x):
        x = self.attn(self.norm1(x)) + x
        return self.ff(self.norm2(x)) + x

class IntersampleBlock(nn.Module):
    def __init__(self, dim, num_features, heads, mlp_dim, dropout=0.1):
        super().__init__()
        full_dim = dim * num_features
        self.norm1, self.attn = nn.LayerNorm(dim), MultiHeadAttention(full_dim, heads, dropout)
        self.norm2, self.ff = nn.LayerNorm(dim), FeedForward(dim, mlp_dim, dropout)
    def forward(self, x):
        b, n, d = x.shape
        residual = x
        x_norm = self.norm1(x)
        x_reshaped = x_norm.reshape(1, b, n * d)
        attn_out = self.attn(x_reshaped)
        x = attn_out.reshape(b, n, d) + residual
        return self.ff(self.norm2(x)) + x

class EmbeddingModule(nn.Module):
    def __init__(self, dim, num_numerical, cat_cardinalities):
        super().__init__()
        self.num_numerical = num_numerical
        self.num_categorical = len(cat_cardinalities)
        self.numerical_embedders = nn.ModuleList([nn.Linear(1, dim) for _ in range(num_numerical)])
        self.categorical_embedders = nn.ModuleList([nn.Embedding(card, dim) for card in cat_cardinalities])
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
    def forward(self, x):
        b, _ = x.shape
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x_num = x[:, :self.num_numerical]
        x_cat = x[:, self.num_numerical:].long()
        emb_num = [self.numerical_embedders[i](x_num[:, i].unsqueeze(-1).unsqueeze(-1)) for i in range(self.num_numerical)]
        emb_cat = [self.categorical_embedders[i](x_cat[:, i]).unsqueeze(1) for i in range(self.num_categorical)] if self.num_categorical > 0 else []
        return torch.cat([cls_tokens] + emb_num + emb_cat, dim=1)

class SAINT(nn.Module):
    def __init__(self, dim, num_numerical, cat_cardinalities, num_classes, depth, heads, mlp_dim):
        super().__init__()
        self.embedding = EmbeddingModule(dim, num_numerical, cat_cardinalities)
        num_features_with_cls = num_numerical + len(cat_cardinalities) + 1
        self.layers = nn.ModuleList([
            nn.ModuleList([
                TransformerBlock(dim, heads, mlp_dim), 
                IntersampleBlock(dim, num_features_with_cls, heads, mlp_dim)
            ]) for _ in range(depth)
        ])
        self.projection_head = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, 128))
        self.denoising_head = nn.ModuleList()
        for _ in range(num_numerical):
            self.denoising_head.append(nn.Sequential(nn.Linear(dim, mlp_dim), nn.ReLU(), nn.Linear(mlp_dim, 1)))
        for card in cat_cardinalities:
            self.denoising_head.append(nn.Sequential(nn.Linear(dim, mlp_dim), nn.ReLU(), nn.Linear(mlp_dim, card)))
        self.fine_tuning_head = nn.Linear(dim, num_classes)

    def get_cls_embedding(self, x):
        x_processed = self.embedding(x)
        for self_attn, inter_attn in self.layers:
            x_processed = self_attn(x_processed)
            x_processed = inter_attn(x_processed)
        return x_processed[:, 0]
    
    def classify(self, x):
        return self.fine_tuning_head(self.get_cls_embedding(x))

    def pretrain_forward(self, x, x_aug):
        z_orig = self.projection_head(self.get_cls_embedding(x))
        z_aug = self.projection_head(self.get_cls_embedding(x_aug))
        x_processed_aug = self.embedding(x_aug)
        for self_attn, inter_attn in self.layers:
            x_processed_aug = self_attn(x_processed_aug)
            x_processed_aug = inter_attn(x_processed_aug)
        reconstructions = [self.denoising_head[i](x_processed_aug[:, 1+i]) for i in range(len(self.denoising_head))]
        return z_orig, z_aug, reconstructions

    def get_attention_scores(self, x):
        x = self.embedding(x)
        for i, (self_attn, inter_attn) in enumerate(self.layers):
            x = self_attn(x)
            if i == len(self.layers) - 1:
                return self_attn.attn.attention_scores
            x = inter_attn(x)

# -----------------
# AGATa 아키텍처
# -----------------
class AGATa(nn.Module):
    def __init__(self, saint_backbone):
        super().__init__()
        self.backbone = saint_backbone

    def classify(self, x):
        return self.backbone.classify(x)

    def get_cls_embedding(self, x):
        return self.backbone.get_cls_embedding(x)

    def pretrain_forward(self, x, x_aug):
        return self.backbone.pretrain_forward(x, x_aug)

    def get_attention_scores(self, x):
        return self.backbone.get_attention_scores(x)

# -----------------
# Attention-Guided 증강 (AGATa 핵심)
# -----------------
def agata_augmentation_gpu(model, x, k=0.4):
    b, n = x.shape[0], x.shape[1]
    x = x.to(device)
    with torch.no_grad():
        attn_scores = model.get_attention_scores(x)
        if attn_scores is None: return x
        attn_scores = attn_scores[:, :, 1:, 1:]
    feature_importance = attn_scores.mean(dim=(1, 2))
    num_to_augment = int(n * k)
    _, indices_to_augment = torch.topk(feature_importance, num_to_augment, largest=False, dim=1)
    x_aug = x.clone()
    aug_choice = np.random.choice(['mask', 'shuffle'])
    for i in range(b):
        if aug_choice == 'mask':
            x_aug[i, indices_to_augment[i]] = 0
        else: # shuffle
            perm_idx = torch.randperm(b, device=device)[i]
            x_aug[i, indices_to_augment[i]] = x[perm_idx, indices_to_augment[i]]
    return x_aug

# -----------------
# AGATa 파이프라인 함수
# -----------------
def agata_pipeline(
    train_full_loader, labeled_loader, val_loader, test_loader, y_test, info, 
    pretrain_epochs=0, finetune_epochs=150, patience=10):
    print("\n" + "#"*25 + " AGATa PIPELINE " + "#"*25)

    set_seed(42)
    
    backbone = SAINT(
        dim=32,
        num_numerical=info['num_numerical'],
        cat_cardinalities=info['categorical_cardinalities'],
        num_classes=info['num_classes'],
        depth=4,
        heads=4,
        mlp_dim=64
    ).to(device)
    model = AGATa(backbone).to(device)
    print(f"--- Starting AGATa Pre-training ({pretrain_epochs} Epochs) ---")
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    mse_loss, ce_loss = nn.MSELoss(), nn.CrossEntropyLoss()
    for epoch in range(pretrain_epochs):
        model.train()
        for x_batch in train_full_loader:
            x = x_batch[0].to(device)
            x_aug = agata_augmentation_gpu(model, x)
            z_orig, z_aug, recons = model.pretrain_forward(x, x_aug)
            contrastive_loss = -torch.diag(torch.nn.functional.cosine_similarity(z_orig, z_aug, dim=-1)).mean()
            denoising_loss = 0
            if recons:
                for i in range(len(recons)):
                    if i < info['num_numerical']:
                        denoising_loss += mse_loss(recons[i].squeeze(), x[:, i])
                    else:
                        denoising_loss += ce_loss(recons[i], x[:, i].long())
            loss = contrastive_loss + 10 * denoising_loss if denoising_loss != 0 else contrastive_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Fine-tuning with early stopping (SAINT 파이프라인 재활용)
    print(f"\n" + "="*20 + f" Fine-tuning AGATa ({finetune_epochs} Epochs) with Early Stopping START " + "="*20)
    if len(labeled_loader.dataset) == 0:
        print("WARNING: No labeled data for fine-tuning. Skipping.")
        model.eval()
        with torch.no_grad():
            preds = torch.cat([torch.argmax(model.classify(x_b[0].to(device)), dim=1) for x_b in test_loader])
        report = classification_report(y_test.numpy(), preds.cpu().numpy(), target_names=[str(c) for c in info['y_encoder'].classes_], output_dict=True, zero_division=0)
        print(f"\n--- Classification Report: AGATa on Test Set (Before Fine-tuning) ---")
        print(pd.DataFrame(report).transpose().round(4))
        return model, report

    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(finetune_epochs):
        model.train()
        for x_batch, y_batch in labeled_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            outputs = model.classify(x_batch)
            loss = criterion(outputs, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # 검증
        model.eval()
        current_val_loss = 0
        with torch.no_grad():
            for x_val_batch, y_val_batch in val_loader:
                x_val_batch = x_val_batch.to(device)
                y_val_batch = y_val_batch.to(device)
                outputs_val = model.classify(x_val_batch)
                val_loss = criterion(outputs_val, y_val_batch)
                current_val_loss += val_loss.item()
        
        avg_val_loss = current_val_loss / len(val_loader) if len(val_loader) > 0 else 0
        print(f"Fine-tune Epoch {epoch+1:3d}/{finetune_epochs:3d} | Validation Loss: {avg_val_loss:.4f}")

        # Early Stopping 로직
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
            
    # 최종 평가
    print("\n--- Evaluating with Best Model on Test Set ---")
    if best_model_state:
        model.load_state_dict(best_model_state)
    
    model.eval()
    with torch.no_grad():
        preds = torch.cat([torch.argmax(model.classify(x_b[0].to(device)), dim=1) for x_b in test_loader])
        
    report = classification_report(y_test.numpy(), preds.cpu().numpy(), target_names=[str(c) for c in info['y_encoder'].classes_], output_dict=True, zero_division=0)
    print(f"\n--- Classification Report: AGATa on Test Set ---")
    print(pd.DataFrame(report).transpose().round(4))
    
    return model, report
