import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report
import pandas as pd
import numpy as np
import copy
import warnings
import os
from utils.data_utils import set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================================================================
# 1. FT-Transformer 모델 및 파이프라인
# ==============================================================================

class FTransformerBlock(nn.Module):
    """FT-Transformer의 기본 빌딩 블록 (Pre-Normalization 적용)"""
    def __init__(self, d_token, n_heads, d_ffn_factor, dropout, is_first_block=False):
        super().__init__()
        self.is_first_block = is_first_block
        self.attn = nn.MultiheadAttention(d_token, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_token)
        self.ffn = nn.Sequential(
            nn.Linear(d_token, int(d_token * d_ffn_factor)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(int(d_token * d_ffn_factor), d_token)
        )
        self.norm2 = nn.LayerNorm(d_token)

    def forward(self, x):
        if self.is_first_block:
            x = x + self.attn(x, x, x, need_weights=False)[0]
        else:
            x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)[0]
        x = x + self.ffn(self.norm2(x))
        return x

class FTTransformer(nn.Module):
    """FT-Transformer 모델 전체 아키텍처 (논문 기반)"""
    def __init__(self, num_numerical, cat_cardinalities, d_token, n_blocks, n_heads, d_ffn_factor, dropout, d_out):
        super().__init__()
        self.w_num = nn.Parameter(torch.randn(num_numerical, d_token))
        self.b_num = nn.Parameter(torch.randn(num_numerical, d_token))
        self.cat_embedders = nn.ModuleList([nn.Embedding(card, d_token) for card in cat_cardinalities])
        self.b_cat = nn.Parameter(torch.randn(len(cat_cardinalities), d_token)) if cat_cardinalities else None
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token))
        self.transformer_blocks = nn.ModuleList(
            [FTransformerBlock(d_token, n_heads, d_ffn_factor, dropout, is_first_block=(i == 0)) for i in range(n_blocks)]
        )
        self.final_norm = nn.LayerNorm(d_token)
        self.prediction_head = nn.Linear(d_token, d_out)
        
    def forward(self, x):
        num_numerical = self.w_num.shape[0]
        x_num = x[:, :num_numerical]
        x_cat = x[:, num_numerical:].long()
        t_num = x_num.unsqueeze(-1) * self.w_num + self.b_num
        t_cat_list = []
        if self.cat_embedders and self.b_cat is not None:
            for i, embedder in enumerate(self.cat_embedders):
                t_cat_list.append(embedder(x_cat[:, i]).unsqueeze(1) + self.b_cat[i])
        t = torch.cat([t_num] + t_cat_list, dim=1) if t_cat_list else t_num
        cls_tokens = self.cls_token.expand(t.shape[0], -1, -1)
        t = torch.cat([cls_tokens, t], dim=1)
        for block in self.transformer_blocks:
            t = block(t)
        cls_representation = self.final_norm(t[:, 0])
        return self.prediction_head(cls_representation)

def ft_transformer_pipeline(labeled_loader, val_loader, test_loader, y_test, info, *, epochs, patience=15, lr=1e-4):
    print("\n" + "#"*25 + " FT-Transformer PIPELINE " + "#"*25)

    set_seed(42)
    
    model = FTTransformer(
        num_numerical=info['num_numerical'],
        cat_cardinalities=info.get('categorical_cardinalities', []),
        d_token=192, n_blocks=4, n_heads=8, d_ffn_factor=4/3, dropout=0.1,
        d_out=info['num_classes']
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    best_val_loss, best_state, wait = float('inf'), None, 0
    print(f"--- Starting FT-Transformer Training ({epochs} epochs) ---")
    for epoch in range(epochs):
        if not labeled_loader.dataset:
            print("No labeled data, stopping training.")
            break
        model.train()
        for x_b, y_b in labeled_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            loss = criterion(model(x_b), y_b)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v, y_v = x_v.to(device), y_v.to(device)
                total_val_loss += criterion(model(x_v), y_v).item() * x_v.size(0)
        avg_val_loss = total_val_loss / len(val_loader.dataset) if val_loader.dataset else float('inf')
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Val Loss: {avg_val_loss:.4f}")
        if avg_val_loss < best_val_loss:
            best_val_loss, best_state, wait = avg_val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if wait >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    if best_state: model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for x_b, _ in test_loader:
            preds.extend(torch.argmax(model(x_b.to(device)), dim=1).cpu().numpy())
    report = classification_report(y_test.cpu().numpy(), preds,
                                   target_names=[str(c) for c in info.get('y_encoder').classes_],
                                   output_dict=True, zero_division=0)
    print("\n--- Classification Report: FT-Transformer on Test Set ---")
    print(pd.DataFrame(report).transpose().round(4))
    return model, report