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

# =====================================================================================
# SwitchTab 모델 및 파이프라인 (최종 수정 버전)
# =====================================================================================

class SwitchTabEncoder(nn.Module):
    def __init__(self, input_dim, num_heads=2, num_layers=3, embed_dim=128):
        super().__init__()
        self.feature_embedder = nn.Linear(1, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True, dropout=0.1)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pooler = nn.AdaptiveAvgPool1d(1)
        self.output_layer = nn.Linear(embed_dim, embed_dim)
    def forward(self, x):
        x = x.unsqueeze(-1)
        embedded_x = self.feature_embedder(x)
        transformer_out = self.transformer_encoder(embedded_x)
        pooled = self.pooler(transformer_out.transpose(1, 2)).squeeze(-1)
        return self.output_layer(pooled)

class SwitchTabProjector(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, output_dim), nn.Sigmoid())
    def forward(self, z): return self.net(z)

class SwitchTabDecoder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, output_dim), nn.Sigmoid())
    def forward(self, combined_embedding): return self.net(combined_embedding)

class SwitchTabPredictor(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Linear(input_dim, output_dim)
    def forward(self, z): return self.net(z)

def switchtab_pipeline(unlabeled_loader, labeled_loader, val_loader, test_loader, input_dim, num_classes, y_test, info, corruption_ratio=0.3, pretrain_epochs=100, finetune_epochs=50, patience=10):
    def switchtab_pretraining(unlabeled_loader, input_dim, corruption_ratio, epochs):
        print("\n" + "#"*20 + " STAGE 1: SwitchTab Self-Supervised Pre-training " + "#"*20)

        embed_dim, salient_dim, mutual_dim = 128, 64, 64

        set_seed(42)
        
        encoder_f = SwitchTabEncoder(input_dim=input_dim, embed_dim=embed_dim).to(device)
        projector_pm = SwitchTabProjector(input_dim=embed_dim, output_dim=mutual_dim).to(device)
        projector_ps = SwitchTabProjector(input_dim=embed_dim, output_dim=salient_dim).to(device)
        decoder_d = SwitchTabDecoder(input_dim=mutual_dim + salient_dim, output_dim=input_dim).to(device)
        optimizer = optim.RMSprop(list(encoder_f.parameters()) + list(projector_pm.parameters()) + list(projector_ps.parameters()) + list(decoder_d.parameters()), lr=3e-4)
        loss_fn = nn.MSELoss()
        for epoch in range(epochs):
            total_loss_epoch = 0; batch_count = 0
            for (x_batch,) in unlabeled_loader:
                x_batch = x_batch.to(device)
                if x_batch.size(0) < 2 or x_batch.size(0) % 2 != 0: continue
                x1, x2 = torch.chunk(x_batch, 2, dim=0)
                def corrupt(x, ratio):
                    x_bar = x[torch.randperm(x.size(0))]
                    mask = torch.from_numpy(np.random.binomial(1, ratio, x.shape)).float().to(device)
                    return x * (1 - mask) + x_bar * mask
                x1_tilde, x2_tilde = corrupt(x1, corruption_ratio), corrupt(x2, corruption_ratio)
                z1, z2 = encoder_f(x1_tilde), encoder_f(x2_tilde)
                s1, m1 = projector_ps(z1), projector_pm(z1)
                s2, m2 = projector_ps(z2), projector_pm(z2)
                x1_rec = decoder_d(torch.cat([m1, s1], dim=1)); x2_rec = decoder_d(torch.cat([m2, s2], dim=1))
                x1_sw = decoder_d(torch.cat([m2, s1], dim=1)); x2_sw = decoder_d(torch.cat([m1, s2], dim=1))
                loss = loss_fn(x1_rec, x1) + loss_fn(x2_rec, x2) + loss_fn(x1_sw, x1) + loss_fn(x2_sw, x2)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                total_loss_epoch += loss.item(); batch_count += 1
            if (epoch + 1) % 10 == 0 and batch_count > 0: print(f"Pre-train Epoch {epoch+1}/{epochs} | Reconstruction Loss: {total_loss_epoch/batch_count:.4f}")
        print("--- Pre-training complete. ---")
        return encoder_f.eval()

    def switchtab_finetuning(pretrained_encoder, labeled_loader, val_loader, num_classes, epochs, patience):
        print("\n" + "#"*20 + " STAGE 2: SwitchTab Downstream Fine-tuning " + "#"*20)
        predictor = SwitchTabPredictor(input_dim=128, output_dim=num_classes).to(device)
        switchtab_model = nn.Sequential(pretrained_encoder, predictor).to(device)
        optimizer = optim.Adam(switchtab_model.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()
        best_val_loss, wait = float('inf'), 0; best_model_state = copy.deepcopy(switchtab_model.state_dict())
        for epoch in range(epochs):
            switchtab_model.train()
            if len(labeled_loader) == 0: break
            for x_l, y_l in labeled_loader:
                y_pred = switchtab_model(x_l.to(device)); loss = loss_fn(y_pred, y_l.to(device))
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            switchtab_model.eval()
            total_val_loss = 0
            if len(val_loader) == 0: continue
            with torch.no_grad():
                for x_v, y_v in val_loader:
                    y_pred_v = switchtab_model(x_v.to(device))
                    total_val_loss += loss_fn(y_pred_v, y_v.to(device)).item()
            avg_val_loss = total_val_loss / len(val_loader)
            if (epoch + 1) % 10 == 0: print(f"Fine-tune Epoch {epoch+1}/{epochs} | Val Loss: {avg_val_loss:.4f}")
            if avg_val_loss < best_val_loss: best_val_loss, best_model_state, wait = avg_val_loss, copy.deepcopy(switchtab_model.state_dict()), 0
            else:
                wait += 1
                if wait >= patience: print(f"Early stopping at epoch {epoch+1}"); break
        print("--- Fine-tuning complete. ---")
        switchtab_model.load_state_dict(best_model_state)
        return switchtab_model.eval()

    pretrained_encoder = switchtab_pretraining(unlabeled_loader, input_dim, corruption_ratio, pretrain_epochs)
    final_switchtab_model = switchtab_finetuning(pretrained_encoder, labeled_loader, val_loader, num_classes, finetune_epochs, patience)
    print("\n" + "="*20 + " FINAL EVALUATION ON TEST SET " + "="*20)
    final_switchtab_model.eval(); all_preds = []
    with torch.no_grad():
        for x_b, _ in test_loader:
            preds = torch.argmax(final_switchtab_model(x_b.to(device)), dim=1)
            all_preds.extend(preds.cpu().numpy())
    report = classification_report(y_test.cpu().numpy(), all_preds, output_dict=True, zero_division=0)
    print(pd.DataFrame(report).transpose().round(4))
    return final_switchtab_model, report