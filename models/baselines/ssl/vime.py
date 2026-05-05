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

# ==================================================================================
# VIME 모델 및 파이프라인 (최종 수정 버전)
# ==================================================================================

class VimeEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, latent_dim))
    def forward(self, x): return self.net(x)

class VimeMaskEstimator(nn.Module):
    def __init__(self, latent_dim, hidden_dim=256, output_dim=None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, output_dim), nn.Sigmoid())
    def forward(self, z): return self.net(z)

class VimeFeatureEstimator(nn.Module):
    def __init__(self, latent_dim, hidden_dim=256, output_dim=None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, output_dim))
    def forward(self, z): return self.net(z)

class VimePredictor(nn.Module):
    def __init__(self, latent_dim, hidden_dim=256, output_dim=None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, output_dim))
    def forward(self, z): return self.net(z)

def vime_pipeline(unlabeled_loader, labeled_loader, val_loader, test_loader, input_dim, num_classes, y_test, info, p_m=0.3, alpha=2.0, K=3, beta=1.0, pretrain_epochs=100, finetune_epochs=50, patience=10):
    def vime_self_supervised_pretraining(unlabeled_loader, input_dim, p_m, alpha, epochs):
        print("\n" + "#"*20 + " STAGE 1: VIME Self-Supervised Pre-training " + "#"*20)

        set_seed(42)
        
        encoder = VimeEncoder(input_dim).to(device)
        mask_estimator = VimeMaskEstimator(latent_dim=128, output_dim=input_dim).to(device)
        feature_estimator = VimeFeatureEstimator(latent_dim=128, output_dim=input_dim).to(device)
        optimizer = optim.Adam(list(encoder.parameters()) + list(mask_estimator.parameters()) + list(feature_estimator.parameters()), lr=1e-3)
        mask_loss_fn, feature_loss_fn = nn.BCELoss(), nn.MSELoss()
        for epoch in range(epochs):
            total_loss = 0
            for (x_batch,) in unlabeled_loader:
                x_batch = x_batch.to(device)
                mask = torch.from_numpy(np.random.binomial(1, p_m, x_batch.shape)).float().to(device)
                x_bar = x_batch[torch.randperm(x_batch.size(0))]
                x_tilde = x_batch * (1 - mask) + x_bar * mask
                z = encoder(x_tilde)
                loss = mask_loss_fn(mask_estimator(z), mask) + alpha * feature_loss_fn(feature_estimator(z), x_batch)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 10 == 0: print(f"Pre-train Epoch {epoch+1}/{epochs} | Avg Loss: {total_loss/len(unlabeled_loader):.4f}")
        print("--- Pre-training complete. ---")
        return encoder.eval()

    def vime_semi_supervised_finetuning(pretrained_encoder, labeled_loader, unlabeled_loader, num_classes, K, beta, epochs, patience):
        print("\n" + "#"*20 + " STAGE 2: VIME Semi-Supervised Fine-tuning " + "#"*20)
        predictor = VimePredictor(latent_dim=128, output_dim=num_classes).to(device)
        vime_model = nn.Sequential(pretrained_encoder, predictor).to(device)
        optimizer = optim.Adam(vime_model.parameters(), lr=1e-3)
        sup_loss_fn, unsup_loss_fn = nn.CrossEntropyLoss(), nn.MSELoss()
        best_val_loss, wait = float('inf'), 0; best_model_state = copy.deepcopy(vime_model.state_dict())
        for epoch in range(epochs):
            vime_model.train()
            unlabeled_iter = iter(unlabeled_loader)
            if len(labeled_loader) == 0: break
            for (x_l, y_l) in labeled_loader:
                try: (x_u,) = next(unlabeled_iter)
                except StopIteration: unlabeled_iter = iter(unlabeled_loader); (x_u,) = next(unlabeled_iter)
                x_l, y_l, x_u = x_l.to(device), y_l.to(device), x_u.to(device)
                loss_s = sup_loss_fn(vime_model(x_l), y_l)
                y_pred_u = vime_model(x_u)
                loss_u_sum = 0
                for _ in range(K):
                    mask_u = torch.from_numpy(np.random.binomial(1, p_m, x_u.shape)).float().to(device)
                    x_bar_u = x_u[torch.randperm(x_u.size(0))]
                    x_tilde_u = x_u * (1 - mask_u) + x_bar_u * mask_u
                    loss_u_sum += unsup_loss_fn(vime_model(x_tilde_u), y_pred_u)
                loss = loss_s + beta * (loss_u_sum / K)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            vime_model.eval()
            total_val_loss = 0
            if len(val_loader) == 0: continue
            with torch.no_grad():
                for x_v, y_v in val_loader:
                    y_pred_v = vime_model(x_v.to(device))
                    total_val_loss += sup_loss_fn(y_pred_v, y_v.to(device)).item()
            avg_val_loss = total_val_loss / len(val_loader)
            if (epoch + 1) % 10 == 0: print(f"Fine-tune Epoch {epoch+1}/{epochs} | Val Loss: {avg_val_loss:.4f}")
            if avg_val_loss < best_val_loss: best_val_loss, best_model_state, wait = avg_val_loss, copy.deepcopy(vime_model.state_dict()), 0
            else:
                wait += 1
                if wait >= patience: print(f"Early stopping at epoch {epoch+1}"); break
        print("--- Fine-tuning complete. ---")
        vime_model.load_state_dict(best_model_state)
        return vime_model.eval()

    pretrained_encoder = vime_self_supervised_pretraining(unlabeled_loader, input_dim, p_m, alpha, pretrain_epochs)
    final_vime_model = vime_semi_supervised_finetuning(pretrained_encoder, labeled_loader, unlabeled_loader, num_classes, K, beta, finetune_epochs, patience)
    print("\n" + "="*20 + " FINAL EVALUATION ON TEST SET " + "="*20)
    final_vime_model.eval(); all_preds = []
    with torch.no_grad():
        for x_b, _ in test_loader:
            preds = torch.argmax(final_vime_model(x_b.to(device)), dim=1)
            all_preds.extend(preds.cpu().numpy())
    report = classification_report(y_test.cpu().numpy(), all_preds, output_dict=True, zero_division=0)
    print(pd.DataFrame(report).transpose().round(4))
    return final_vime_model, report
