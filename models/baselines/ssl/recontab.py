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

# --- 헬퍼(Helper) 모델 클래스 정의 ---

class Encoder(nn.Module):
    """인코더(f): 입력 데이터 x를 잠재 표현(latent representation) z로 변환"""
    def __init__(self, input_dim, hidden_dim=256, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
    def forward(self, x):
        return self.net(x)

class Decoder(nn.Module):
    """디코더(g): 잠재 표현 z로부터 원본 피처 x를 재구성"""
    def __init__(self, latent_dim, hidden_dim=256, output_dim=None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
    def forward(self, z):
        return self.net(z)

class Projector(nn.Module):
    """프로젝터(p): 잠재 표현 z를 대조 학습을 위한 공간으로 투영"""
    def __init__(self, latent_dim, projection_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, projection_dim),
        )
    def forward(self, z):
        return self.net(z)

class ReConTabModel(nn.Module):
    """인코더, 디코더, 프로젝터를 포함하는 ReConTab 전체 모델"""
    def __init__(self, input_dim, latent_dim=128, projection_dim=128):
        super().__init__()
        self.encoder = Encoder(input_dim=input_dim, latent_dim=latent_dim)
        self.decoder = Decoder(latent_dim=latent_dim, output_dim=input_dim)
        self.projector = Projector(latent_dim=latent_dim, projection_dim=projection_dim)

    def forward(self, x):
        z = self.encoder(x)
        h = self.projector(z)
        return z, h

class LinearClassifier(nn.Module):
    """사전학습된 인코더 위에 추가될 최종 분류기"""
    def __init__(self, latent_dim, num_classes):
        super().__init__()
        self.net = nn.Linear(latent_dim, num_classes)
    def forward(self, z):
        return self.net(z)

# --- ReConTab 커스텀 손실 함수 ---

class ReConTabLoss(nn.Module):
    """ReConTab Paper, Equation (4): Regularized Contrastive Loss (L_RegCon)"""
    def __init__(self, temperature_c=0.1, temperature_d=1.0):
        super().__init__()
        self.tau_c = temperature_c
        self.tau_d = temperature_d
        self.mse_loss = nn.MSELoss()

    def forward(self, h_i, h_j, z_i, z_j, x_orig, decoder):
        batch_size = h_i.size(0)
        
        # [2*B, H] 형태의 전체 표현 행렬 생성
        h_all = torch.cat([h_i, h_j], dim=0)
        # 코사인 유사도 계산
        sim_matrix = F.cosine_similarity(h_all.unsqueeze(1), h_all.unsqueeze(0), dim=2)
        
        # 대각선(자기 자신과의 유사도)은 제외
        mask = torch.eye(batch_size * 2, device=device).bool()
        sim_matrix = sim_matrix.masked_fill(mask, -np.inf)
        
        # --- ReConTab Paper, Equation (4)의 핵심: 재구성 기반 정규화 가중치 w_ik 계산 ---
        with torch.no_grad(): # 가중치 계산은 그래디언트에 영향을 주지 않음
            # 재구성 거리 행렬 d_ik 계산: d_ik = MSE(x_i, g(z_k))
            dist_matrix = torch.zeros(batch_size, batch_size * 2, device=device)
            z_all = torch.cat([z_i, z_j], dim=0)
            for k in range(batch_size * 2):
                x_recon_k = decoder(z_all[k].unsqueeze(0)) # z_k로 재구성
                # 모든 원본 x_i에 대한 재구성 오차 계산
                dist_matrix[:, k] = torch.mean((x_orig - x_recon_k)**2, dim=1)
            
            # 정규화 가중치 w_ik 계산
            w_matrix = torch.exp(-dist_matrix / self.tau_d)
            # h_i에 대한 가중치와 h_j에 대한 가중치를 합침
            w_matrix_full = torch.cat([w_matrix, w_matrix], dim=0)

        # 유사도 행렬에 정규화 가중치 w_ik 곱하기
        # 자기 자신과의 재구성(w_ii)은 분모에 포함되지 않아야 하므로 0으로 설정
        w_matrix_full.masked_fill_(mask, 0)
        
        # 분모 계산: 정규화된 음수 쌍(negative pairs)의 유사도 합
        # sim_matrix는 logit이므로 exp를 취한 후 가중치 곱함
        denominator = torch.exp(sim_matrix / self.tau_c) * w_matrix_full
        denominator = denominator.sum(dim=1)

        # 양수 쌍(positive pair) 유사도 추출
        sim_ij = torch.exp(F.cosine_similarity(h_i, h_j, dim=1) / self.tau_c)
        sim_ji = torch.exp(F.cosine_similarity(h_j, h_i, dim=1) / self.tau_c)

        # 최종 L_RegCon 손실 계산
        loss_i_j = -torch.log(sim_ij / denominator[:batch_size])
        loss_j_i = -torch.log(sim_ji / denominator[batch_size:])
        
        loss = (loss_i_j.mean() + loss_j_i.mean()) / 2
        return loss

# --- ReConTab 파이프라인 ---

def recontab_pipeline(
    unlabeled_loader, labeled_loader, val_loader, test_loader,
    input_dim, num_classes, y_test, info, # 데이터 및 정보
    lambda_rec=1.0, corruption_ratio=0.3, # ReConTab 하이퍼파라미터
    pretrain_epochs=100, finetune_epochs=50, patience=10 # 학습 설정
):
    """ReConTab의 전체 파이프라인: 사전학습과 미세조정을 모두 수행"""

    # --- 사전학습 ---
    print("\n" + "#"*20 + " STAGE 1: ReConTab Pre-training " + "#"*20)
    
    set_seed(42)
    
    # 1. 모델 및 손실 함수 초기화
    recontab_model = ReConTabModel(input_dim=input_dim).to(device)
    optimizer = optim.Adam(recontab_model.parameters(), lr=1e-3)
    reg_con_loss_fn = ReConTabLoss()
    rec_loss_fn = nn.MSELoss()

    # 2. 사전학습 시작
    for epoch in range(pretrain_epochs):
        recontab_model.train()
        total_loss = 0
        for (x_batch,) in unlabeled_loader:
            x_batch = x_batch.to(device)
            
            # --- 증강: 두 개의 다른 view 생성 ---
            def corrupt(x, ratio):
                mask = torch.from_numpy(np.random.binomial(1, ratio, x.shape)).float().to(device)
                x_bar = x[torch.randperm(x.size(0))] # 간단한 셔플링으로 노이즈 생성
                return x * (1 - mask) + x_bar * mask

            x_i = corrupt(x_batch, corruption_ratio)
            x_j = corrupt(x_batch, corruption_ratio)

            # --- 순전파: z와 h 계산 ---
            z_i, h_i = recontab_model(x_i)
            z_j, h_j = recontab_model(x_j)

            # --- 손실 계산 ---
            # ReConTab Paper, Equation (4): Regularized Contrastive Loss
            loss_reg_con = reg_con_loss_fn(h_i, h_j, z_i, z_j, x_batch, recontab_model.decoder)
            
            # ReConTab Paper, Equation (2): Reconstruction Loss
            x_recon_i = recontab_model.decoder(z_i)
            x_recon_j = recontab_model.decoder(z_j)
            loss_rec = (rec_loss_fn(x_recon_i, x_batch) + rec_loss_fn(x_recon_j, x_batch)) / 2
            
            # ReConTab Paper, Equation (5): Total Loss
            loss = loss_reg_con + lambda_rec * loss_rec

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            print(f"Pre-train Epoch {epoch+1}/{pretrain_epochs} | Avg Loss: {total_loss/len(unlabeled_loader):.4f}")

    print("--- Pre-training complete. ---")
    
    # --- 미세조정 (Linear Probing) ---
    print("\n" + "#"*20 + " STAGE 2: ReConTab Fine-tuning (Linear Probing) " + "#"*20)

    # 1. 인코더는 고정하고, 분류기만 훈련
    pretrained_encoder = recontab_model.encoder.eval()
    for param in pretrained_encoder.parameters():
        param.requires_grad = False
        
    classifier = LinearClassifier(latent_dim=128, num_classes=num_classes).to(device)
    optimizer_ft = optim.Adam(classifier.parameters(), lr=1e-3)
    loss_fn_ft = nn.CrossEntropyLoss()
    
    # 2. 미세조정 시작
    for epoch in range(finetune_epochs):
        classifier.train()
        for x_l, y_l in labeled_loader:
            x_l, y_l = x_l.to(device), y_l.to(device)
            with torch.no_grad():
                z_l = pretrained_encoder(x_l)
            y_pred = classifier(z_l)
            loss = loss_fn_ft(y_pred, y_l)
            optimizer_ft.zero_grad()
            loss.backward()
            optimizer_ft.step()
            
    print("--- Fine-tuning complete. ---")
    
    # --- 최종 평가 ---
    print("\n" + "="*20 + " FINAL EVALUATION ON TEST SET " + "="*20)
    classifier.eval()
    all_preds = []
    with torch.no_grad():
        for x_b, _ in test_loader:
            x_b = x_b.to(device)
            z_b = pretrained_encoder(x_b)
            preds = torch.argmax(classifier(z_b), dim=1)
            all_preds.extend(preds.cpu().numpy())
            
    report = classification_report(y_test.cpu().numpy(), all_preds, target_names=[str(c) for c in info.get('y_encoder',{}).classes_], output_dict=True, zero_division=0)
    print(pd.DataFrame(report).transpose().round(4))
    
    final_model = nn.Sequential(pretrained_encoder, classifier)
    return final_model, report