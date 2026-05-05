import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
import copy
from utils.data_utils import set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- TabTransformer 모델 클래스 정의 ---

class TabTransformer(nn.Module):
    """ TabTransformer: Tabular Data Modeling Using Contextual Embeddings (수정된 버전) """
    def __init__(
        self,
        *,
        categories,
        num_continuous,
        dim,
        depth,
        heads,
        dim_out=1,
        mlp_hidden_mults=(4, 2),
        attn_dropout=0.1,
        ff_dropout=0.1
    ):
        super().__init__()
        self.num_categorical = len(categories)
        self.num_continuous = num_continuous

        # 1. Categorical Feature Processing
        if self.num_categorical > 0:
            self.embeds = nn.ModuleList([nn.Embedding(card, dim) for card in categories])
            transformer_layer = nn.TransformerEncoderLayer(
                d_model=dim, nhead=heads, dim_feedforward=dim * 2,
                dropout=ff_dropout, activation='gelu', batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer=transformer_layer, num_layers=depth)
        
        # 2. Numerical Feature Processing
        self.continuous_norm = nn.LayerNorm(num_continuous) if num_continuous > 0 else None

        # 3. Final MLP Head
        mlp_input_dim = (dim * self.num_categorical) + num_continuous
        hidden_dims = [mlp_input_dim * m for m in mlp_hidden_mults]
        all_dims = [mlp_input_dim, *hidden_dims, dim_out]
        
        mlp_layers = []
        for i in range(len(all_dims) - 1):
            mlp_layers.append(nn.LayerNorm(all_dims[i]))
            mlp_layers.append(nn.GELU())
            mlp_layers.append(nn.Dropout(ff_dropout))
            mlp_layers.append(nn.Linear(all_dims[i], all_dims[i+1]))
        
        self.mlp_head = nn.Sequential(*mlp_layers)

    def forward(self, x_categ, x_cont):
        # <<<---!!! 중요 수정 사항 !!!--->>>
        # 범주형 피처가 있는지 확인하고, 있을 때만 트랜스포머 로직을 수행합니다.
        if self.num_categorical > 0:
            categ_embeddings = []
            for i, emb_layer in enumerate(self.embeds):
                categ_embeddings.append(emb_layer(x_categ[:, i]))
            
            x_categ_processed = torch.stack(categ_embeddings, dim=1)
            x_categ_processed = self.transformer(x_categ_processed)
            x_categ_processed = x_categ_processed.flatten(1)
        else:
            # 범주형 피처가 없으면, 빈 텐서를 만들어줍니다.
            x_categ_processed = torch.zeros(x_cont.size(0), 0).to(device)
        # <<<---------------------------->>>

        if self.continuous_norm is not None:
            x_cont_processed = self.continuous_norm(x_cont)
        else:
            x_cont_processed = x_cont

        x_combined = torch.cat((x_categ_processed, x_cont_processed), dim=1)
        
        return self.mlp_head(x_combined)

# --- TabTransformer 파이프라인 ---

def tabtransformer_pipeline(
    labeled_loader, val_loader, test_loader,
    y_test, info,
    dim=32, depth=6, heads=8,
    epochs=150, patience=10
):
    print("\n" + "#"*25 + " TabTransformer PIPELINE " + "#"*25)

    set_seed(42)
    
    model = TabTransformer(
        categories=info['categorical_cardinalities'],
        num_continuous=info['num_numerical'],
        dim=dim, depth=depth, heads=heads,
        dim_out=info['num_classes']
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.CrossEntropyLoss()

    best_val_loss = float('inf'); wait = 0
    best_model_state = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        if len(labeled_loader) == 0: break
        for x_l, y_l in labeled_loader:
            x_l, y_l = x_l.to(device), y_l.to(device)
            
            # 데이터를 범주형과 수치형으로 분리
            num_numerical = info['num_numerical']
            x_cont = x_l[:, :num_numerical]
            x_categ = x_l[:, num_numerical:].long()
            
            y_pred = model(x_categ, x_cont)
            loss = loss_fn(y_pred, y_l)
            
            optimizer.zero_grad(); loss.backward(); optimizer.step()

        model.eval()
        total_val_loss = 0
        if len(val_loader) == 0: continue
        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v, y_v = x_v.to(device), y_v.to(device)
                num_numerical = info['num_numerical']
                x_cont_v = x_v[:, :num_numerical]
                x_categ_v = x_v[:, num_numerical:].long()

                y_pred_v = model(x_categ_v, x_cont_v)
                total_val_loss += loss_fn(y_pred_v, y_v).item()
        
        avg_val_loss = total_val_loss / len(val_loader)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss, best_model_state, wait = avg_val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch+1}"); break
    
    print("--- Training complete. ---")
    model.load_state_dict(best_model_state)

    print("\n" + "="*20 + " FINAL EVALUATION ON TEST SET " + "="*20)
    model.eval()
    all_preds = []
    with torch.no_grad():
        for x_b, _ in test_loader:
            x_b = x_b.to(device)
            num_numerical = info['num_numerical']
            x_cont_b = x_b[:, :num_numerical]
            x_categ_b = x_b[:, num_numerical:].long()

            preds = model(x_categ_b, x_cont_b)
            all_preds.extend(torch.argmax(preds, dim=1).cpu().numpy())
            
    report = classification_report(y_test.cpu().numpy(), all_preds, target_names=[str(c) for c in info.get('y_encoder',{}).classes_], output_dict=True, zero_division=0)
    print(pd.DataFrame(report).transpose().round(4))
    
    return model, report