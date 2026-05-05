import time
import os
import copy
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

# --- 모듈화된 파일들 임포트 ---
from utils.data_utils import split_data, preprocess_and_create_tensors, set_seed

# 제안 모델 (GATE/Ours)
from models.gate import gate_pipeline, OursConfig

# 베이스라인 모델들
from models.baselines.sl.xgboost import xgboost_pipeline
from models.baselines.sl.node import node_pipeline
from models.baselines.sl.gandalf import gandalf_pipeline
from models.baselines.sl.tabtransformer import tabtransformer_pipeline
from models.baselines.sl.ft_transformer import ft_transformer_pipeline
from models.baselines.sl.modernNCA import modern_nca_pipeline
from models.baselines.ssl.vime import vime_pipeline
from models.baselines.ssl.tabnet import tabnet_pipeline
from models.baselines.ssl.scarf import scarf_pipeline
from models.baselines.ssl.recontab import recontab_pipeline
from models.baselines.ssl.switchtab import switchtab_pipeline
from models.baselines.ssl.saint import saint_pipeline
from models.baselines.ssl.agata import agata_pipeline
from models.baselines.ssl.ptarl import ptarl_pipeline

# FLOPs 계산을 위한 외부 라이브러리 (사전 설치 필요: pip install thop)
try:
    from thop import profile
except ImportError:
    print("Warning: 'thop' library not found. FLOPs will not be calculated. (pip install thop)")
    profile = None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == '__main__':
    try:
        # =====================================================================
        # 실험 설정 (DATASETS_CONFIG)
        # =====================================================================
        DATASETS_CONFIG = [
            {"path": "data/churn.csv", "target": "target"}, 
            {"path": "data/phoneme.csv", "target": "target"},
            {"path": "data/gesture.csv", "target": "target"},
            {"path": "data/obesity.csv", "target": "target"},
            {"path": "data/letter.csv", "target": "target"},
            {"path": "data/gas_drift.csv", "target": "target"},
        ]
        
        LABEL_RATIOS = [0.01, 0.02, 0.05, 0.10, 1.0]  # 1%, 2%, 5%, 10%, 100%
        
        N_REPEATS = 5  # 실험 반복 횟수

        # --- 모델별 실행 여부 ---
        ## SUPERVISED
        RUN_XGBOOST = False
        RUN_NODE = False
        RUN_GANDALF = False
        RUN_TT = False
        RUN_FT = False
        RUN_NCA = False
        
        ### SEMI-SUPERVISED 
        RUN_VIME = False
        RUN_TABNET = False
        RUN_SCALF = False
        RUN_RECON = False
        RUN_SWITCH = False
        RUN_SAINT = False
        RUN_AGATA = False
        RUN_PTARL = False
        
        RUN_OURS = True

        # --- Epoch 설정 ---
        PRETRAIN_EPOCHS = 100 
        FINETUNE_EPOCHS = 100 
        TOTAL_EPOCHS = PRETRAIN_EPOCHS + FINETUNE_EPOCHS 
        PATIENCE = 30 
        
        # =====================================================================

        # 전체 데이터셋 결과를 저장할 리스트 초기화
        final_global_results = []
        final_raw_results = [] # 개별 Run 기록용

        # 데이터셋 반복 시작
        for ds_idx, ds_cfg in enumerate(DATASETS_CONFIG):
            FILE_PATH = ds_cfg['path']
            TARGET_COLUMN = ds_cfg['target']
            
            dataset_name = os.path.basename(FILE_PATH).split('.')[0] # 파일명에서 확장자 제거
            print("\n" + "="*80)
            print(f" [{ds_idx+1}/{len(DATASETS_CONFIG)}] STARTING EXPERIMENT FOR DATASET: {dataset_name}")
            print("="*80)

            # 데이터셋별 결과 저장용
            all_results_all_ratio = {}

            for LABEL_RATIO in LABEL_RATIOS:
                print("\n" + "#"*20 + f" LABEL RATIO: {LABEL_RATIO*100:.1f}% " + "#"*20)

                if LABEL_RATIO == 1.0:  
                    pre_epochs = 0
                    fine_epochs = TOTAL_EPOCHS
                    fine_epochs_ours = TOTAL_EPOCHS
                else:
                    pre_epochs = PRETRAIN_EPOCHS
                    fine_epochs = FINETUNE_EPOCHS
                    fine_epochs_ours = 50

                all_results = {}
                run_flags = {
                    "XGBoost" : RUN_XGBOOST, "NODE" : RUN_NODE, "VIME" : RUN_VIME,
                    "TabNet" : RUN_TABNET, "TabTransformer" : RUN_TT, "FT-Transformer" : RUN_FT,
                    "SCARF" : RUN_SCALF, "ReConTab" : RUN_RECON, "SwitchTab" : RUN_SWITCH,
                    "SAINT": RUN_SAINT, "AGATa": RUN_AGATA, "PTaRL": RUN_PTARL,
                    "GANDALF": RUN_GANDALF, "ModernNCA": RUN_NCA, "Ours": RUN_OURS
                }

                model_names_to_run = [name for name, flag in run_flags.items() if flag]
                for model_name in model_names_to_run:
                    all_results[model_name] = {
                        'accuracy': [], 'precision': [], 'recall': [], 'f1-score': [],
                        'train_time': [], 'infer_time': [], 'params': [], 'flops': [] 
                    }
                
                last_run_models = {}

                for i in range(N_REPEATS):
                    print(f"   Run {i+1}/{N_REPEATS} ... ", end="", flush=True)

                    try:
                        # --- 데이터 준비 ---
                        (X_train_raw, X_val_raw, X_test_raw,
                         y_train, y_val, y_test, y_encoder) = split_data(FILE_PATH, TARGET_COLUMN, random_state=42+i)

                        data_t, info_t = preprocess_and_create_tensors(
                            X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test, y_encoder,
                            model_type='transformer', label_ratio=LABEL_RATIO)
                        data_m, info_m = preprocess_and_create_tensors(
                            X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test, y_encoder,
                            model_type='mlp', label_ratio=LABEL_RATIO)

                        train_loader_t = DataLoader(TensorDataset(data_t['X_train']), batch_size=512, shuffle=True)
                        
                        labeled_dataset_t = TensorDataset(data_t['X_labeled'], data_t['y_labeled'])
                        labeled_loader_t = DataLoader(labeled_dataset_t, batch_size=256, shuffle=True)
                        
                        unlabeled_dataset_t = TensorDataset(data_t['X_unlabeled'], data_t['y_unlabeled'])
                        unlabeled_loader_t = DataLoader(unlabeled_dataset_t, batch_size=256, shuffle=True) if len(unlabeled_dataset_t) > 0 else []
                        
                        val_loader_t = DataLoader(TensorDataset(data_t['X_val'], data_t['y_val']), batch_size=512)
                        test_loader_t = DataLoader(TensorDataset(data_t['X_test'], data_t['y_test']), batch_size=512)

                        # --- 데이터 로더 (MLP 용) ---
                        train_loader_m = DataLoader(TensorDataset(data_m['X_train']), batch_size=512, shuffle=True)
                        
                        labeled_dataset_m = TensorDataset(data_m['X_labeled'], data_m['y_labeled'])
                        labeled_loader_m = DataLoader(labeled_dataset_m, batch_size=256, shuffle=True)
                        
                        unlabeled_dataset_m = TensorDataset(data_m['X_unlabeled'], data_m['y_unlabeled'])
                        unlabeled_loader_m = DataLoader(unlabeled_dataset_m, batch_size=256, shuffle=True) if len(unlabeled_dataset_m) > 0 else []
                        
                        val_loader_m = DataLoader(TensorDataset(data_m['X_val'], data_m['y_val']), batch_size=512)
                        test_loader_m = DataLoader(TensorDataset(data_m['X_test'], data_m['y_test']), batch_size=512)

                        # --- 파이프라인 매핑 ---
                        pipelines = {
                            "XGBoost": lambda: xgboost_pipeline(labeled_dataset=labeled_dataset_m, val_loader=val_loader_m, test_loader=test_loader_m, 
                                                                y_test=torch.tensor(y_test, dtype=torch.long), info=info_m, n_estimators=TOTAL_EPOCHS, patience=PATIENCE),                        
                            "NODE": lambda: node_pipeline(labeled_loader_m, val_loader_m, test_loader_m, info_m['input_dim'], info_m['num_classes'], data_m['y_test'], info_m, epochs=TOTAL_EPOCHS, patience=PATIENCE),                  
                            "GANDALF": lambda: gandalf_pipeline(labeled_dataset_t, labeled_loader_t, val_loader_t, test_loader_t, data_t['y_test'], info_t, epochs=TOTAL_EPOCHS, patience=PATIENCE),
                            "TabTransformer": lambda: tabtransformer_pipeline(labeled_loader_t, val_loader_t, test_loader_t, data_t['y_test'], info_t, epochs=TOTAL_EPOCHS, patience=PATIENCE),
                            "FT-Transformer": lambda: ft_transformer_pipeline(labeled_loader_t, val_loader_t, test_loader_t, data_t['y_test'], info_t, epochs=TOTAL_EPOCHS, patience=PATIENCE),
                            "ModernNCA": lambda: modern_nca_pipeline(labeled_dataset_m, labeled_loader_m, val_loader_m, test_loader_m, data_m['y_test'], info_m, total_epochs=TOTAL_EPOCHS, patience=PATIENCE),
                            
                            "VIME": lambda: vime_pipeline(train_loader_t, labeled_loader_t, val_loader_t, test_loader_t, info_t['input_dim'], info_t['num_classes'], data_t['y_test'], info_t, pretrain_epochs=pre_epochs, finetune_epochs=fine_epochs, patience=PATIENCE),
                            "TabNet": lambda: tabnet_pipeline(train_loader_t, labeled_loader_t, val_loader_t, test_loader_t, info_t['input_dim'], info_t['num_classes'], data_t['y_test'], info_t, pretrain_epochs=pre_epochs, finetune_epochs=fine_epochs, patience=PATIENCE),
                            "SCARF": lambda: scarf_pipeline(train_loader_t, labeled_loader_t, val_loader_t, test_loader_t, data_t['y_test'], info_t, pretrain_epochs=pre_epochs, finetune_epochs=fine_epochs, patience=PATIENCE),
                            "ReConTab": lambda: recontab_pipeline(train_loader_t, labeled_loader_t, val_loader_t, test_loader_t, info_t['input_dim'], info_t['num_classes'], data_t['y_test'], info_t, pretrain_epochs=pre_epochs, finetune_epochs=fine_epochs, patience=PATIENCE),
                            "SwitchTab": lambda: switchtab_pipeline(train_loader_t, labeled_loader_t, val_loader_t, test_loader_t, info_t['input_dim'], info_t['num_classes'], data_t['y_test'], info_t, pretrain_epochs=pre_epochs, finetune_epochs=fine_epochs, patience=PATIENCE),
                            "SAINT": lambda: saint_pipeline(train_loader_t, labeled_loader_t, val_loader_t, test_loader_t, data_t['y_test'], info_t, pretrain_epochs=pre_epochs, finetune_epochs=fine_epochs, patience=PATIENCE),
                            "AGATa": lambda: agata_pipeline(train_loader_t, labeled_loader_t, val_loader_t, test_loader_t, data_t['y_test'], info_t, pretrain_epochs=pre_epochs, finetune_epochs=fine_epochs, patience=PATIENCE),
                            "PTaRL": lambda: ptarl_pipeline(TensorDataset(data_t['X_train']), labeled_dataset_t, labeled_loader_t, val_loader_t, test_loader_t, data_t['y_test'], info_t, epochs=TOTAL_EPOCHS, patience=PATIENCE),
                            
                            "Ours": lambda: my_model_pipeline(train_loader_t, labeled_dataset_t, labeled_loader_t, unlabeled_dataset_t, unlabeled_loader_t, val_loader_t, test_loader_t, data_t['y_test'], info_t, pretrain_epochs=pre_epochs, finetune_epochs=fine_epochs_ours, patience=PATIENCE, label_ratio=LABEL_RATIO, config=OursConfig()),
                                               
                        }

                        # --- 파이프라인 실행 및 리소스 연산 ---
                        for name in model_names_to_run:
                            # 1. 학습 파이프라인 실행 시간 측정 시작
                            start_time = time.time()
                            
                            model, report = pipelines[name]()
                            
                            end_time = time.time()
                            total_pipeline_time = end_time - start_time

                            # 2. 파라미터 수 및 FLOPs 연산
                            num_params = 0
                            flops = 0
                            
                            if name == "XGBoost":
                                # xgboost_pipeline에서 계산하여 전달한 stats를 가져옴
                                if report and 'model_stats' in report:
                                    num_params = report['model_stats'].get('params', 0)
                                    flops = report['model_stats'].get('flops', 0)
                                else:
                                    num_params, flops = 0, 0

                            elif hasattr(model, 'parameters'):
                                num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                                
                                # FLOPs 측정을 위한 Dummy Input 생성 (Batch Size 1)
                                test_loader_target = test_loader_m if name in ["NODE", "ModernNCA"] else test_loader_t
                                dummy_x = next(iter(test_loader_target))[0][:1].to(device)
                                
                                if profile is not None:
                                    model.eval()
                                    try:
                                        with torch.no_grad():
                                            if name == "TabTransformer":
                                                num_num = info_t['num_numerical'] 
                                                dummy_cont = dummy_x[:, :num_num]
                                                dummy_cat = dummy_x[:, num_num:].long()
                                                flops, _ = profile(model, inputs=(dummy_cat, dummy_cont), verbose=False)
                                            elif name == "PTaRL":
                                                num_num = info_t['num_numerical'] 
                                                dummy_cont = dummy_x[:, :num_num]
                                                dummy_cat = dummy_x[:, num_num:].long()
                                                flops, _ = profile(model, inputs=(dummy_cont, dummy_cat), verbose=False)
                                            else:
                                                try:
                                                    flops, _ = profile(model, inputs=(dummy_x,), verbose=False)
                                                except:
                                                    flops, _ = profile(model, inputs=(dummy_x.float(),), verbose=False)
                                    except Exception as e:
                                        print(f"  [Warning] {name} FLOPs calculation failed: {e}")
                                        flops = 0
                            
                            # 3. 순차 추론 시간 (Inference Time) 연산
                            infer_start = time.time()
                            if name == "XGBoost":
                                if hasattr(model, 'model'): 
                                    _ = model.model.predict(test_loader_m.dataset.tensors[0].numpy())
                            else:
                                model.eval()
                                with torch.no_grad():
                                    test_loader_target = test_loader_m if name in ["NODE", "ModernNCA"] else test_loader_t
                                    for x_b, _ in test_loader_target:
                                        x_b = x_b.to(device)
                                        if name == "TabTransformer":
                                            num_num = info_t['num_numerical']
                                            x_cont = x_b[:, :num_num]
                                            x_categ = x_b[:, num_num:].long()
                                            _ = model(x_categ, x_cont)
                                        elif name == "PTaRL":
                                            num_num = info_t['num_numerical']
                                            x_cont = x_b[:, :num_num]
                                            x_categ = x_b[:, num_num:].long()
                                            _ = model(x_cont, x_categ)
                                        else:
                                            try:
                                                _ = model(x_b)
                                            except:
                                                try:
                                                    _ = model(x_b.float())
                                                except Exception:
                                                    pass 
                            infer_end = time.time()
                            infer_time = infer_end - infer_start

                            # 4. 학습 시간 도출 (전체 시간 - 추론 시간)
                            train_time = total_pipeline_time - infer_time

                            if i == N_REPEATS - 1:
                                last_run_models[name] = model 

                            if report:
                                macro_avg = report.get('macro avg', {})
                                acc = report.get('accuracy', 0.0)
                                f1 = macro_avg.get('f1-score', 0.0)
                                
                                # [통계 요약용 리스트 저장]
                                all_results[name]['accuracy'].append(acc)
                                all_results[name]['precision'].append(macro_avg.get('precision', 0.0))
                                all_results[name]['recall'].append(macro_avg.get('recall', 0.0))
                                all_results[name]['f1-score'].append(f1)
                                all_results[name]['train_time'].append(train_time)
                                all_results[name]['infer_time'].append(infer_time)
                                all_results[name]['params'].append(num_params)
                                all_results[name]['flops'].append(flops)

                                # [NEW] 원본(Raw) 데이터 개별 저장
                                final_raw_results.append({
                                    "Dataset": dataset_name,
                                    "Ratio": f"{int(LABEL_RATIO*100)}%",
                                    "Model": name,
                                    "Run": i + 1,
                                    "ACC": acc * 100,
                                    "F1": f1 * 100,
                                    "Params": num_params,
                                    "FLOPs": f"{flops / 1e6:.4f}M" if flops > 0 else "N/A",
                                    "Train_Time(s)": train_time,
                                    "Infer_Time(s)": infer_time
                                })

                        print("Done.")

                    except Exception as e:
                        print(f"Error in run {i+1}: {e}")
                        import traceback
                        traceback.print_exc()

                all_results_all_ratio[LABEL_RATIO] = all_results

            # --- 통계 요약 (글로벌 리스트 추가) ---
            for label_ratio, model_metrics in all_results_all_ratio.items():
                for model_name, metrics in model_metrics.items():
                    if metrics['accuracy']:
                        mean_flops = np.mean(metrics['flops'])
                        flops_str = f"{mean_flops / 1e6:.4f}M" if mean_flops > 0 else "N/A"
                        
                        final_global_results.append({
                            "Dataset": dataset_name,
                            "Ratio": f"{int(label_ratio*100)}%",
                            "Model": model_name,
                            "ACC": f"{np.mean(metrics['accuracy'])*100:.2f}±{np.std(metrics['accuracy'])*100:.2f}",
                            "F1": f"{np.mean(metrics['f1-score'])*100:.2f}±{np.std(metrics['f1-score'])*100:.2f}",
                            "Params": f"{metrics['params'][0]:,}" if metrics['params'][0] > 0 else "N/A",
                            "FLOPs": flops_str, 
                            "Train_Time(s)": f"{np.mean(metrics['train_time']):.4f}±{np.std(metrics['train_time']):.4f}",
                            "Infer_Time(s)": f"{np.mean(metrics['infer_time']):.4f}±{np.std(metrics['infer_time']):.4f}",
                        })

        # =========================================================
        # 최종 통합 테이블 출력 및 파일 저장 (Summary & Raw)
        # =========================================================
        print("\n" + "="*40 + " FINAL GLOBAL SUMMARY " + "="*40)
        
        # 디렉토리 자동 생성
        os.makedirs("results", exist_ok=True)
        
        if final_global_results:
            # 1. 요약본 (Summary) 저장
            global_df = pd.DataFrame(final_global_results)
            print(global_df)
            global_df.to_csv("results/baseline_all_summary_results.csv", index=False)
            print("\n>>> Saved summary results to 'results/baseline_all_summary_results.csv'")
            
        if final_raw_results:
            # 2. 원본(Raw) 개별 Run 데이터 저장
            raw_df = pd.DataFrame(final_raw_results)
            raw_df.to_csv("results/baseline_raw_results.csv", index=False)
            print(">>> Saved raw run data to 'results/baseline_raw_results.csv'")
            
        if not final_global_results and not final_raw_results:
            print("No results to display or save.")

    except Exception as e:
        import traceback
        print(f"\nAn error occurred during execution: {e}")
        print(traceback.format_exc())