# GATE: Gated Attention for Tabular Embedding

GATE (Gated Attention for Tabular Embedding) is a robust and efficient representation learning model designed specifically for tabular data. This repository provides a comprehensive pipeline to train and evaluate the GATE model alongside various state-of-the-art Supervised Learning and Semi-Supervised Learning (SSL) baselines.

## 🚀 Features

- **Proposed Model (GATE)**: An advanced attention-based architecture optimized for tabular features.
- **Comprehensive Baseline Suite**:
  - **Supervised Learning**: XGBoost, NODE, GANDALF, TabTransformer, FT-Transformer, ModernNCA
  - **Semi-Supervised Learning**: VIME, TabNet, SCARF, ReConTab, SwitchTab, SAINT, AGATa, PTaRL
- **Extensive Evaluation Metrics**: Accuracy, F1-Score, Parameter Count, FLOPs, Training Time, and Inference Time.
- **Flexible Training Regimes**: Supports fully-supervised learning as well as semi-supervised learning via DINO pre-training and pseudo-labeling across various label ratios (1%, 2%, 5%, 10%, 100%).

## 📁 Repository Structure

```text
GATE/
│
├── main.py                     # Main execution script for the training pipeline
├── requirements.txt            # Required dependencies
├── data/                       # Directory containing CSV datasets (e.g., churn.csv)
│
├── models/
│   ├── gate.py                 # Core implementation of the proposed GATE model
│   └── baselines/
│       ├── sl/                 # Source code for Supervised learning baseline models
│       └── ssl/                # Source code for Semi-supervised learning baseline models
│
└── utils/
    └── data_utils.py           # Utilities for data splitting, preprocessing, and tensor creation
```

## 🛠️ Environment Setup

Install the required dependencies using the provided `requirements.txt`:

```bash
pip install -r requirements.txt
```

**Key Dependencies:**
- Python 3.8+
- PyTorch >= 2.5.0
- scikit-learn
- pandas
- numpy
- xgboost
- thop *(Optional: Required for FLOPs calculation)*

## 📊 How to Run

You can configure datasets, models, and hyperparameters directly inside `main.py`.

1. **Configure Datasets**: Add or uncomment your datasets in the `DATASETS_CONFIG` list inside `main.py`.
2. **Select Models**: Set the `RUN_[MODEL_NAME]` boolean flags (e.g., `RUN_OURS`, `RUN_XGBOOST`) to `True` for the models you wish to evaluate.
3. **Execute**:

```bash
python main.py
```

The script will automatically process the data, train the selected models across defined label ratios, and save the evaluation metrics.

## 📈 Outputs

Upon completion, the pipeline automatically creates a `results/` folder and outputs the performance metrics in two formats:
- `baseline_raw_results(OURS).csv`: Detailed performance metrics for every single independent run.
- `baseline_all_summary_results(OURS).csv`: Aggregated summary table showcasing Mean ± Standard Deviation of the metrics across multiple runs.

## 📝 License
This project is released under the MIT License.
