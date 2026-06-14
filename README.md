# Network Intrusion Detection System (NIDS) using LightGBM

An AI-powered Network Intrusion Detection System (NIDS) trained on the **CIC-IDS2018** dataset. The system utilizes **LightGBM** (Light Gradient Boosting Machine) for high-performance multiclass classification of network traffic anomalies and cyber threats, combined with **SHAP** (SHapley Additive exPlanations) for explainable AI (XAI) insights.

---

## Features

1. **High-Performance Data Ingestion**: Uses chunked streaming and sampling (5% of 100k rows) to efficiently load and process large-scale network capture logs (CIC-IDS2018) without running out of RAM.
2. **Data Sanitization & Cleaning**: Strips column whitespaces, removes duplicate headers, drops identity/port columns (IP, ports, timestamps) to prevent overfitting, and handles infinite/NaN values.
3. **Feature Scaling**: Uses standard scaler normalization to standardize inputs for the model.
4. **Optimized Multi-class Classifier**: Trains a multiclass LightGBM classifier supporting 15 distinct network traffic labels (Benign + 14 attack types).
5. **Robustness & Drift Testing**: Simulates real-world network noise (5% Gaussian jitter) to measure accuracy degradation and drift.
6. **Real-time Firewall Simulation**: Integrates a mock firewall interface that classifies incoming packets on the fly.
7. **Explainable AI (SHAP)**: Uses SHAP TreeExplainer to determine which network packet properties (like protocol, packet length, etc.) most influenced the model's threat flags.

---

## Model Performance

The model achieves **86.82% overall accuracy** on the test set.

### Classification Report

```text
                          precision    recall  f1-score   support

                  Benign       0.95      0.94      0.95    133874
                     Bot       0.63      0.45      0.52      2857
        Brute Force -Web       0.00      0.00      0.00         6
        Brute Force -XSS       0.00      0.00      0.00         3
        DDOS attack-HOIC       0.54      0.31      0.39      6870
    DDOS attack-LOIC-UDP       0.00      0.00      0.00        18
  DDoS attacks-LOIC-HTTP       0.40      0.93      0.56      5766
   DoS attacks-GoldenEye       0.00      0.00      0.00       421
        DoS attacks-Hulk       0.73      0.77      0.75      4612
DoS attacks-SlowHTTPTest       0.00      0.00      0.00      1406
   DoS attacks-Slowloris       0.00      0.00      0.00       113
          FTP-BruteForce       0.63      0.83      0.72      1939
           Infilteration       0.00      0.00      0.00      1592
           SQL Injection       0.00      0.00      0.00         1
          SSH-Bruteforce       0.00      0.00      0.00      1874

                accuracy                           0.87    161352
               macro avg       0.26      0.28      0.26    161352
            weighted avg       0.87      0.87      0.86    161352
```

### Top 5 Network Features Contributing to Detections
1. **Protocol**
2. **Fwd Pkt Len Mean**
3. **Bwd Pkt Len Std**
4. **TotLen Bwd Pkts**
5. **Fwd Pkt Len Max**

---

## Visualizations

### Confusion Matrix
Located in `model_output/confusion_matrix.png`:
![Confusion Matrix](model_output/confusion_matrix.png)

### SHAP Feature Importance
Located in `model_output/shap_summary.png`:
![SHAP Feature Importance](model_output/shap_summary.png)

---

## Installation & Usage

### 1. Prerequisites
- Python 3.10+
- Git

### 2. Setup Environment & Install Libraries
Clone this repository, then create a virtual environment and install the dependencies:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\activate
pip install pandas numpy scikit-learn lightgbm shap matplotlib seaborn ipykernel
```

### 3. Running the Project
- Run the python script:
  ```bash
  python main_script.py
  ```
- Or open [main.ipynb](main.ipynb) in Jupyter Notebook or Google Colab and execute the cells.

---

## Repository Structure
- `main_script.py` - Standard python implementation of the pipeline.
- `main.ipynb` - Jupyter Notebook structured version (compatible with Google Colab).
- `NIDS_Final_Report.txt` - Output summary performance report.
- `model_output/` - Contains saved models (`final_nids_model.pkl`, `scaler.pkl`, `label_encoder.pkl`) and plots.
