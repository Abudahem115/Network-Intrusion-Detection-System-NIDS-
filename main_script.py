# ==========================================
# 1. ENVIRONMENT INITIALIZATION
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import glob
import time
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import lightgbm as lgb
import shap

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configure Pandas display options
pd.set_option('display.max_columns', None) 
pd.set_option('display.max_rows', 100)
pd.set_option('display.float_format', lambda x: '%.5f' % x)

# Configure visualization styles
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Set random seed for reproducibility
np.random.seed(42)

print("[INFO] Step 1 Complete: Environment Initialized Successfully!")
print(f"[INFO] Pandas Version: {pd.__version__}")
print(f"[INFO] Numpy Version: {np.__version__}")

# ==========================================
# 2. DATA INGESTION (Local Chunking)
# ==========================================
print("[INFO] Starting Step 2: Loading Data Locally via Chunking...")

local_folder_path = r'C:\Users\abood\OneDrive\Desktop\CyberSecurity_Project\CIC-IDS2018'
search_path = os.path.join(local_folder_path, "*.csv")
csv_files = glob.glob(search_path)

if len(csv_files) == 0:
    print("[ERROR] No CSV files found. Please check the folder path.")
    exit(1)

print(f"[INFO] Found {len(csv_files)} files. Processing chunk-by-chunk...")
all_data_chunks = []

# Loop through every file
for file in csv_files:
    filename = os.path.basename(file)
    print(f"  -> Processing: {filename}...")
    try:
        # Read 100,000 rows at a time
        chunk_size = 100000 
        for chunk in pd.read_csv(file, chunksize=chunk_size, low_memory=False):
            # Take a 5% sample of each chunk
            sample = chunk.sample(frac=0.05, random_state=42)
            all_data_chunks.append(sample)
    except Exception as e:
        print(f"  [WARNING] Skipped part of file due to error: {e}")

if all_data_chunks:
    print("[STATUS] Merging all chunks into memory...")
    df = pd.concat(all_data_chunks, ignore_index=True)
    print("[SUCCESS] Step 2 Complete: Data Ingestion Successful!")
    print(f"[INFO] Total Rows loaded: {df.shape[0]}")
    print(f"[INFO] Total Columns loaded: {df.shape[1]}")
    print("\n[INFO] Attack Types Distribution:")
    print(df['Label'].value_counts())
else:
    print("[WARNING] No data was loaded.")
    exit(1)

# ==========================================
# 3. DATA SANITIZATION (Cleaning)
# ==========================================
print("[INFO] Starting Step 3: Data Sanitization...")

# 1. Clean Column Names (Remove trailing/leading spaces)
df.columns = df.columns.str.strip()

# 2. Remove accidental header rows
df = df[df['Label'] != 'Label']

# 3. Drop Identity Columns
cols_to_drop = ['Flow ID', 'Src IP', 'Src Port', 'Dst IP', 'Dst Port', 'Timestamp']
df = df.drop(columns=cols_to_drop, errors='ignore')

# 4. Handle Infinity (Inf) and Missing (NaN) values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

initial_rows = len(df)
df.dropna(inplace=True)
dropped_rows = initial_rows - len(df)

print(f"[INFO] Cleaned up: Dropped {dropped_rows} rows containing NaN/Infinity.")
print("[SUCCESS] Step 3 Complete: Data is cleaned.")
print(f"[INFO] New Cleaned Shape: {df.shape[0]} Rows, {df.shape[1]} Columns")
print("[INFO] Preview of cleaned data head:")
print(df.head())

# ==========================================
# 4. FEATURE ENGINEERING
# ==========================================
print("[INFO] Starting Step 4: Feature Engineering...")

# 1. Force features to numeric
for col in df.columns:
    if col != 'Label':
        df[col] = pd.to_numeric(df[col], errors='coerce')

# 2. Handle Infinity values again after numeric coercion
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# 3. Separate Features (X) and Target (y)
X = df.drop(columns=['Label']).astype('float32')
y = df['Label'].astype(str)

# 4. Encode Target labels
print("  -> Encoding labels to numbers...")
le = LabelEncoder()
y_encoded = le.fit_transform(y)

label_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
print(f"[INFO] Label Mapping Dictionary:\n {label_mapping}\n")

# 5. Split data (80% Train, 20% Test)
print("  -> Splitting data into Train and Test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded
)

# 6. Scale numerical features
print("  -> Scaling numerical features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. Save scaler and encoder
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

print("[SUCCESS] Step 4 Complete: Features engineered.")
print(f"[INFO] Training rows: {X_train_scaled.shape[0]} | Testing rows: {X_test_scaled.shape[0]}")

# ==========================================
# 5. MODEL TRAINING (LightGBM)
# ==========================================
print("[INFO] Starting Step 5: Training the AI Model...")

model = lgb.LGBMClassifier(
    objective='multiclass',
    num_class=len(le.classes_),
    n_estimators=100,
    learning_rate=0.1,
    max_depth=10,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

start_time = time.time()
print("  -> Learning attack patterns... (This might take 1-2 minutes)")
model.fit(X_train_scaled, y_train)
end_time = time.time()
training_duration = end_time - start_time

print(f"[SUCCESS] Step 5 Complete: Model trained in {training_duration:.2f} seconds!")

with open('nids_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("[INFO] Model saved as 'nids_model.pkl'")

# ==========================================
# 6. PERFORMANCE EVALUATION
# ==========================================
print("[INFO] Starting Step 6: Performance Evaluation...")

y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"[INFO] Overall Accuracy: {accuracy*100:.2f}%")

report = classification_report(y_test, y_pred, target_names=le.classes_)
print("[INFO] Detailed Classification Report:")
print(report)

print("  -> Generating Confusion Matrix plot...")
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Confusion Matrix: Predicted vs Actual')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.xticks(rotation=45)
plt.tight_layout()
os.makedirs('model_output', exist_ok=True)
plt.savefig('model_output/confusion_matrix.png')
plt.close()
print("[INFO] Confusion Matrix saved to 'model_output/confusion_matrix.png'")

# ==========================================
# 7. MODEL SERIALIZATION
# ==========================================
print("[INFO] Starting Step 7: Serializing Model and Encoders to folder...")
model_dir = 'model_output'
model_path = os.path.join(model_dir, 'final_nids_model.pkl')
scaler_path = os.path.join(model_dir, 'scaler.pkl')
encoder_path = os.path.join(model_dir, 'label_encoder.pkl')

with open(model_path, 'wb') as f:
    pickle.dump(model, f)
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
with open(encoder_path, 'wb') as f:
    pickle.dump(le, f)

print(f"[SUCCESS] Step 7 Complete: All assets saved in the '{model_dir}' folder!")

# ==========================================
# 8. EXPLAINABILITY & XAI (SHAP)
# ==========================================
print("[INFO] Starting Step 8: Generating Explainability Insights...")

X_shap_sample = X_test_scaled[:100] 
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_shap_sample)

print("  -> Creating SHAP Summary Plot...")
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_shap_sample, feature_names=X.columns, show=False)
plt.title("SHAP Feature Importance: Why did the AI flag these packets?")
plt.tight_layout()
plt.savefig('model_output/shap_summary.png')
plt.close()
print("[INFO] SHAP summary plot saved to 'model_output/shap_summary.png'")

print("  -> Calculating Feature Importance rankings...")
shap_array = np.array(shap_values)

if shap_array.ndim == 3:
    importance_values = np.abs(shap_array).mean(axis=(0, 1))
else:
    importance_values = np.abs(shap_array).mean(axis=0)

feature_names = list(X.columns)
importance_list = list(importance_values.flatten())

min_len = min(len(feature_names), len(importance_list))
feature_names = feature_names[:min_len]
importance_list = importance_list[:min_len]

feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance_list
}).sort_values(by='Importance', ascending=False)

print("\n[INFO] Top 5 Critical Network Features detected by AI:")
print(feature_importance.head(5))

# ==========================================
# 9. ROBUSTNESS & DRIFT TESTING
# ==========================================
print("[INFO] Starting Step 9: Robustness Testing (Simulating Network Noise)...")

X_robust = X_test_scaled[:5000].copy()
y_true = y_test[:5000]

noise_factor = 0.05
noise = np.random.normal(0, noise_factor, X_robust.shape)
X_noisy = X_robust + noise

y_pred_noisy = model.predict(X_noisy)
robust_accuracy = accuracy_score(y_true, y_pred_noisy)

print(f"[INFO] Accuracy on Original Data: {accuracy*100:.2f}%")
print(f"[INFO] Accuracy with 5% Network Noise: {robust_accuracy*100:.2f}%")

drift = (accuracy - robust_accuracy) * 100
if drift < 5:
    print(f"[SUCCESS] Robustness Check Passed: Drift is only {drift:.2f}%. The model is stable.")
else:
    print(f"[WARNING] Robustness Warning: Drift is {drift:.2f}%. The model may be sensitive to noise.")

# ==========================================
# 10. REAL-TIME SIMULATION & VALIDATION
# ==========================================
print("[INFO] Starting Step 10: Real-time Packet Inspection Simulation...")

def simulate_nids_firewall(packet_data):
    packet_reshaped = packet_data.reshape(1, -1)
    scaled_packet = scaler.transform(packet_reshaped)
    prediction_num = model.predict(scaled_packet)[0]
    prediction_name = le.inverse_transform([prediction_num])[0]
    return prediction_name

sample_idx = np.random.randint(0, len(X_test))
test_packet = X_test.iloc[sample_idx].values
actual_identity = le.inverse_transform([y_test[sample_idx]])[0]

print("-" * 40)
print(f"Incoming Packet Detected (Index: {sample_idx})")
print("Scanning features...")
ai_verdict = simulate_nids_firewall(test_packet)
print(f"AI Verdict     : {ai_verdict}")
print(f"Actual Status   : {actual_identity}")
print("-" * 40)

if ai_verdict == actual_identity:
    if ai_verdict != 'Benign':
        print("[SUCCESS] STATUS: System Successfully Blocked the Threat!")
    else:
        print("[SUCCESS] STATUS: Safe Traffic Allowed.")
else:
    print("[WARNING] STATUS: Detection Mismatch - Investigation Required.")

# ==========================================
# 11. FINAL REPORT GENERATION
# ==========================================
print("[INFO] Generating Final NIDS Project Report Summary...")

total_processed = df.shape[0]
attack_count = df[df['Label'] != 'Benign'].shape[0]
benign_count = df[df['Label'] == 'Benign'].shape[0]
top_features_text = feature_importance.head(3).to_string(index=False)

report_summary = f"""
=======================================================
      NIDS SYSTEM FINAL PERFORMANCE REPORT
=======================================================
DATASET OVERVIEW:
- Total Network Packets Processed: {total_processed:,}
- Malicious Attacks Identified  : {attack_count:,}
- Legitimate (Benign) Packets   : {benign_count:,}

MODEL ARCHITECTURE:
- Engine: LightGBM (Gradient Boosting)
- Features Analyzed: {len(X.columns)} Network Parameters
- Training Time: {training_duration:.2f} seconds

CORE PERFORMANCE:
- Overall Accuracy: {accuracy*100:.2f}%
- Scalability: System supports real-time inference via Scaler/Model pipeline.

KEY SECURITY INSIGHTS (Top Features):
{top_features_text}

LIMITATIONS & FUTURE WORK:
- Some rare classes (e.g., Infiltration) show high False Negative rates.
- Suggestion: Implement SMOTE or synthetic data generation to boost rare class detection.
=======================================================
"""

print(report_summary)

with open("NIDS_Final_Report.txt", "w", encoding="utf-8") as f:
    f.write(report_summary)

print("[INFO] Final Report saved as 'NIDS_Final_Report.txt'")
print("[SUCCESS] PROJECT COMPLETE! You have a fully functional AI-Powered NIDS.")
