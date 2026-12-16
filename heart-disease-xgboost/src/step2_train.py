import pandas as pd
import numpy as np
import os
import joblib # Untuk menyimpan model
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

TRAIN_PATH = "data/train.csv"
MODEL_PATH = "data/rf_model.pkl" # Sekarang akan menyimpan 5 model
ENCODERS_PATH = "data/encoders.pkl"

def main():
    print("=== Langkah 2: Preprocessing dan Training (K-Fold Ensemble) ===")
    
    if not os.path.exists(TRAIN_PATH):
        print(f"ERROR: File {TRAIN_PATH} tidak ditemukan.")
        return
        
    df = pd.read_csv(TRAIN_PATH)
    
    # 1. Menentukan Fitur (X) dan Target (y)
    print("Memisahkan fitur dan target...")
    X = df.drop(columns=['id', 'Heart Disease'])
    
    # XGBoost hanya menerima angka 0 dan 1
    y = df['Heart Disease'].map({'Absence': 0, 'Presence': 1})
    
    # 2. Preprocessing Data
    kolom_numerik = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    kolom_kategori = X.select_dtypes(include=['object']).columns.tolist()
    
    encoders = {}
    for col in kolom_kategori:
        le = LabelEncoder()
        X[col] = X[col].fillna('Unknown')
        X[col] = le.fit_transform(X[col])
        encoders[col] = le
        
    imputer = SimpleImputer(strategy='mean')
    X[kolom_numerik] = imputer.fit_transform(X[kolom_numerik])
    
    preprocessing_tools = {
        'encoders': encoders,
        'imputer': imputer,
        'kolom_numerik': kolom_numerik,
        'kolom_kategori': kolom_kategori
    }
    
    # 3. K-Fold Cross Validation
    print("Membagi data menjadi 5 lipatan (K-Fold)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    models = []
    fold_scores = []
    
    # XGBoost menerima array, jadi kita ubah Dataframe menjadi Array
    X_array = X.values
    y_array = y.values
    
    # 4. Melatih 5 Model
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_array, y_array)):
        print(f"\n--- Melatih Model {fold + 1} dari 5 ---")
        X_train, X_val = X_array[train_idx], X_array[val_idx]
        y_train, y_val = y_array[train_idx], y_array[val_idx]
        
        model = XGBClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_val)
        akurasi = accuracy_score(y_val, y_pred)
        print(f"Akurasi Model {fold + 1}: {akurasi * 100:.2f}%")
        
        models.append(model)
        fold_scores.append(akurasi)
        
    # 5. Mengevaluasi Skor Keseluruhan
    rata_rata_akurasi = np.mean(fold_scores)
    print(f"\n[HASIL] Rata-rata Akurasi dari 5 Model: {rata_rata_akurasi * 100:.2f}%")
    
    # 6. Menyimpan Model HANYA jika skornya lebih tinggi
    BEST_SCORE_PATH = "data/best_score_kfold.txt" # Kita buat file skor baru khusus K-Fold
    
    skor_terbaik_lama = 0.0
    if os.path.exists(BEST_SCORE_PATH):
        with open(BEST_SCORE_PATH, 'r') as f:
            skor_terbaik_lama = float(f.read().strip())
    
    if rata_rata_akurasi > skor_terbaik_lama:
        print(f"\n[SUKSES] Skor NAIK! (Dari {skor_terbaik_lama * 100:.2f}% ke {rata_rata_akurasi * 100:.2f}%)")
        print("Menyimpan 5 model baru...")
        joblib.dump(models, MODEL_PATH)
        joblib.dump(preprocessing_tools, ENCODERS_PATH)
        with open(BEST_SCORE_PATH, 'w') as f:
            f.write(str(rata_rata_akurasi))
        print("Semua 5 model berhasil disimpan di dalam rf_model.pkl!")
    else:
        print(f"\n[GAGAL] Skor TURUN atau SAMA. (Dari {skor_terbaik_lama * 100:.2f}% ke {rata_rata_akurasi * 100:.2f}%)")
        print("Model TIDAK disimpan. Model terbaik sebelumnya tetap aman.")

if __name__ == "__main__":
    main()