import pandas as pd
import numpy as np
import os
import joblib

TEST_PATH = "data/test.csv"
MODEL_PATH = "data/rf_model.pkl" # Berisi kotak (list) yang di dalamnya ada 5 model
ENCODERS_PATH = "data/encoders.pkl"
SUBMISSION_PATH = "data/submission.csv"

def main():
    print("=== Langkah 3: Prediksi dan Submit (K-Fold Ensemble) ===")
    
    if not os.path.exists(TEST_PATH):
        print(f"ERROR: File {TEST_PATH} tidak ditemukan.")
        return
        
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODERS_PATH):
        print("ERROR: Model belum dilatih! Jalankan step2_train.py terlebih dahulu.")
        return
        
    print("Membaca data test...")
    df_test = pd.read_csv(TEST_PATH)
    
    test_ids = df_test['id']
    X_test = df_test.drop(columns=['id'])
    
    print("Memuat kelima model yang sudah dilatih...")
    models = joblib.load(MODEL_PATH) # Memuat list berisi 5 model XGBoost
    prep = joblib.load(ENCODERS_PATH)
    
    encoders = prep['encoders']
    imputer = prep['imputer']
    kolom_numerik = prep['kolom_numerik']
    kolom_kategori = prep['kolom_kategori']
    
    print("Melakukan preprocessing pada data test...")
    
    for col in kolom_kategori:
        le = encoders[col]
        X_test[col] = X_test[col].fillna('Unknown')
        X_test[col] = X_test[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
        X_test[col] = le.transform(X_test[col])
        
    X_test[kolom_numerik] = imputer.transform(X_test[kolom_numerik])
    
    # XGBoost menerima array, jadi kita ubah Dataframe menjadi Array
    X_test_array = X_test.values
    
    print("Membuat tebakan (prediksi) dari 5 model sekaligus...")
    semua_prediksi_prob = []
    
    for i, model in enumerate(models):
        print(f"- Mengambil hasil tebakan dari Model {i+1}...")
        # model.predict_proba menghasilkan peluang/probabilitas. 
        # Kita ambil indeks ke-1 karena indeks ke-1 adalah peluang kelas "1" (Presence/Sakit)
        prob = model.predict_proba(X_test_array)[:, 1] 
        semua_prediksi_prob.append(prob)
        
    # Rata-ratakan peluang sakit dari ke-5 model
    print("Menghitung rata-rata hasil voting...")
    rata_rata_prob = np.mean(semua_prediksi_prob, axis=0)
    
    # Jika peluang rata-rata >= 50% (0.5), kita anggap Sakit (1). Jika tidak, Sehat (0).
    prediksi_angka = (rata_rata_prob >= 0.5).astype(int)
    
    print("Menyimpan hasil ke submission.csv...")
    submission = pd.DataFrame({
        'id': test_ids,
        'Heart Disease': prediksi_angka
    })
    
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Selesai! File tebakan telah disimpan di: {SUBMISSION_PATH}")
    print("Sekarang Anda bisa meng-upload file tersebut ke website Kaggle!")

if __name__ == "__main__":
    main()
