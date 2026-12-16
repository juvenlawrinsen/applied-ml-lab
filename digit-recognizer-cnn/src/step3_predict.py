import pandas as pd
import numpy as np
import os
from tensorflow.keras.models import load_model

TEST_PATH = "data/test.csv"
SUBMISSION_PATH = "data/submission.csv"

def main():
    print("=== Langkah 3: Membuat Tebakan dengan Keroyokan 5 AI (Ensemble) ===")
    
    if not os.path.exists(TEST_PATH):
        print(f"ERROR: File {TEST_PATH} tidak ditemukan.")
        return
        
    print("Membaca data test...")
    df_test = pd.read_csv(TEST_PATH)
    
    print("Memproses format gambar...")
    X_test_raw = df_test.values
    X_test = X_test_raw / 255.0
    X_test = X_test.reshape(-1, 28, 28, 1)
    
    # 2. MEMUAT KE-5 OTAK AI
    print("Membangunkan kelima otak AI...")
    models = []
    for i in range(1, 6):
        model_path = f"data/keras_model_fold_{i}.keras"
        if not os.path.exists(model_path):
            print(f"ERROR: Otak AI ke-{i} belum dilatih! Jalankan step2_train.py dulu.")
            return
        
        print(f"- Memuat AI ke-{i}...")
        model = load_model(model_path)
        models.append(model)
        
    # 3. MEMBUAT PREDIKSI BERSAMA (VOTING)
    print("\nAI sedang mengadakan rapat untuk menebak 28.000 gambar...")
    semua_prediksi_prob = []
    
    for i, model in enumerate(models):
        print(f"- Mengambil surat suara dari AI ke-{i+1}...")
        prob = model.predict(X_test, verbose=0)
        semua_prediksi_prob.append(prob)
        
    # Rata-ratakan hasil surat suara
    print("Menghitung rata-rata probabilitas dari kelima AI...")
    rata_rata_prob = np.mean(semua_prediksi_prob, axis=0)
    
    # Pilih angka dengan akumulasi suara terbanyak
    tebakan_akhir = np.argmax(rata_rata_prob, axis=1)
    
    # 4. MENYUSUN FILE SUBMISSION
    print("\nMenyusun file hasil untuk Kaggle...")
    image_ids = range(1, len(tebakan_akhir) + 1)
    
    submission = pd.DataFrame({
        'ImageId': image_ids,
        'Label': tebakan_akhir
    })
    
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Selesai! File tebakan telah disimpan di: {SUBMISSION_PATH}")
    print("Sekarang Anda bisa meng-upload file tersebut ke website Kaggle!")

if __name__ == "__main__":
    main()
