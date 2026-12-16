import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

TRAIN_PATH = "data/train.csv"

def main():
    print("=== Langkah 1: Melihat Wujud Data Angka (EDA) ===")
    
    if not os.path.exists(TRAIN_PATH):
        print(f"File {TRAIN_PATH} belum ada. Tolong masukkan data train.csv dan test.csv ke folder data/ ya!")
        return

    print("Membaca data train...")
    df = pd.read_csv(TRAIN_PATH)
    
    print(f"Total gambar yang kita punya: {len(df)} gambar")
    
    # Memisahkan label (jawaban) dan piksel-piksel (gambar)
    label = df['label']
    piksel = df.drop(columns=['label'])
    
    # Menampilkan 5 gambar pertama
    print("Menggambar 5 angka pertama dari data...")
    fig, axes = plt.subplots(1, 5, figsize=(10, 3))
    
    for i in range(5):
        # Ambil baris ke-i, ubah jadi array numpy
        gambar_1d = piksel.iloc[i].values
        
        # Ubah ukurannya dari 1 baris panjang (784) menjadi kotak 2D (28 x 28)
        gambar_2d = gambar_1d.reshape(28, 28)
        
        # Gambar ke layar
        axes[i].imshow(gambar_2d, cmap='gray')
        axes[i].set_title(f"Label: {label.iloc[i]}")
        axes[i].axis('off') # Sembunyikan garis pinggir/koordinat
        
    plt.tight_layout()
    plt.show()
    print("Silakan tutup jendela gambar untuk melanjutkan (jika ada).")

if __name__ == "__main__":
    main()
