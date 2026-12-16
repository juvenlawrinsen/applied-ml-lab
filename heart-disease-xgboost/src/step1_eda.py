import pandas as pd
import os

# Tentukan path relatif dari letak script ini dijalankan
# Mengasumsikan dijalankan dari dalam folder heart-disease-predictor/
DATA_PATH = "data/train.csv"

def main():
    print("=== Langkah 1: Exploratory Data Analysis (EDA) ===")
    
    # Mengecek apakah file ada
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: File {DATA_PATH} tidak ditemukan.")
        print("Silakan unduh train.csv dari Kaggle dan letakkan di dalam folder 'data/'.")
        return
    
    # Membaca data
    print("Membaca data...")
    df = pd.read_csv(DATA_PATH)
    
    # Menampilkan dimensi data (Baris x Kolom)
    print(f"\n[INFO] Dimensi Data: {df.shape[0]} baris, {df.shape[1]} kolom.")
    
    # Menampilkan 5 data pertama
    print("\n[INFO] 5 Baris Pertama:")
    print(df.head())
    
    # Mengecek informasi kolom dan tipe datanya
    print("\n[INFO] Informasi Tipe Data:")
    print(df.info())
    
    # Mengecek missing values (data yang kosong)
    print("\n[INFO] Jumlah Data yang Kosong (Missing Values) per Kolom:")
    print(df.isnull().sum())
    
    print("\n=== EDA Selesai ===")

if __name__ == "__main__":
    main()
