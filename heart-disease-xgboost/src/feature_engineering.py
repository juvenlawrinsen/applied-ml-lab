import pandas as pd

def tambah_fitur_baru(df):
    """
    Fungsi ini digunakan untuk menambahkan kolom/fitur baru (Feature Engineering).
    Harus dipakai di data Latihan (Step 2) dan data Ujian (Step 3).
    """
    # Menghindari pesan peringatan (SettingWithCopyWarning) dari pandas
    df = df.copy()
    
    print("Menerapkan Feature Engineering...")
    
    # Fitur 1: Rasio Detak Jantung Maksimal dengan Umur
    # Semakin tua, normalnya detak jantung maksimal semakin turun
    # Jika rasio ini aneh, mungkin itu pertanda penyakit
    df['HR_Age_Ratio'] = df['Max HR'] / df['Age']
    
    # Fitur 2: Interaksi Kolesterol dan Tekanan Darah (BP)
    # Orang yang tekanan darahnya tinggi DAN kolesterolnya tinggi berisiko sangat besar
    df['Cholesterol_BP_Multiply'] = df['Cholesterol'] * df['BP']
    
    # Fitur 3: Pengelompokan Umur (Binning)
    # Kadang model lebih mudah mengerti kelompok "Muda/Tua" daripada angka pasti
    # Kita bagi umur menjadi 5 kelompok angka (0, 1, 2, 3, 4)
    df['Age_Group'] = pd.cut(df['Age'], bins=5, labels=False)
    
    return df
