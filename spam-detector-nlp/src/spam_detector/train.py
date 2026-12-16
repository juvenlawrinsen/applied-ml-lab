from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from src.spam_detector.data_loader import load_sms_dataset
from src.spam_detector.preprocess import preprocess_text
from src.spam_detector.model import create_pipeline

def main():
    print("1. Memuat Dataset...")
    df = load_sms_dataset("data/dummy_data.tsv")
    
    print("2. Membersihkan Data Teks...")
    df['text_clean'] = df['text'].apply(preprocess_text)
    
    print("3. Membelah Data (Latih & Ujian)...")
    # Membelah 80% data untuk berlatih, 20% untuk ujian akhir
    X_train, X_test, y_train, y_test = train_test_split(
        df['text_clean'], 
        df['label'], 
        test_size=0.2, 
        random_state=42
    )
    
    print("4. Melatih Otak AI...")
    model = create_pipeline()
    model.fit(X_train, y_train)
    
    print("5. Menilai Ujian AI...")
    y_pred = model.predict(X_test)
    akurasi = accuracy_score(y_test, y_pred)
    
    print(f"====================================")
    print(f"🎉 SUKSES! Akurasi Model: {akurasi * 100:.2f}%")
    print(f"====================================")

if __name__ == "__main__":
    main()
