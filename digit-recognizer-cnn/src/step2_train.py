import pandas as pd
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau
from sklearn.model_selection import StratifiedKFold

TRAIN_PATH = "data/train.csv"

def build_model():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    print("=== Langkah 2: Melatih Keroyokan 5 AI (K-Fold CNN Ensemble) ===")
    
    if not os.path.exists(TRAIN_PATH):
        print(f"ERROR: File {TRAIN_PATH} tidak ditemukan.")
        return
        
    print("Membaca data...")
    df = pd.read_csv(TRAIN_PATH)
    
    y_raw = df['label'].values
    X_raw = df.drop(columns=['label']).values
    
    print("Normalisasi dan mengubah bentuk data...")
    X = X_raw / 255.0
    X = X.reshape(-1, 28, 28, 1)
    
    y = to_categorical(y_raw, num_classes=10)
    
    # Menyiapkan alat pemecah data menjadi 5 bagian
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    fold_no = 1
    for train_idx, val_idx in skf.split(X, y_raw):
        print(f"\n==================================================")
        print(f"           MEMULAI PELATIHAN AI KE-{fold_no}/5")
        print(f"==================================================")
        
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Mesin Goyang Data (Trik Augmentasi)
        datagen = ImageDataGenerator(
            rotation_range=10,
            zoom_range=0.1,
            width_shift_range=0.1,
            height_shift_range=0.1
        )
        datagen.fit(X_train)
        
        # Buat Otak AI baru dari nol
        model = build_model()
        
        # Rem otomatis jika sudah mentok
        learning_rate_reduction = ReduceLROnPlateau(monitor='val_accuracy', 
                                                patience=3, 
                                                verbose=1, 
                                                factor=0.5, 
                                                min_lr=0.00001)
        
        # Melatih selama 15 putaran untuk AI ini
        model.fit(
            datagen.flow(X_train, y_train, batch_size=64),
            epochs=15, 
            validation_data=(X_val, y_val),
            steps_per_epoch=X_train.shape[0] // 64,
            callbacks=[learning_rate_reduction]
        )
        
        # Menyimpan model AI ke-N
        nama_file = f"data/keras_model_fold_{fold_no}.keras"
        model.save(nama_file)
        print(f">>> Otak AI ke-{fold_no} berhasil disimpan sebagai {nama_file} <<<\n")
        
        fold_no += 1
        
    print("\nLuar Biasa! Kelima Otak AI telah berhasil disekolahkan!")

if __name__ == "__main__":
    main()
