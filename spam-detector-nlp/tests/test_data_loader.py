from src.spam_detector.data_loader import load_sms_dataset

def test_load_sms_dataset_sukses():
    # Act: Coba panggil data dummy kita yang sudah bersih
    df = load_sms_dataset("data/dummy_data.tsv")
    
    # Assert: Tuntut bahwa tabel tersebut harus memiliki 12 baris data!
    assert len(df) == 12
