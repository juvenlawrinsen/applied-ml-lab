from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

def create_pipeline() -> Pipeline:
    """
    Membuat blueprint model machine learning (Pipeline).
    Tahap 1: TfidfVectorizer (Mengubah teks menjadi angka)
    Tahap 2: MultinomialNB (Otak AI yang mempelajari pola)
    """
    pipeline = Pipeline([
        ('vectorizer', TfidfVectorizer()),
        ('classifier', MultinomialNB())
    ])
    
    return pipeline
