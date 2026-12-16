from src.spam_detector.preprocess import preprocess_text

def test_preprocess_text_lowercase():
    raw = "HELLO WORLD"
    result = preprocess_text(raw, lowercase=True)
    assert result == "hello world"

def test_preprocess_text_remove_urls():
    raw = "Click http://scam.com here"
    result = preprocess_text(raw)
    assert result == "click here"
