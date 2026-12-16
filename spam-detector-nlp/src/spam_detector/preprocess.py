import re, string 
from typing import Optional

STOPWORDS = frozenset({
    'a', 'an', 'the', 'is', 'it', 'in', 'at', 'to', 'for', 'of', 'and', 'or'
})

def remove_punctuation(text: str) -> str:
    return text.translate(str.maketrans('', '', string.punctuation))

def normalize_whitespace(text: str) -> str:
    return ' '.join(text.split())

def remove_urls(text: str) -> str:
    return re.sub(r'https?://\S+|www\.\S+', '', text)

def preprocess_text(
    raw: str,
    lowercase: bool = True,
    remove_stops: bool = False, 
    max_length: Optional[int] = None, 
) -> str:
    if not isinstance(raw, str):
        raise TypeError(f'Expected str, got {type(raw).__name__}')
    
    text = remove_urls(raw)
    text = remove_punctuation(text)

    if lowercase:
        text = text.lower()
    
    if remove_stops:
        text = ' '.join(w for w in text.split() if w.lower() not in STOPWORDS)

    text = normalize_whitespace(text)

    if max_length:
        text = text[:max_length]
    
    return text