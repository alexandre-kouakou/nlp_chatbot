"""
Clean text before it goes into the model.
"""
import re

def clean_text(text):
    """Lowercase the text, remove punctuation and extra spaces.

    Example:  "Hello!!  What's the FEE?"  ->  "hello what s the fee"
    """
    text = text.lower()                        
    text = re.sub(r"[^a-z0-9\s]", " ", text)   
    text = re.sub(r"\s+", " ", text).strip()
    return text