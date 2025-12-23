# preprocessing.py
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import emoji

# Download required NLTK files (only runs once)
nltk.download("stopwords")
nltk.download("wordnet")

# Stopwords and negation words
STOPWORDS = set(stopwords.words("english"))
NEGATION_WORDS = {
    "no", "not", "never", "nor",
    "none", "cannot", "cant", "can't",
    "doesnt", "doesn't", "dont", "don't",
    "didnt", "didn't", "isnt", "isn't",
    "wasnt", "wasn't", "arent", "aren't",
    "wont", "won't", "wouldnt", "wouldn't",
    "shouldnt", "shouldn't", "couldnt", "couldn't",
    "havent", "haven't", "hasnt", "hasn't", "hadnt", "hadn't"
}

# Remove negation words from stopwords
STOPWORDS = STOPWORDS - NEGATION_WORDS

LEMMATIZER = WordNetLemmatizer()

# ----------------------------
# Negation scope function (smart)
# ----------------------------
def apply_negation_scope(tokens, max_scope=3):
    """
    Negates up to max_scope tokens after a negation word.
    Keeps negation words and NOT_* tokens for TF-IDF.
    """
    result = []
    negate_counter = 0
    for token in tokens:
        if token in NEGATION_WORDS:
            negate_counter = max_scope
            result.append(token)  # keep negation word
        elif negate_counter > 0:
            result.append("NOT_" + token)
            negate_counter -= 1
        else:
            result.append(token)
    return result

# ----------------------------
# Full cleaning function
# ----------------------------
def apply_negation_scope(tokens, max_scope=3):
    """
    Negates up to max_scope tokens after a negation word.
    Keeps negation words and NOT_* tokens for TF-IDF.
    """
    result = []
    negate_counter = 0
    for token in tokens:
        if token in NEGATION_WORDS:
            negate_counter = max_scope
            result.append(token)  # keep negation word
        elif negate_counter > 0:
            result.append("NOT_" + token)
            negate_counter -= 1
        else:
            result.append(token)
    return result

# ----------------------------
# Full cleaning function
# ----------------------------
def clean_text(text):
    if not isinstance(text, str):
        return ""

    # ---------------------------
    # 1) Extract emojis (updated)
    # ---------------------------
    emojis_found = [char for char in text if char in emoji.EMOJI_DATA]

    # ---------------------------
    # 2) Lowercase text
    # ---------------------------
    text = text.lower()

    # ---------------------------
    # 3) Remove URLs + HTML
    # ---------------------------
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)

    # ---------------------------
    # 4) Remove punctuation BUT KEEP emojis
    # ---------------------------
    text = text.translate(str.maketrans("", "", string.punctuation))

    # ---------------------------
    # 5) Keep alphabets + emojis only  (UPDATED)
    # ---------------------------
    text = ''.join(c if c.isalpha() or c in emoji.EMOJI_DATA else " " for c in text)

    # ---------------------------
    # 6) Tokenize
    # ---------------------------
    tokens = text.split()

    # ---------------------------
    # 7) Remove stopwords (do NOT remove emojis)
    # ---------------------------
    tokens = [t for t in tokens if t not in STOPWORDS]

    # ---------------------------
    # 8) Lemmatize
    # ---------------------------
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]

    # ---------------------------
    # 9) Apply negation scope
    # ---------------------------
    tokens = apply_negation_scope(tokens, max_scope=3)

    # ---------------------------
    # 10) Add emojis back as separate tokens
    # ---------------------------
    tokens.extend(emojis_found)

    # ---------------------------
    # 11) Final cleaned text
    # ---------------------------
    return " ".join(tokens)

def dummy_tokenizer(text):
    return text.split()

def dummy_preprocessor(text):
    return text
