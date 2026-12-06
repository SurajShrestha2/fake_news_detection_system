import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# download the nltk data (only needed the first time)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

lemma_cache = {}


def remove_datelines(text):
    # remove the publisher name at the start, like "WASHINGTON (Reuters) -"
    text = re.sub(r"^.{0,60}?\((Reuters|AP|AFP)\)\s*-?\s*", "", text)

    # remove image credits and watermarks
    text = text.replace("Getty Images", "")
    text = re.sub(r"Featured image via[^.\n]*", "", text)
    text = re.sub(r"Image via[^.\n]*", "", text)
    return text.strip()


def clean_text(text):
    # take out the publisher lines first
    text = remove_datelines(text)

    # make everything lowercase
    text = text.lower()

    # remove links
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # keep only letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # split into words, remove stopwords, lemmatize
    words = []
    for word in text.split():
        if word in stop_words:
            continue
        if len(word) < 2:
            continue
        # only lemmatize a word the first time we see it
        if word not in lemma_cache:
            lemma_cache[word] = lemmatizer.lemmatize(word)
        words.append(lemma_cache[word])

    return " ".join(words)


def get_stylometry(text):
    # simple style features, used in Sprint 4 fallback
    letters = [c for c in text if c.isalpha()]
    capitals = [c for c in letters if c.isupper()]
    punctuation = [c for c in text if c in "!?.,;:\"'-"]

    # split into sentences
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    word_count = len(text.split())

    caps_ratio = len(capitals) / len(letters) if len(letters) > 0 else 0
    punct_density = len(punctuation) / len(text) if len(text) > 0 else 0
    avg_sentence_length = word_count / len(sentences) if len(sentences) > 0 else 0

    return {
        "caps_ratio": round(caps_ratio, 4),
        "punctuation_density": round(punct_density, 4),
        "avg_sentence_length": round(avg_sentence_length, 2),
    }


def preprocess_text(text):
    # raw_text stays the same as the user typed it
    # cleaned_text is the cleaned version for the models
    return {
        "raw_text": text,
        "cleaned_text": clean_text(text),
    }