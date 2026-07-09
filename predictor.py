import pickle
import numpy as np
import tensorflow as tf

# -----------------------------
# Configuration
# -----------------------------

CHAR_MAX_LEN = 200
WORD_MAX_LEN = 50

MODEL_PATH = "model/urlnet.keras"
CHAR_TOKENIZER = "model/char_tokenizer.pkl"
WORD_TOKENIZER = "model/word_tokenizer.pkl"

# -----------------------------
# Load model once
# -----------------------------

print("Loading URLNet model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded.")

# -----------------------------
# Load tokenizers once
# -----------------------------

with open(CHAR_TOKENIZER, "rb") as f:
    char_tokenizer = pickle.load(f)

with open(WORD_TOKENIZER, "rb") as f:
    word_tokenizer = pickle.load(f)

print("Tokenizers loaded.")

# -----------------------------
# Preprocessing
# -----------------------------

def preprocess(url):

    char_seq = char_tokenizer.texts_to_sequences([url])

    word_seq = word_tokenizer.texts_to_sequences([url])

    char_seq = tf.keras.preprocessing.sequence.pad_sequences(
        char_seq,
        maxlen=CHAR_MAX_LEN,
        padding="post",
        truncating="post"
    )

    word_seq = tf.keras.preprocessing.sequence.pad_sequences(
        word_seq,
        maxlen=WORD_MAX_LEN,
        padding="post",
        truncating="post"
    )

    return (
        char_seq.astype(np.float32),
        word_seq.astype(np.float32)
    )

# -----------------------------
# Prediction
# -----------------------------

def predict_url(url):

    char_input, word_input = preprocess(url)

    prediction = model.predict(
        [char_input, word_input],
        verbose=0
    )

    probability = float(prediction[0][0])

    if probability >= 0.5:
        label = "Phishing"
    else:
        label = "Benign"

    return {
        "url": url,
        "prediction": label,
        "confidence": round(probability, 4)
    }