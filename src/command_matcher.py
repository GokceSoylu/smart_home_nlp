import pickle
import numpy as np
import os
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models", "sbert")

# Embeddingleri yükle
with open(os.path.join(MODEL_DIR, "embeddings.pkl"), "rb") as f:
    data = pickle.load(f)

sentences = data["sentences"]
labels = data["labels"]
embeddings = data["embeddings"]

# SBERT model
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

def predict_command(text, threshold=0.75):
    vec = model.encode([text])
    sims = cosine_similarity(vec, embeddings)[0]

    idx = np.argmax(sims)
    score = sims[idx]

    if score >= threshold:
        return labels[idx], score
    else:
        return "UNKNOWN", score


# TEST
tests = [
    "lambayı aç",
    "ışıkları kapat",
    "odayı biraz ısıt",
    "klimayı durdur",
    "alakasız bir cümle yazıyorum"
]

for t in tests:
    cmd, score = predict_command(t)
    print(f"{t} → {cmd} ({score:.2f})")
