import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import os
import pickle

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "TR_Commands.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "models", "sbert")

os.makedirs(MODEL_DIR, exist_ok=True)

# SBERT modelini yükle
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# Excel oku
df = pd.read_excel(DATA_PATH)

sentences = df["sentence"].tolist()
labels = df["core_command"].tolist()

# Embedding üret
embeddings = model.encode(sentences, show_progress_bar=True)

# Kaydet
with open(os.path.join(MODEL_DIR, "embeddings.pkl"), "wb") as f:
    pickle.dump(
        {
            "sentences": sentences,
            "labels": labels,
            "embeddings": embeddings
        },
        f
    )

print("SBERT embeddingler üretildi ve kaydedildi.")
print(f"Toplam cümle: {len(sentences)}")
print(f"Embedding boyutu: {embeddings.shape[1]}")
