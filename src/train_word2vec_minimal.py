from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_PATH = os.path.join(BASE_DIR, "data", "corpus.txt")
MODEL_PATH = os.path.join(BASE_DIR, "models", "w2v_minimal.model")

sentences = []

with open(CORPUS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        tokens = simple_preprocess(line)
        if tokens:
            sentences.append(tokens)

print("Toplam cümle:", len(sentences))

model = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=5,
    min_count=1,
    workers=4,
    epochs=30
)

model.save(MODEL_PATH)
print("Word2Vec minimal model kaydedildi.")
