from gensim.models import Word2Vec
from gensim.models.phrases import Phrases, Phraser
from gensim.utils import simple_preprocess
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_PATH = os.path.join(BASE_DIR, "data", "corpus.txt")
MODEL_PATH = os.path.join(BASE_DIR, "models", "w2v_phrase.model")

sentences = []

with open(CORPUS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        sentences.append(simple_preprocess(line))

phrases = Phrases(sentences, min_count=2, threshold=5)
phraser = Phraser(phrases)

sentences_phrased = [phraser[s] for s in sentences]

model = Word2Vec(
    sentences=sentences_phrased,
    vector_size=100,
    window=5,
    min_count=1,
    workers=4,
    epochs=30
)

model.save(MODEL_PATH)
print("Phrase Word2Vec modeli kaydedildi.")
