from gensim.models import Word2Vec, KeyedVectors
from gensim.utils import simple_preprocess
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "corpus.txt")
PRETRAINED_PATH = os.path.join(BASE_DIR, "models", "trmodel")
OUTPUT_PATH = os.path.join(BASE_DIR, "models", "word2vec_finetuned.model")

# 1️⃣ Corpus'u oku
sentences = []
with open(DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        tokens = simple_preprocess(line)
        if tokens:
            sentences.append(tokens)

print(f"Eğitim için {len(sentences)} cümle yüklendi")

# 2️⃣ Pre-trained Word2Vec'i LATIN-1 encoding ile yükle
print("Pre-trained Word2Vec modeli yükleniyor (latin-1)...")

pretrained_vectors = KeyedVectors.load_word2vec_format(
    PRETRAINED_PATH,
    binary=False,
    encoding="latin-1"
)

# 3️⃣ Yeni Word2Vec modeli oluştur (400 dim)
model = Word2Vec(
    vector_size=pretrained_vectors.vector_size,
    window=5,
    min_count=1,
    workers=4
)

# 4️⃣ Vocabulary oluştur
model.build_vocab(sentences)

# 5️⃣ Pretrained vektörleri aktar
model.wv.intersect_word2vec_format(
    PRETRAINED_PATH,
    binary=False,
    encoding="latin-1",
    lockf=1.0
)

# 6️⃣ Fine-tuning
model.train(
    sentences,
    total_examples=len(sentences),
    epochs=20
)

# 7️⃣ Modeli kaydet
model.save(OUTPUT_PATH)

print("Fine-tuning tamamlandı. Model kaydedildi.")
