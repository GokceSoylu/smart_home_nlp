import numpy as np
from gensim.models import Word2Vec
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "w2v_minimal.model")

model = Word2Vec.load(MODEL_PATH)

def sentence_vector_mean(sentence):
    words = sentence.split()
    vectors = [model.wv[w] for w in words if w in model.wv]

    if not vectors:
        return np.zeros(model.vector_size)

    return np.mean(vectors, axis=0)
