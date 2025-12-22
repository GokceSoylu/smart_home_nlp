import os
import numpy as np
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "w2v_minimal.model")

model = Word2Vec.load(MODEL_PATH)

def sentence_vector_tfidf(sentence, vectorizer):
    tfidf = vectorizer.transform([sentence])
    feature_names = vectorizer.get_feature_names_out()

    vec = np.zeros(model.vector_size)
    weight_sum = 0

    for col in tfidf.nonzero()[1]:
        word = feature_names[col]
        weight = tfidf[0, col]

        if word in model.wv:
            vec += model.wv[word] * weight
            weight_sum += weight

    if weight_sum != 0:
        vec /= weight_sum

    return vec
