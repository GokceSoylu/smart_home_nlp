import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_vector_tfidf import sentence_vector_tfidf

commands = [
    ("lambayı aç", "LIGHT_ON"),
    ("ışıkları kapat", "LIGHT_OFF"),
    ("odayı ısıt", "HEAT_ON"),
    ("klimayı kapat", "AC_OFF")
]

command_texts = [text for text, _ in commands]

# TF-IDF fit
vectorizer = TfidfVectorizer()
vectorizer.fit(command_texts)

command_vectors = [
    sentence_vector_tfidf(text, vectorizer) for text, _ in commands
]

def predict_command(sentence, threshold=0.75):
    vec = sentence_vector_tfidf(sentence, vectorizer)
    sims = cosine_similarity([vec], command_vectors)[0]

    idx = np.argmax(sims)
    score = sims[idx]

    if score >= threshold:
        return commands[idx][1], score
    else:
        return "UNKNOWN", score


if __name__ == "__main__":
    tests = [
        "lambayı aç",
        "ışıkları kapat",
        "odayı ısıt",
        "klimayı durdur",
        "alakasız bir cümle"
    ]

    for t in tests:
        cmd, score = predict_command(t)
        print(f"{t} → {cmd} ({score:.2f})")
