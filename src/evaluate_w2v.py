from command_matcher_w2v import predict_command as predict_mean
from command_matcher_w2v_tfidf import predict_command as predict_tfidf
from sklearn.metrics import precision_recall_fscore_support

test_data = [
    ("lambayı aç", "LIGHT_ON"),
    ("ışığı yak", "LIGHT_ON"),
    ("ışıkları kapat", "LIGHT_OFF"),
    ("lambayı söndür", "LIGHT_OFF"),
    ("odayı ısıt", "HEAT_ON"),
    ("klimayı kapat", "AC_OFF"),
    ("bilgisayarımı aç", "UNKNOWN"),
    ("hava çok güzel", "UNKNOWN"),
    ("müzik çal", "UNKNOWN")
]

def evaluate(predict_func):
    y_true, y_pred = [], []

    for text, label in test_data:
        pred, _ = predict_func(text)
        y_true.append(label)
        y_pred.append(pred)

    return precision_recall_fscore_support(
        y_true, y_pred, average="macro"
    )[:3]


p_mean, r_mean, f_mean = evaluate(predict_mean)
p_tfidf, r_tfidf, f_tfidf = evaluate(predict_tfidf)

print("Word2Vec Mean")
print("Precision:", round(p_mean, 2))
print("Recall:", round(r_mean, 2))
print("F1:", round(f_mean, 2))

print("\nWord2Vec TF-IDF")
print("Precision:", round(p_tfidf, 2))
print("Recall:", round(r_tfidf, 2))
print("F1:", round(f_tfidf, 2))

