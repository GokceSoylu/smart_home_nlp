from command_matcher import predict_command
from sklearn.metrics import precision_recall_fscore_support

test_data = [
    ("lambayı aç", "LIGHT_ON"),
    ("ışığı yak", "LIGHT_ON"),
    ("ışıkları kapat", "LIGHT_OFF"),
    ("lambayı söndür", "LIGHT_OFF"),
    ("odayı ısıt", "HEAT_ON"),
    ("klimayı kapat", "AC_OFF"),
    ("prizi aç", "PLUG_ON"),
    ("prizi kapat", "PLUG_OFF"),
    ("bilgisayarımı aç", "UNKNOWN"),
    ("hava bugün çok güzel", "UNKNOWN"),
    ("müzik çal", "UNKNOWN"),
    ("interneti kapat", "UNKNOWN")
]

y_true = []
y_pred = []

for text, true_label in test_data:
    pred, score = predict_command(text)
    y_true.append(true_label)
    y_pred.append(pred)

precision, recall, f1, _ = precision_recall_fscore_support(
    y_true, y_pred, average="macro"
)

print("Precision:", round(precision, 2))
print("Recall:", round(recall, 2))
print("F1-score:", round(f1, 2))

