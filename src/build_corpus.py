import pandas as pd
import re

# Excel dosyasını oku
df = pd.read_excel("../data/TR_Commands.xlsx")

sentences = []

for sentence in df["sentence"]:
    # Küçük harf (zaten öyle ama garanti)
    sentence = sentence.lower()

    # Türkçe karakterler kalsın, noktalama temizlensin
    sentence = re.sub(r"[^\w\sçğıöşü]", "", sentence)

    # Fazla boşlukları temizle
    sentence = re.sub(r"\s+", " ", sentence).strip()

    sentences.append(sentence)

# Corpus'u txt olarak yaz
with open("../data/corpus.txt", "w", encoding="utf-8") as f:
    for s in sentences:
        f.write(s + "\n")

print(f"Corpus oluşturuldu. Toplam cümle sayısı: {len(sentences)}")
