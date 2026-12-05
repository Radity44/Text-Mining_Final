import os
import re
import joblib
import numpy as np
import pandas as pd

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

RAW_PATH = "data/raw/raw_dataset.csv"
CLEAN_PATH = "data/clean/clean_dataset.csv"
FINAL_PATH = "data/final/final_dataset.csv"

print("=== FASE 2: DATA CLEANING ===")
df = pd.read_csv(RAW_PATH)
print(f"Jumlah baris awal : {len(df)}")

df_clean = df.copy()
df_clean = df_clean.dropna(subset=["title", "content", "category", "full_text"])
df_clean = df_clean.drop_duplicates(subset=["url"]).reset_index(drop=True)
df_clean = df_clean[df_clean["content"].str.len() >= 100].reset_index(drop=True)

os.makedirs("data/clean", exist_ok=True)
df_clean.to_csv(CLEAN_PATH, index=False, encoding="utf-8-sig")
print(f"Jumlah baris setelah cleaning : {len(df_clean)}")
print("Distribusi kategori bersih:")
print(df_clean["category"].value_counts())

print("\n=== FASE 3: TEXT PREPROCESSING PIPELINE ===")
stop_factory = StopWordRemoverFactory()
stopwords_id = set(stop_factory.get_stop_words())
stopwords_id.update(["suaracom", "jakarta", "baca", "juga", "kata", "ujar", "jelas", "mengatakan"])

stem_factory = StemmerFactory()
stemmer = stem_factory.create_stemmer()

SLANG_DICT = {
    "gk": "tidak", "gak": "tidak", "ga": "tidak", "tdk": "tidak",
    "yg": "yang", "dgn": "dengan", "utk": "untuk", "dlm": "dalam",
    "pd": "pada", "dr": "dari", "sdh": "sudah", "blm": "belum",
    "krn": "karena", "bgt": "banget", "jd": "jadi", "tp": "tapi",
    "trs": "terus", "bs": "bisa", "dg": "dengan", "kpd": "kepada"
}

global_stem_cache = {}

def fast_preprocess(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    tokens = text.split()
    out = []
    for tok in tokens:
        tok = SLANG_DICT.get(tok, tok)
        if tok not in stopwords_id and len(tok) > 2:
            if tok not in global_stem_cache:
                global_stem_cache[tok] = stemmer.stem(tok)
            stemmed = global_stem_cache[tok]
            if stemmed and stemmed not in stopwords_id:
                out.append(stemmed)
    return " ".join(out)

df_clean["token_count_raw"] = df_clean["full_text"].apply(lambda x: len(str(x).split()))
df_clean["clean_text"] = df_clean["full_text"].apply(fast_preprocess)
df_clean["token_count_clean"] = df_clean["clean_text"].apply(lambda x: len(str(x).split()))

os.makedirs("data/final", exist_ok=True)
df_clean.to_csv(FINAL_PATH, index=False, encoding="utf-8-sig")
print(f"Dataset final tersimpan di: {FINAL_PATH} ({len(df_clean)} baris)")
print(f"Rata-rata token mentah : {df_clean['token_count_raw'].mean():.1f}")
print(f"Rata-rata token bersih : {df_clean['token_count_clean'].mean():.1f}")

print("\n=== FASE 4 & 5: DATA SPLITTING & EKSTRAKSI FITUR TF-IDF (NO DATA LEAKAGE) ===")
X_text = df_clean["clean_text"].fillna("")
y = df_clean["category"]

# Split data di awal sebelum fit TfidfVectorizer agar tidak terjadi data leakage
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text, y, test_size=0.2, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(
    max_features=5000,
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

# Fit HANYA pada data latih (960 dokumen), lalu transform pada data uji (240 dokumen)
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

n_docs, n_features = X_train.shape
total_elements = n_docs * n_features
nnz = X_train.nnz
zero_elements = total_elements - nnz
sparsity = (zero_elements / total_elements) * 100
density = (nnz / total_elements) * 100

print(f"Data Latih (fit_transform) : {X_train.shape[0]} dokumen")
print(f"Data Uji (transform)       : {X_test.shape[0]} dokumen")
print(f"Jumlah fitur (kolom)       : {n_features} kata unik")
print(f"Total elemen matriks latih : {total_elements:,}")
print(f"Elemen non-zero            : {nnz:,}")
print(f"Elemen zero                : {zero_elements:,}")
print(f"Sparsity                   : {sparsity:.2f}%")
print(f"Density                    : {density:.2f}%")

feature_names = np.array(vectorizer.get_feature_names_out())
print("\n=== TOP 5 KATA KUNCI PER KATEGORI (DATA LATIH) ===")
for cat in sorted(y_train.unique()):
    mask = (y_train.values == cat)
    mean_tfidf = np.asarray(X_train[mask].mean(axis=0)).ravel()
    top_indices = mean_tfidf.argsort()[::-1][:5]
    top_terms = [f"{feature_names[i]} ({mean_tfidf[i]:.4f})" for i in top_indices]
    print(f"[{cat.upper():<9}]: " + ", ".join(top_terms))

print("\n=== FASE 6 & 7: PELATIHAN & EVALUASI NAIVE BAYES ===")
model_nb = MultinomialNB(alpha=1.0)
model_nb.fit(X_train, y_train)
y_pred = model_nb.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"Akurasi Data Uji (240 artikel): {acc * 100:.2f}%\n")
print(classification_report(y_test, y_pred))

labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)
print("Confusion Matrix (rows=aktual, cols=prediksi):")
print(pd.DataFrame(cm, index=labels, columns=labels))

os.makedirs("models", exist_ok=True)
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
joblib.dump(model_nb, "models/classifier_model.pkl")
print("\nModel & Vectorizer berhasil disimpan ke models/!")
