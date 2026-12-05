import os
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
"""# Implementasi Klasifikasi Dokumen Berita Berbahasa Indonesia Menggunakan TF-IDF dan Naive Bayes Berbasis Portal Berita Suara.com

**Mata Kuliah:** Text Mining (KTU1057) — Fakultas Ilmu Komputer, Universitas Jember  
**Dataset:** 1.200 Artikel Berita Suara.com (4 Kategori: Olahraga, Politik, Ekonomi, Kesehatan @ 300 artikel)

---
### Alur Tahapan (Sesuai Kerangka Materi Text Mining):
1. **Load & Eksplorasi Data Mentah (`raw_dataset.csv`)**
2. **Pembersihan Data Mentah (`clean_dataset.csv`)**
3. **Text Preprocessing Pipeline** (*Cleaning, Case Folding, Tokenizing, Normalisasi Slang, Stopword Removal, Stemming Sastrawi*)
4. **Ekstraksi Fitur TF-IDF & Analisis Statistik Ruang Fitur** (*Vocabulary, Sparsity, Density, Top Terms*)
5. **Validasi & Penyimpanan Dataset Final (`final_dataset.csv`)**
6. **Pelatihan Model Klasifikasi (Multinomial Naive Bayes) & Evaluasi** (*Accuracy, Precision, Recall, F1-Score, Confusion Matrix*)
7. **Penyimpanan Model & Vectorizer (`.pkl`) untuk Aplikasi Streamlit**"""
))

cells.append(nbf.v4.new_code_cell(
"""import os
import re
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Semua library berhasil diimpor!")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""---
## Fase 1 & 2: Load Data Mentah & Pembersihan Data (CSV)
Dataset mentah diambil dari hasil scraping portal berita `suara.com` (`scripts/scrape_suara.py`) dengan kolom: `url`, `title`, `date`, `time`, `summary`, `content`, `category`, dan `full_text`."""
))

cells.append(nbf.v4.new_code_cell(
"""RAW_PATH = "../data/raw/raw_dataset.csv"
df = pd.read_csv(RAW_PATH)

print(f"Jumlah baris awal : {len(df)}")
print(f"Kolom tersedia    : {list(df.columns)}")
print("\\nDistribusi kategori awal:")
print(df["category"].value_counts())
df.head(3)"""
))

cells.append(nbf.v4.new_code_cell(
"""# Pembersihan dataframe mentah
df_clean = df.copy()
df_clean = df_clean.dropna(subset=["title", "content", "category", "full_text"])
df_clean = df_clean.drop_duplicates(subset=["url"]).reset_index(drop=True)
df_clean = df_clean[df_clean["content"].str.len() >= 100].reset_index(drop=True)

os.makedirs("../data/clean", exist_ok=True)
CLEAN_PATH = "../data/clean/clean_dataset.csv"
df_clean.to_csv(CLEAN_PATH, index=False, encoding="utf-8-sig")

print(f"Jumlah baris setelah cleaning : {len(df_clean)}")
print("\\nDistribusi kategori bersih:")
print(df_clean["category"].value_counts())"""
))

cells.append(nbf.v4.new_markdown_cell(
"""---
## Fase 3: Text Preprocessing Pipeline
Tahapan berurutan pada kolom `full_text`:
1. **Cleaning (Regex):** Menghapus URL, mention (`@user`), hashtag (`#tag`), angka, tanda baca, dan spasi berlebih.
2. **Case Folding:** Menyeragamkan ke huruf kecil (*lowercase*).
3. **Tokenizing:** Memecah kalimat menjadi list token kata.
4. **Normalisasi Slang:** Mengubah kata singkatan/tidak baku menjadi kata baku.
5. **Stopword Removal:** Menghapus kata umum tidak informatif menggunakan daftar Sastrawi.
6. **Stemming:** Mengubah kata berimbuhan menjadi kata dasar menggunakan Sastrawi."""
))

cells.append(nbf.v4.new_code_cell(
"""# Inisialisasi Sastrawi Stopword & Stemmer
stop_factory = StopWordRemoverFactory()
stopwords_id = set(stop_factory.get_stop_words())
# Tambahan stopword khusus portal berita
stopwords_id.update(["suaracom", "jakarta", "baca", "juga", "kata", "ujar", "jelas", "mengatakan"])

stem_factory = StemmerFactory()
stemmer = stem_factory.create_stemmer()

# Kamus normalisasi slang/singkatan sederhana
SLANG_DICT = {
    "gk": "tidak", "gak": "tidak", "ga": "tidak", "tdk": "tidak",
    "yg": "yang", "dgn": "dengan", "utk": "untuk", "dlm": "dalam",
    "pd": "pada", "dr": "dari", "sdh": "sudah", "blm": "belum",
    "krn": "karena", "bgt": "banget", "jd": "jadi", "tp": "tapi",
    "trs": "terus", "bs": "bisa", "dg": "dengan", "kpd": "kepada"
}

def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # 1. Cleaning dengan Regex
    text = re.sub(r"http\\S+|www\\S+", " ", text)
    text = re.sub(r"@\\w+|#\\w+", " ", text)
    text = re.sub(r"\\d+", " ", text)
    text = re.sub(r"[^\\w\\s]", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()

    # 2. Case Folding
    text = text.lower()

    # 3. Tokenizing
    tokens = text.split()

    # 4. Normalisasi Slang & 5. Stopword Removal
    filtered_tokens = []
    for tok in tokens:
        norm_tok = SLANG_DICT.get(tok, tok)
        if norm_tok not in stopwords_id and len(norm_tok) > 2:
            filtered_tokens.append(norm_tok)

    # 6. Stemming (diterapkan pada token unik per dokumen agar jauh lebih cepat & konsisten)
    stem_cache = {}
    stemmed_tokens = []
    for tok in filtered_tokens:
        if tok not in stem_cache:
            stem_cache[tok] = stemmer.stem(tok)
        stemmed_tokens.append(stem_cache[tok])

    return " ".join(stemmed_tokens)

# Uji coba pada 1 contoh
sample_raw = df_clean["full_text"].iloc[0][:250]
print("RAW   :", sample_raw)
print("CLEAN :", preprocess_text(sample_raw))"""
))

cells.append(nbf.v4.new_code_cell(
"""print("Memulai preprocessing pada seluruh dataset...")
# Gunakan cache stemming global agar proses 1.200 artikel berjalan sangat cepat
global_stem_cache = {}

def fast_preprocess(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\\S+|www\\S+", " ", text)
    text = re.sub(r"@\\w+|#\\w+", " ", text)
    text = re.sub(r"\\d+", " ", text)
    text = re.sub(r"[^\\w\\s]", " ", text)
    text = re.sub(r"\\s+", " ", text).strip().lower()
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

print("Preprocessing selesai!")
df_clean[["category", "title", "token_count_raw", "token_count_clean", "clean_text"]].head()"""
))

cells.append(nbf.v4.new_markdown_cell(
"""---
## Fase 4 & 5: Ekstraksi Fitur (TF-IDF), Statistik Ruang Fitur & Simpan Dataset Final"""
))

cells.append(nbf.v4.new_code_cell(
"""# Simpan Final Dataset
os.makedirs("../data/final", exist_ok=True)
FINAL_PATH = "../data/final/final_dataset.csv"
df_clean.to_csv(FINAL_PATH, index=False, encoding="utf-8-sig")
print(f"Dataset final tersimpan di: {FINAL_PATH} ({len(df_clean)} baris)")

# Split Data di Awal (80% Latih, 20% Uji, Stratified) untuk Mencegah Data Leakage
X_text = df_clean["clean_text"].fillna("")
y = df_clean["category"]
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text, y, test_size=0.2, random_state=42, stratify=y
)

# Ekstraksi Fitur TF-IDF (Fit HANYA pada Data Latih!)
vectorizer = TfidfVectorizer(
    max_features=5000,
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# Statistik Matriks TF-IDF (Data Latih: 960 dokumen)
n_docs, n_features = X_train.shape
total_elements = n_docs * n_features
nnz = X_train.nnz
zero_elements = total_elements - nnz
sparsity = (zero_elements / total_elements) * 100
density = (nnz / total_elements) * 100

print("\\n=== STATISTIK MATRIKS TF-IDF (DATA LATIH) ===")
print(f"Jumlah dokumen (baris)  : {n_docs}")
print(f"Jumlah fitur (kolom)    : {n_features} kata unik")
print(f"Total elemen matriks    : {total_elements:,}")
print(f"Elemen non-zero         : {nnz:,}")
print(f"Elemen zero             : {zero_elements:,}")
print(f"Sparsity                : {sparsity:.2f}%")
print(f"Density                 : {density:.2f}%")"""
))

cells.append(nbf.v4.new_code_cell(
"""# Analisis Top 10 Term TF-IDF per Kategori (pada Data Latih)
feature_names = np.array(vectorizer.get_feature_names_out())

print("=== TOP 10 KATA KUNCI (TF-IDF RATA-RATA TERTINGGI) PER KATEGORI ===")
for cat in sorted(y_train.unique()):
    mask = (y_train.values == cat)
    mean_tfidf = np.asarray(X_train[mask].mean(axis=0)).ravel()
    top_indices = mean_tfidf.argsort()[::-1][:10]
    top_terms = [(feature_names[i], round(mean_tfidf[i], 4)) for i in top_indices]
    print(f"\\nKategori [{cat.upper()}]:")
    for term, score in top_terms:
        print(f"  - {term:<18}: {score}")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""---
## Fase 6: Pelatihan & Evaluasi Model Klasifikasi (Multinomial Naive Bayes)"""
))

cells.append(nbf.v4.new_code_cell(
"""print(f"Data Latih : {X_train.shape[0]} dokumen")
print(f"Data Uji   : {X_test.shape[0]} dokumen")

# Pelatihan Multinomial Naive Bayes
model_nb = MultinomialNB(alpha=1.0)
model_nb.fit(X_train, y_train)

# Prediksi Data Uji
y_pred = model_nb.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\\nAkurasi Model Multinomial Naive Bayes: {acc * 100:.2f}%\\n")
print("=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))"""
))

cells.append(nbf.v4.new_code_cell(
"""# Visualisasi Confusion Matrix
labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)

plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix - Klasifikasi Berita Suara.com (Naive Bayes)")
plt.xlabel("Prediksi Model")
plt.ylabel("Label Aktual")
plt.tight_layout()
plt.show()"""
))

cells.append(nbf.v4.new_markdown_cell(
"""---
## Fase 7: Penyimpanan Model & Vectorizer untuk Aplikasi Streamlit"""
))

cells.append(nbf.v4.new_code_cell(
"""os.makedirs("../models", exist_ok=True)
joblib.dump(vectorizer, "../models/tfidf_vectorizer.pkl")
joblib.dump(model_nb, "../models/classifier_model.pkl")

print("Model dan Vectorizer berhasil disimpan ke folder ../models/!")

# Uji coba prediksi cepat pada berita baru
sample_news = "Timnas Indonesia berhasil lolos ke babak final setelah menang telak melawan Vietnam di stadion utama."
sample_clean = fast_preprocess(sample_news)
sample_vec = vectorizer.transform([sample_clean])
pred_cat = model_nb.predict(sample_vec)[0]
pred_proba = model_nb.predict_proba(sample_vec)[0]

print(f"\\nTeks Uji       : {sample_news}")
print(f"Hasil Prediksi : {pred_cat.upper()}")
for cls_name, prob in zip(model_nb.classes_, pred_proba):
    print(f"  Probabilitas {cls_name:<10}: {prob*100:.2f}%")"""
))

nb["cells"] = cells
os.makedirs("notebooks", exist_ok=True)
out_nb = "notebooks/01_klasifikasi_berita_suara.ipynb"
with open(out_nb, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook berhasil dibuat: {out_nb}")
