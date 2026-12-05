# Rancang Bangun Aplikasi Klasifikasi Dokumen Teks Berita Berbahasa Indonesia pada Portal Suara.com Menggunakan Algoritma Naive Bayes dan TF-IDF

**Disusun oleh:**  
* **Nama:** Raditya Fansa Nabiha  
* **NIM:** 242410102073  
* **Program Studi:** Teknologi Informasi — Fakultas Ilmu Komputer, Universitas Jember  
* **Mata Kuliah:** Text Mining (KTU1057 / KST1057)

---

## Ringkasan Proyek
Proyek ini mengimplementasikan sistem klasifikasi dokumen teks berita daring berbahasa Indonesia ke dalam **4 kategori** (**Olahraga**, **Politik**, **Ekonomi**, **Kesehatan**) menggunakan data hasil *web scraping* portal **Suara.com** (**1.200 artikel**, 300 artikel per kategori).

* **Ekstraksi Fitur:** `TfidfVectorizer` (`max_features=5000`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`)
* **Algoritma Utama:** `MultinomialNB` (`alpha=1.0`) — **Akurasi 95,00%** (Macro F1-Score **94,99%**) pada 240 data uji (80:20 *stratified split*)
* **Algoritma Pembanding:** `LinearSVC` & `LogisticRegression`
* **Antarmuka Web:** Streamlit + Plotly (7 halaman interaktif)

---

## Struktur Direktori
```text
├── app/
│   ├── app.py                  # Aplikasi utama Streamlit (7 halaman)
│   └── utils/
│       ├── preprocessing.py    # Pipeline preprocessing 6 tahap (Sastrawi + Regex)
│       └── model_loader.py     # Loader model, dataset, & evaluasi pembanding
├── data/
│   ├── raw/raw_dataset.csv     # 1.200 artikel mentah hasil scraping Suara.com
│   ├── clean/clean_dataset.csv # Dataset setelah cleaning & deduplikasi
│   └── final/final_dataset.csv # Dataset final dengan kolom clean_text
├── models/
│   ├── tfidf_vectorizer.pkl    # Vectorizer TF-IDF terserialisasi
│   └── classifier_model.pkl    # Model Multinomial Naive Bayes terserialisasi
├── notebooks/
│   └── 01_klasifikasi_berita_suara.ipynb
├── scripts/
│   ├── scrape_suara.py         # Skrip scraping portal Suara.com
│   └── run_pipeline.py         # Skrip pipeline preprocessing, TF-IDF, & training
└── requirements.txt
```

---

## Cara Menjalankan Aplikasi

1. **Instalasi dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app/app.py
   ```
3. Buka browser ke `http://localhost:8501`.
