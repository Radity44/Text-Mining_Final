import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.preprocessing import preprocess_stepwise, preprocess_text
from utils.model_loader import load_model, load_dataset, get_all_model_results, get_tfidf_matrix

# ─────────────────────────────────────────────
# KONFIGURASI HALAMAN & CSS GLOBAL
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Klasifikasi Berita | Text Mining",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

SOFT_PALETTE = ["#4F7CAC", "#68B0AB", "#8FC0A9", "#C8D5B9", "#A8C5DA", "#B8A9C9"]
CAT_COLORS = {
    "olahraga":  "#68B0AB",
    "politik":   "#4F7CAC",
    "ekonomi":   "#C9A96E",
    "kesehatan": "#8FC0A9",
}

st.markdown("""
<style>
/* ── Font & Base ── */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Sembunyikan sidebar sepenuhnya ── */
[data-testid="stSidebar"] { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }

/* ── Top navbar container ── */
.topnav {
    background-color: #2C3A4A;
    padding: 0 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0;
    position: sticky;
    top: 0;
    z-index: 999;
    border-bottom: 1px solid #3A4A5C;
    flex-wrap: wrap;
}
.topnav-brand {
    font-size: 0.9rem;
    font-weight: 600;
    color: #E2EAF4;
    padding: 14px 0;
    white-space: nowrap;
    margin-right: 2rem;
}
.topnav-links {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 2px;
}
.topnav-links a {
    color: #A8BBCF;
    text-decoration: none;
    font-size: 0.82rem;
    padding: 10px 14px;
    border-radius: 0;
    white-space: nowrap;
    cursor: pointer;
    transition: color 0.15s, background 0.15s;
    border-bottom: 2px solid transparent;
    display: inline-block;
}
.topnav-links a:hover { color: #E2EAF4; background: rgba(255,255,255,0.05); }
.topnav-links a.active {
    color: #FFFFFF;
    border-bottom: 2px solid #7EB8C9;
    font-weight: 500;
}

/* ── Main bg ── */
.main .block-container {
    background-color: #F8FAFC;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* ── Kartu metrik ── */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 1rem 1.2rem;
}
[data-testid="stMetricLabel"] { color: #64748B !important; font-size: 0.8rem; }
[data-testid="stMetricValue"] { color: #1E293B !important; font-size: 1.5rem; font-weight: 600; }

/* ── Judul halaman ── */
h1 { color: #1E293B !important; font-weight: 700; font-size: 1.6rem !important; border-bottom: 2px solid #E2E8F0; padding-bottom: 0.6rem; }
h2 { color: #334155 !important; font-weight: 600; font-size: 1.1rem !important; }
h3 { color: #475569 !important; font-weight: 500; font-size: 0.95rem !important; }

/* ── Tabel bawaan ── */
table { border-collapse: collapse; width: 100%; }
th { background-color: #F1F5F9; color: #334155; font-weight: 600; padding: 0.5rem 0.75rem; font-size: 0.82rem; }
td { padding: 0.45rem 0.75rem; font-size: 0.82rem; color: #475569; border-bottom: 1px solid #E2E8F0; }

/* ── Expander ── */
.streamlit-expanderHeader { font-size: 0.85rem; color: #475569 !important; }

/* ── Info / success / warning box ── */
.stAlert { border-radius: 8px; }

/* ── Scrollbar tipis ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFFFF",
    font=dict(family="Inter", size=12, color="#475569"),
    margin=dict(l=20, r=20, t=40, b=20),
)

# ─────────────────────────────────────────────
# NAVIGASI TOP BAR
# ─────────────────────────────────────────────
PAGES = ["Home", "Dataset", "Hasil Preprocessing", "TF-IDF Statistics",
         "Perbandingan Model", "Confusion Matrix", "Prediksi Berita"]

if "page" not in st.session_state:
    st.session_state.page = "Home"

def set_page(p):
    st.session_state.page = p

# Render top navbar
active = st.session_state.page
nav_links = ""
for p in PAGES:
    cls = "active" if p == active else ""
    nav_links += f'<a class="{cls}" href="?nav={p}" target="_self">{p}</a>'

st.markdown(f"""
<div class="topnav">
    <span class="topnav-brand">Text Mining</span>
    <div class="topnav-links">{nav_links}</div>
</div>
""", unsafe_allow_html=True)

# Tangkap parameter URL untuk navigasi
query_params = st.query_params
if "nav" in query_params:
    nav_val = query_params["nav"]
    if nav_val in PAGES:
        st.session_state.page = nav_val

page = st.session_state.page


# ─────────────────────────────────────────────
# HALAMAN 1 — HOME
# ─────────────────────────────────────────────
if page == "Home":
    st.title("Klasifikasi Dokumen Berita Berbahasa Indonesia")
    st.markdown(
        "Implementasi TF-IDF dan Multinomial Naive Bayes "
        "berbasis portal berita **Suara.com**"
    )

    with st.container():
        st.markdown("""
        <div style='background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:1.2rem 1.5rem;margin-bottom:1.2rem'>
        <table style='border:none;width:auto'>
        <tr><td style='border:none;padding:3px 0;font-size:0.82rem;color:#64748B;font-weight:600;white-space:nowrap;vertical-align:top'>Nama</td>
            <td style='border:none;padding:3px 8px;font-size:0.82rem;color:#64748B;vertical-align:top'>:</td>
            <td style='border:none;padding:3px 0;font-size:0.82rem;color:#334155'>Raditya Fansa Nabiha</td></tr>
        <tr><td style='border:none;padding:3px 0;font-size:0.82rem;color:#64748B;font-weight:600;white-space:nowrap;vertical-align:top'>NIM</td>
            <td style='border:none;padding:3px 8px;font-size:0.82rem;color:#64748B;vertical-align:top'>:</td>
            <td style='border:none;padding:3px 0;font-size:0.82rem;color:#334155'>242410102073</td></tr>
        <tr><td style='border:none;padding:3px 0;font-size:0.82rem;color:#64748B;font-weight:600;white-space:nowrap;vertical-align:top'>Program Studi</td>
            <td style='border:none;padding:3px 8px;font-size:0.82rem;color:#64748B;vertical-align:top'>:</td>
            <td style='border:none;padding:3px 0;font-size:0.82rem;color:#334155'>Teknologi Informasi</td></tr>
        <tr><td style='border:none;padding:3px 0;font-size:0.82rem;color:#64748B;font-weight:600;white-space:nowrap;vertical-align:top'>Mata Kuliah</td>
            <td style='border:none;padding:3px 8px;font-size:0.82rem;color:#64748B;vertical-align:top'>:</td>
            <td style='border:none;padding:3px 0;font-size:0.82rem;color:#334155'>Text Mining (KTU1057) — Fakultas Ilmu Komputer, Universitas Jember</td></tr>
        </table>
        </div>
        """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Artikel", "1.200")
    c2.metric("Kategori", "4 Domain")
    c3.metric("Akurasi Model", "95.00%")
    c4.metric("Vocabulary TF-IDF", "5.000 Kata")

    st.markdown("### Alur Pipeline")
    steps_df = pd.DataFrame({
        "Tahap": ["1. Scraping", "2. Data Cleaning", "3. Preprocessing",
                  "4. TF-IDF", "5. Naive Bayes", "6. Evaluasi", "7. Prediksi"],
        "Deskripsi": [
            "Web scraping 1.200 artikel dari Suara.com (4 kategori, ~300 tiap kategori)",
            "Hapus duplikat & artikel dengan konten terlalu pendek",
            "Cleaning → Case Folding → Tokenizing → Stopword → Stemming (Sastrawi)",
            "Pembentukan ruang fitur (5.000 kata) & pembobotan term",
            "Pelatihan Multinomial Naive Bayes pada 80% data latih",
            "Accuracy, Precision, Recall, F1-Score pada 20% data uji",
            "Prediksi kategori artikel baru secara real-time",
        ]
    })
    st.dataframe(steps_df, use_container_width=True, hide_index=True)

    st.markdown("### Kategori Klasifikasi")
    cats = pd.DataFrame({
        "Kategori": ["Olahraga", "Politik", "Ekonomi", "Kesehatan"],
        "Jumlah Artikel": [300, 300, 300, 300],
        "Sumber Rubrik": [
            "suara.com/indeks/terkini/sport",
            "suara.com/tag/politik",
            "suara.com/indeks/terkini/bisnis",
            "suara.com/indeks/terkini/health",
        ],
    })
    st.dataframe(cats, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────
# HALAMAN 2 — DATASET
# ─────────────────────────────────────────────
elif page == "Dataset":
    st.title("Informasi Dataset")
    df = load_dataset()

    dist = df["category"].value_counts().reset_index()
    dist.columns = ["Kategori", "Jumlah"]
    dist["Persentase (%)"] = (dist["Jumlah"] / dist["Jumlah"].sum() * 100).round(2)

    col_chart, col_pie = st.columns(2)
    with col_chart:
        fig_bar = px.bar(
            dist, x="Kategori", y="Jumlah",
            color="Kategori",
            color_discrete_sequence=SOFT_PALETTE,
            text="Jumlah",
            title="Distribusi Jumlah Artikel per Kategori",
        )
        fig_bar.update_layout(**PLOTLY_LAYOUT, showlegend=False)
        fig_bar.update_traces(textposition="outside", marker_line_width=0)
        st.plotly_chart(fig_bar, use_container_width=True)
    with col_pie:
        fig_pie = px.pie(
            dist, names="Kategori", values="Jumlah",
            color="Kategori",
            color_discrete_sequence=SOFT_PALETTE,
            title="Proporsi Dataset",
            hole=0.4,
        )
        fig_pie.update_layout(**PLOTLY_LAYOUT)
        fig_pie.update_traces(textinfo="percent+label")
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("### Ringkasan Distribusi")
    st.dataframe(dist, use_container_width=True, hide_index=True)

    st.markdown("### Eksplorasi Data")
    sel_cat = st.selectbox("Pilih kategori", ["Semua"] + sorted(df["category"].unique().tolist()))
    df_view = df if sel_cat == "Semua" else df[df["category"] == sel_cat]
    cols_view = [c for c in ["category", "title", "date", "time", "summary", "url"] if c in df_view.columns]
    st.dataframe(df_view[cols_view].head(20), use_container_width=True, hide_index=True)
    st.caption(f"Menampilkan {min(20, len(df_view))} dari {len(df_view)} artikel")

    csv_data = df_view.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Unduh Data (CSV)",
        data=csv_data,
        file_name=f"dataset_{sel_cat.lower()}.csv",
        mime="text/csv",
    )


# ─────────────────────────────────────────────
# HALAMAN 3 — HASIL PREPROCESSING
# ─────────────────────────────────────────────
elif page == "Hasil Preprocessing":
    st.title("Tahapan Text Preprocessing")

    st.markdown("### Demo Interaktif Pipeline")
    sample_input = st.text_area(
        "Masukkan teks untuk melihat perubahan di setiap tahap:",
        value="Timnas Indonesia berhasil lolos ke babak final dengan skor 3-1. "
              "Pelatih @shin_tae yong mengatakan bahwa pemain sudah bekerja keras!! #IndonesiaBisa",
        height=100,
    )
    if st.button("Proses"):
        result = preprocess_stepwise(sample_input)
        label_map = [
            ("1_cleaning",    "Tahap 1 — Cleaning (Regex)", "Hapus URL, mention, hashtag, angka, tanda baca"),
            ("2_casefolding", "Tahap 2 — Case Folding",     "Semua huruf diubah menjadi huruf kecil"),
            ("3_tokenizing",  "Tahap 3 — Tokenizing",       "Kalimat dipecah menjadi daftar token kata"),
            ("4_normalisasi", "Tahap 4 — Normalisasi Slang","Kata tidak baku diubah ke bentuk baku"),
            ("5_stopword",    "Tahap 5 — Stopword Removal", "Kata umum tidak informatif dihapus"),
            ("6_stemming",    "Tahap 6 — Stemming (Sastrawi)", "Kata berimbuhan diubah ke kata dasar"),
        ]
        for key, label, desc in label_map:
            with st.expander(label):
                st.caption(desc)
                val = result.get(key, "")
                if isinstance(val, list):
                    st.code(str(val), language="python")
                else:
                    st.code(val, language="text")
        st.success(f"Hasil akhir clean_text:  {result.get('clean_text', '')}")

    st.markdown("---")
    st.markdown("### Statistik Preprocessing Dataset (1.200 Artikel)")

    df = load_dataset()
    if "token_count_raw" in df.columns and "token_count_clean" in df.columns:
        stats = df.groupby("category").agg(
            Rata_Token_Mentah=("token_count_raw", "mean"),
            Rata_Token_Bersih=("token_count_clean", "mean"),
        ).round(1).reset_index()
        stats.columns = ["Kategori", "Rata-rata Token Mentah", "Rata-rata Token Bersih"]

        fig_tok = go.Figure()
        fig_tok.add_trace(go.Bar(
            name="Token Mentah",
            x=stats["Kategori"], y=stats["Rata-rata Token Mentah"],
            marker_color="#A8C5DA", marker_line_width=0,
        ))
        fig_tok.add_trace(go.Bar(
            name="Token Bersih",
            x=stats["Kategori"], y=stats["Rata-rata Token Bersih"],
            marker_color="#68B0AB", marker_line_width=0,
        ))
        fig_tok.update_layout(
            **PLOTLY_LAYOUT,
            barmode="group",
            title="Rata-rata Jumlah Token Sebelum vs Sesudah Preprocessing per Kategori",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_tok, use_container_width=True)
        st.dataframe(stats, use_container_width=True, hide_index=True)
    else:
        st.info("Kolom token_count tidak tersedia di dataset final.")

    st.markdown("### Contoh Hasil Preprocessing (10 Baris Acak)")
    cols_p = [c for c in ["category", "title", "token_count_raw", "token_count_clean", "clean_text"] if c in df.columns]
    st.dataframe(df[cols_p].sample(10, random_state=1), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────
# HALAMAN 4 — TF-IDF STATISTICS
# ─────────────────────────────────────────────
elif page == "TF-IDF Statistics":
    st.title("Statistik TF-IDF dan Ruang Fitur")

    X, y, vectorizer = get_tfidf_matrix()
    n_docs, n_feat = X.shape
    total = n_docs * n_feat
    nnz = X.nnz
    zero = total - nnz
    sparsity = zero / total * 100
    density = nnz / total * 100

    stats_data = {
        "Metrik": [
            "Jumlah Dokumen (Baris)",
            "Jumlah Fitur / Vocabulary (Kolom)",
            "Total Elemen Matriks",
            "Elemen Non-Zero",
            "Elemen Zero",
            "Sparsity (%)",
            "Density (%)",
        ],
        "Nilai": [
            f"{n_docs:,}",
            f"{n_feat:,} kata unik",
            f"{total:,}",
            f"{nnz:,}",
            f"{zero:,}",
            f"{sparsity:.2f}%",
            f"{density:.2f}%",
        ],
    }
    col_tbl, col_sparsity = st.columns([1, 1])
    with col_tbl:
        st.markdown("### Statistik Matriks")
        st.table(pd.DataFrame(stats_data))
    with col_sparsity:
        fig_sp = go.Figure(go.Pie(
            labels=["Non-Zero", "Zero (Sparse)"],
            values=[nnz, zero],
            hole=0.5,
            marker=dict(colors=["#68B0AB", "#E2E8F0"]),
            textinfo="percent+label",
        ))
        fig_sp.update_layout(**PLOTLY_LAYOUT, title="Komposisi Matriks TF-IDF (Sparsity vs Density)")
        st.plotly_chart(fig_sp, use_container_width=True)

    st.markdown("---")
    st.markdown("### Top 10 Kata per Kategori (Rata-rata TF-IDF Tertinggi)")
    feature_names = np.array(vectorizer.get_feature_names_out())
    df = load_dataset()
    X_full, _, _ = get_tfidf_matrix()

    tabs = st.tabs([k.capitalize() for k in sorted(df["category"].unique())])
    for tab, cat in zip(tabs, sorted(df["category"].unique())):
        with tab:
            idx = df[df["category"] == cat].index
            mean_tfidf = np.asarray(X_full[idx].mean(axis=0)).ravel()
            top_idx = mean_tfidf.argsort()[::-1][:15]
            top_df = pd.DataFrame({
                "Kata": feature_names[top_idx],
                "Rata-rata TF-IDF": mean_tfidf[top_idx].round(4),
            })
            fig_top = px.bar(
                top_df.sort_values("Rata-rata TF-IDF"),
                x="Rata-rata TF-IDF", y="Kata",
                orientation="h",
                color="Rata-rata TF-IDF",
                color_continuous_scale=["#E2E8F0", "#4F7CAC"],
                title=f"Top 15 Kata Kunci — {cat.capitalize()}",
            )
            fig_top.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
            st.plotly_chart(fig_top, use_container_width=True)
            st.dataframe(top_df, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────
# HALAMAN 5 — PERBANDINGAN MODEL
# ─────────────────────────────────────────────
elif page == "Perbandingan Model":
    st.title("Perbandingan Model Klasifikasi")
    st.info("Membandingkan Multinomial Naive Bayes dengan Linear SVM dan Logistic Regression pada data uji yang sama (240 artikel, 80:20 split stratified).")

    with st.spinner("Menghitung hasil semua model..."):
        results, labels = get_all_model_results()

    comp_rows = []
    for model_name, res in results.items():
        comp_rows.append({
            "Model": model_name,
            "Accuracy (%)": round(res["accuracy"] * 100, 2),
            "Precision (Macro)": round(res["precision"], 4),
            "Recall (Macro)": round(res["recall"], 4),
            "F1-Score (Macro)": round(res["f1"], 4),
        })
    comp_df = pd.DataFrame(comp_rows)

    best_idx = comp_df["F1-Score (Macro)"].idxmax()
    st.markdown("### Tabel Perbandingan Metrik")
    st.dataframe(
        comp_df.style.highlight_max(axis=0, subset=["Accuracy (%)", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"], color="#C8E6C9"),
        use_container_width=True, hide_index=True,
    )
    st.caption(f"Model terbaik berdasarkan F1-Score Macro: **{comp_df.loc[best_idx, 'Model']}** ({comp_df.loc[best_idx, 'F1-Score (Macro)']:.4f})")

    st.markdown("### Visualisasi Perbandingan")
    metrics_to_plot = ["Accuracy (%)", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"]
    comp_melt = comp_df.melt(id_vars="Model", value_vars=metrics_to_plot, var_name="Metrik", value_name="Nilai")

    fig_comp = px.bar(
        comp_melt, x="Metrik", y="Nilai", color="Model",
        barmode="group",
        color_discrete_sequence=SOFT_PALETTE,
        title="Perbandingan Metrik Evaluasi Antar Model",
    )
    fig_comp.update_layout(**PLOTLY_LAYOUT)
    st.plotly_chart(fig_comp, use_container_width=True)

    st.markdown("### Classification Report per Model")
    sel_model = st.selectbox("Pilih model", list(results.keys()))
    report_df = pd.DataFrame(results[sel_model]["report"]).T.round(4)
    st.dataframe(report_df, use_container_width=True)


# ─────────────────────────────────────────────
# HALAMAN 6 — CONFUSION MATRIX
# ─────────────────────────────────────────────
elif page == "Confusion Matrix":
    st.title("Confusion Matrix")

    with st.spinner("Memuat hasil model..."):
        results, labels = get_all_model_results()

    sel_model = st.selectbox("Pilih model", list(results.keys()))
    cm = results[sel_model]["confusion_matrix"]

    fig_cm = go.Figure(go.Heatmap(
        z=cm,
        x=[l.capitalize() for l in labels],
        y=[l.capitalize() for l in labels],
        text=cm,
        texttemplate="%{text}",
        colorscale=[[0, "#F8FAFC"], [1, "#4F7CAC"]],
        showscale=True,
        hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
    ))
    fig_cm.update_layout(
        **PLOTLY_LAYOUT,
        title=f"Confusion Matrix — {sel_model}",
        xaxis=dict(title="Prediksi Model", tickfont=dict(size=12)),
        yaxis=dict(title="Label Aktual", tickfont=dict(size=12), autorange="reversed"),
        height=460,
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("### Interpretasi")
    total_test = cm.sum()
    correct = np.diag(cm).sum()
    incorrect = total_test - correct
    max_err_val = 0
    max_err_desc = ""
    for i, row_lbl in enumerate(labels):
        for j, col_lbl in enumerate(labels):
            if i != j and cm[i][j] > max_err_val:
                max_err_val = cm[i][j]
                max_err_desc = f"Artikel **{row_lbl.capitalize()}** terprediksi sebagai **{col_lbl.capitalize()}** ({max_err_val}x)"

    col_i1, col_i2, col_i3 = st.columns(3)
    col_i1.metric("Prediksi Benar", f"{correct} artikel")
    col_i2.metric("Prediksi Salah", f"{incorrect} artikel")
    col_i3.metric("Akurasi", f"{results[sel_model]['accuracy']*100:.2f}%")

    if max_err_desc:
        st.warning(f"Kesalahan prediksi terbanyak: {max_err_desc}")

    st.markdown("### Detail Confusion Matrix (Tabel)")
    cm_df = pd.DataFrame(cm, index=[l.capitalize() for l in labels], columns=[l.capitalize() for l in labels])
    st.dataframe(cm_df, use_container_width=True)


# ─────────────────────────────────────────────
# HALAMAN 7 — PREDIKSI BERITA
# ─────────────────────────────────────────────
elif page == "Prediksi Berita":
    st.title("Prediksi Kategori Berita")
    st.markdown("Masukkan teks berita (judul dan isi) untuk mengklasifikasikan ke salah satu dari empat kategori secara otomatis.")

    input_text = st.text_area(
        "Teks Berita",
        placeholder="Contoh: Timnas Indonesia berhasil meraih medali emas di SEA Games 2026 setelah menang telak atas Vietnam...",
        height=160,
    )

    col_btn, _ = st.columns([1, 5])
    predict_clicked = col_btn.button("Prediksi", type="primary", use_container_width=True)

    if predict_clicked:
        if not input_text.strip():
            st.warning("Masukkan teks berita terlebih dahulu.")
        else:
            vectorizer, model = load_model()
            clean = preprocess_text(input_text)
            vec = vectorizer.transform([clean])
            pred = model.predict(vec)[0]
            proba = model.predict_proba(vec)[0]
            class_labels = model.classes_

            st.markdown("---")
            col_res, col_conf = st.columns([1, 2])
            with col_res:
                st.markdown(f"""
                <div style='background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;
                            padding:1.5rem;text-align:center'>
                    <p style='margin:0;font-size:0.78rem;color:#64748B;text-transform:uppercase;letter-spacing:.05em'>Kategori Terdeteksi</p>
                    <p style='margin:0.3rem 0 0;font-size:1.8rem;font-weight:700;color:#1E293B'>{pred.upper()}</p>
                    <p style='margin:0.2rem 0 0;font-size:0.95rem;color:#4F7CAC;font-weight:600'>{max(proba)*100:.1f}% keyakinan</p>
                </div>
                """, unsafe_allow_html=True)

            with col_conf:
                prob_df = pd.DataFrame({
                    "Kategori": [l.capitalize() for l in class_labels],
                    "Probabilitas (%)": [round(p * 100, 2) for p in proba],
                }).sort_values("Probabilitas (%)", ascending=True)

                fig_prob = px.bar(
                    prob_df, x="Probabilitas (%)", y="Kategori",
                    orientation="h",
                    color="Probabilitas (%)",
                    color_continuous_scale=["#E2E8F0", "#4F7CAC"],
                    text="Probabilitas (%)",
                    title="Distribusi Probabilitas Kelas",
                )
                fig_prob.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False, height=250)
                fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                st.plotly_chart(fig_prob, use_container_width=True)

            with st.expander("Detail tahapan preprocessing pada teks ini"):
                steps = preprocess_stepwise(input_text)
                step_labels = [
                    ("1_cleaning",    "Cleaning"),
                    ("2_casefolding", "Case Folding"),
                    ("3_tokenizing",  "Tokenizing"),
                    ("4_normalisasi", "Normalisasi Slang"),
                    ("5_stopword",    "Stopword Removal"),
                    ("6_stemming",    "Stemming (Sastrawi)"),
                ]
                for key, label in step_labels:
                    st.markdown(f"**{label}**")
                    val = steps.get(key, "")
                    st.code(str(val) if isinstance(val, list) else val, language="text")
                st.markdown(f"**Hasil Akhir (clean_text)**")
                st.code(steps.get("clean_text", ""), language="text")

            st.caption(
                "Prediksi dihasilkan oleh Multinomial Naive Bayes yang dilatih "
                "pada 1.200 artikel Suara.com dengan fitur TF-IDF (5.000 kata)."
            )


# ── Footer ──
st.markdown("""
<div style='margin-top:3rem;padding:1rem 0;border-top:1px solid #E2E8F0;
            text-align:center;font-size:0.75rem;color:#94A3B8'>
    KTU1057 Text Mining &nbsp;·&nbsp; Fakultas Ilmu Komputer, Universitas Jember
</div>
""", unsafe_allow_html=True)
