import os
import re
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from bs4 import BeautifulSoup
import pandas as pd

CATEGORIES = {
    "olahraga": "https://www.suara.com/indeks/terkini/sport",
    "politik": "https://www.suara.com/tag/politik",
    "ekonomi": "https://www.suara.com/indeks/terkini/bisnis",
    "kesehatan": "https://www.suara.com/indeks/terkini/health",
}

TARGET_PER_CATEGORY = 300
BUFFER_CANDIDATES = 480
MAX_PAGES = 35

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
}

NOISE_PREFIXES = (
    "baca juga",
    "lihat juga",
    "advertisement",
    "suara.com -",
    "suara.com-",
    "simak juga",
    "artikel lainnya",
    "kontributor:",
    "editor:",
)


def parse_date_time(span_text: str):
    """Memisahkan teks '| Minggu, 29 November 2026 | 21:56 WIB' menjadi date dan time."""
    if not span_text:
        return "", ""
    parts = [p.strip() for p in span_text.split("|") if p.strip()]
    date_str = ""
    time_str = ""
    for part in parts:
        if "WIB" in part or re.search(r"\d{2}:\d{2}", part):
            time_str = part
        elif re.search(r"\d{4}", part):
            # Hapus nama hari di depan jika ada, atau biarkan utuh (misal: "Minggu, 29 November 2026")
            date_str = part
    return date_str, time_str


def collect_article_links(category: str, base_url: str, target_count: int = BUFFER_CANDIDATES):
    """Mengumpulkan daftar URL artikel, judul, tanggal, dan jam dari halaman indeks Suara.com."""
    session = requests.Session()
    session.headers.update(HEADERS)

    seen_urls = set()
    candidates = []

    for page in range(1, MAX_PAGES + 1):
        if len(candidates) >= target_count:
            break
        url = f"{base_url}?page={page}"
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code != 200:
                print(f"[{category}] Page {page} HTTP {resp.status_code}, stop.")
                break

            soup = BeautifulSoup(resp.text, "html.parser")
            cards = soup.find_all("div", class_="article-kanal-info")
            if not cards:
                print(f"[{category}] Page {page}: tidak ada kartu berita, stop.")
                break

            added_in_page = 0
            for card in cards:
                a_tag = card.find("h3").find("a", href=True) if card.find("h3") else None
                if not a_tag:
                    continue
                href = a_tag["href"].strip()
                if not href.startswith("http") or href in seen_urls:
                    continue
                # Pastikan ini URL artikel (mengandung pola tanggal /YYYY/MM/DD/)
                if not re.search(r"/\d{4}/\d{2}/\d{2}/", href):
                    continue

                seen_urls.add(href)
                title = a_tag.get_text(strip=True)

                span_tag = card.find("h4").find("span") if card.find("h4") else None
                span_text = span_tag.get_text(strip=True) if span_tag else ""
                date_str, time_str = parse_date_time(span_text)

                candidates.append({
                    "url": href,
                    "title": title,
                    "date": date_str,
                    "time": time_str,
                    "category": category,
                })
                added_in_page += 1
                if len(candidates) >= target_count:
                    break

            print(f"[{category}] Page {page}: +{added_in_page} artikel (total kandidat: {len(candidates)})")
            time.sleep(random.uniform(0.3, 0.7))
        except Exception as e:
            print(f"[{category}] Page {page} error: {e}")
            continue

    return candidates


def fetch_article_detail(item: dict):
    """Mengambil summary dan content lengkap dari halaman detail artikel Suara.com."""
    url = item["url"]
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            return None

        soup = BeautifulSoup(resp.text, "html.parser")

        # Judul dari <h1> jika tersedia (lebih akurat)
        h1 = soup.find("h1")
        title = h1.get_text(strip=True) if h1 and h1.get_text(strip=True) else item["title"]

        # Summary dari meta description
        meta_desc = (
            soup.find("meta", attrs={"name": "description"})
            or soup.find("meta", property="og:description")
        )
        summary = meta_desc["content"].strip() if meta_desc and meta_desc.get("content") else ""

        # Fallback date/time jika kosong di index
        date_str = item["date"]
        time_str = item["time"]

        # Konten artikel
        article_tag = (
            soup.find("article")
            or soup.find("div", class_="content-article")
            or soup.find("div", class_="detail-content")
        )
        paragraphs = []
        if article_tag:
            for p in article_tag.find_all("p"):
                text = p.get_text(" ", strip=True)
                if not text or len(text) < 20:
                    continue
                lower_t = text.lower()
                if any(lower_t.startswith(prefix) for prefix in NOISE_PREFIXES):
                    continue
                paragraphs.append(text)

        content = " ".join(paragraphs).strip()
        if len(content) < 100:
            return None

        full_text = f"{title} {summary} {content}".strip()

        return {
            "url": url,
            "title": title,
            "date": date_str,
            "time": time_str,
            "summary": summary,
            "content": content,
            "category": item["category"],
            "full_text": full_text,
        }
    except Exception:
        return None


def scrape_category(category: str, base_url: str):
    """Menjalankan scraping penuh untuk 1 kategori hingga mencapai TARGET_PER_CATEGORY."""
    cp_path = f"data/raw/checkpoint_{category}.csv"
    if os.path.exists(cp_path) and os.path.getsize(cp_path) > 100:
        try:
            df_cp = pd.read_csv(cp_path)
            if len(df_cp) >= TARGET_PER_CATEGORY:
                print(f"\n=== Skip {category.upper()}: sudah ada {len(df_cp)} artikel di {cp_path} ===")
                return df_cp.head(TARGET_PER_CATEGORY).to_dict(orient="records")
        except Exception:
            pass

    print(f"\n=== Mulai Scraping Kategori: {category.upper()} ===")
    candidates = collect_article_links(category, base_url, BUFFER_CANDIDATES)
    print(f"[{category}] Mengambil detail dari {len(candidates)} kandidat...")

    results = []
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(fetch_article_detail, item) for item in candidates]
        for idx, future in enumerate(as_completed(futures), 1):
            data = future.result()
            if data:
                results.append(data)
            if idx % 50 == 0:
                print(f"[{category}] Progress detail: {idx}/{len(candidates)} dicek, {len(results)} valid")
            if len(results) >= TARGET_PER_CATEGORY:
                break

    final_cat = results[:TARGET_PER_CATEGORY]
    print(f"=== Selesai {category.upper()}: {len(final_cat)} artikel terkumpul ===")

    # Simpan checkpoint per kategori
    os.makedirs("data/raw", exist_ok=True)
    pd.DataFrame(final_cat).to_csv(f"data/raw/checkpoint_{category}.csv", index=False, encoding="utf-8-sig")
    return final_cat


def main():
    all_articles = []
    for category, base_url in CATEGORIES.items():
        cat_articles = scrape_category(category, base_url)
        all_articles.extend(cat_articles)

    df = pd.DataFrame(all_articles)
    output_path = "data/raw/raw_dataset.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n[SELESAI] Total dataset tersimpan: {len(df)} artikel di {output_path}")
    print("\nDistribusi per kategori:")
    print(df["category"].value_counts())


if __name__ == "__main__":
    main()
