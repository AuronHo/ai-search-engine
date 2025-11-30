# ==============================================================================
# TAHAP 2: API SERVER - SMART AI SEARCH ENGINE (MULTI-SUGGESTION VERSION)
# ==============================================================================
# Fitur Update:
# - Multi-Category Suggestion: Jika user cari "Sepatu", AI akan menyarankan 
#   gabungan "Website", "Logo", DAN "Kasir" (bukan cuma satu).
# ==============================================================================

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util
import json
from fastapi import FastAPI
import uvicorn
import warnings
import os
import difflib 

warnings.filterwarnings('ignore')

print("⏳ Memulai server API...")

# ==============================================================================
# 1. LOAD ASET AI
# ==============================================================================

# A. Load Model SBERT
print("⏳ Memuat Model SBERT (ANN)...")
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Model SBERT siap.")

# B. Load Bobot
if os.path.exists('optimal_weights.json'):
    with open('optimal_weights.json', 'r') as f:
        optimal_weights = json.load(f)
else:
    optimal_weights = {'semantic': 1.0, 'price': 0.5, 'sales': 0.5}

# C. Load Database Jasa
DATABASE_FILE = 'dummy_services_1000.csv'
if os.path.exists(DATABASE_FILE):
    jasa_df = pd.read_csv(DATABASE_FILE)
    jasa_df['HargaMulai'] = pd.to_numeric(jasa_df['HargaMulai'], errors='coerce').fillna(0).astype(int)
    jasa_df['RatingRataRata'] = pd.to_numeric(jasa_df['RatingRataRata'], errors='coerce').fillna(0.0)
    jasa_df['JumlahProyekSelesai'] = pd.to_numeric(jasa_df['JumlahProyekSelesai'], errors='coerce').fillna(0).astype(int)
    print(f"✅ Database Jasa siap. Total {len(jasa_df)} layanan.")
else:
    print("❌ ERROR: File database tidak ditemukan!")
    jasa_df = pd.DataFrame(columns=["JasaID", "NamaJasa", "DeskripsiJasa", "HargaMulai", "RatingRataRata", "JumlahProyekSelesai"])

# D. LOAD KAMUS (Modular & Manual)
DICTIONARY_FILE = 'kamus_indo.txt'
PRIORITY_WORDS = set()
GENERAL_WORDS = set()

print(f"⏳ Memuat Kamus Kata Prioritas...")

# 1. Priority Words (Database + Manual Bisnis)
db_words = " ".join(jasa_df['NamaJasa'].astype(str).tolist()).lower().split()
PRIORITY_WORDS.update(db_words)

common_business_objects = """
sepatu baju kemeja celana jilbab gamis jaket kaos distro batik
kopi teh susu jus boba makanan minuman nasi mie ayam bakso soto
restoran kafe warung katering bakery roti kue
bengkel mobil motor servis cuci helm
laundry setrika
handphone hp laptop komputer tablet iphone samsung xiaomi
elektronik kamera printer
rumah kantor ruko properti
tas dompet jam kacamata aksesoris
obat apotek klinik dokter rumah sakit
sekolah kampus kursus les
salon spa barbershop potong rambut
travel wisata hotel penginapan tiket
fotografi videografi wedding event
logistik pengiriman ekspedisi
website aplikasi desain logo seo marketing kasir toko android ios flutter sistem software
"""
PRIORITY_WORDS.update(common_business_objects.split())

# 2. General Words (File Eksternal)
if os.path.exists(DICTIONARY_FILE):
    try:
        with open(DICTIONARY_FILE, 'r', encoding='utf-8') as f:
            external_words = set(line.strip().lower() for line in f if line.strip())
            GENERAL_WORDS.update(external_words)
        print(f"✅ Kamus siap! Priority: {len(PRIORITY_WORDS)}. General: {len(GENERAL_WORDS)}.")
    except Exception as e:
        print(f"⚠️ Gagal membaca file kamus: {e}")
else:
    print(f"⚠️ File kamus eksternal tidak ditemukan. Menggunakan Priority saja.")

# ==============================================================================
# 2. FUNGSI HELPER: CEK TYPO
# ==============================================================================
def get_typo_correction(user_query: str):
    query_words = user_query.lower().split()
    corrected_words = []
    found_typo = False
    
    for word in query_words:
        # Cek Priority Dulu (0.75 toleransi)
        priority_matches = difflib.get_close_matches(word, PRIORITY_WORDS, n=1, cutoff=0.75)
        
        if priority_matches:
            match = priority_matches[0]
            if match != word:
                found_typo = True
                corrected_words.append(match)
            else:
                corrected_words.append(word)
        else:
            # Cek General (0.8 toleransi)
            general_matches = difflib.get_close_matches(word, GENERAL_WORDS, n=1, cutoff=0.8)
            if general_matches and general_matches[0] != word:
                found_typo = True
                corrected_words.append(general_matches[0])
            else:
                corrected_words.append(word)
            
    if found_typo:
        return " ".join(corrected_words)
    return None

# ==============================================================================
# 3. FUNGSI UTAMA: INTELLIGENT SEARCH (CORE)
# ==============================================================================
def intelligent_search_api(query: str, df: pd.DataFrame, weights: dict):
    if df.empty: return pd.DataFrame()
    lower_query = query.lower()
    
    price_intent = 1 if any(k in lower_query for k in ['murah', 'terjangkau', 'budget', 'hemat']) else 0
    pop_intent = 1 if any(k in lower_query for k in ['populer', 'terbaik', 'top', 'laris']) else 0
    
    stopwords = ['jasa', 'buat', 'cari', 'yang', 'dan', 'di', 'untuk', 'bikin']
    keywords = [word for word in lower_query.split() if word not in stopwords]
    search_pattern = '|'.join(keywords)
    
    if not search_pattern.strip(): candidates_df = df.copy() 
    else: candidates_df = df[df['NamaJasa'].str.contains(search_pattern, case=False, regex=True) | df['DeskripsiJasa'].str.contains(search_pattern, case=False, regex=True)].copy()
    
    if candidates_df.empty: return pd.DataFrame()
    
    query_embedding = sbert_model.encode(query, convert_to_tensor=True)
    item_texts = (candidates_df['NamaJasa'] + ". " + candidates_df['DeskripsiJasa']).tolist()
    item_embeddings = sbert_model.encode(item_texts, convert_to_tensor=True)
    
    cosine_scores = util.pytorch_cos_sim(query_embedding, item_embeddings)
    candidates_df['SemanticScore'] = cosine_scores[0].cpu().numpy()
    candidates_df['PriceScore'] = 1 - (candidates_df['HargaMulai'] / (df['HargaMulai'].max() + 1))
    candidates_df['PopularityScore'] = candidates_df['JumlahProyekSelesai'] / (df['JumlahProyekSelesai'].max() + 1)

    w_sem, w_prc, w_sls = weights['semantic'], weights['price'], weights['sales']
    if price_intent: w_prc *= 2.5; w_sem *= 0.6 
    if pop_intent: w_sls *= 2.0; w_sem *= 0.7   
    
    candidates_df['FinalScore'] = (
        candidates_df['SemanticScore'] * w_sem +
        candidates_df['PriceScore'] * price_intent * w_prc +
        candidates_df['PopularityScore'] * pop_intent * w_sls
    )
    
    return candidates_df[candidates_df['SemanticScore'] > 0.15].sort_values(by='FinalScore', ascending=False)

# ==============================================================================
# 4. FUNGSI WRAPPER: SMART SUGGESTION (MULTI-CATEGORY LOGIC)
# ==============================================================================
def search_with_smart_suggestion(user_query: str, df: pd.DataFrame, weights: dict):
    # L.1: Cari Normal
    results = intelligent_search_api(user_query, df, weights)
    if not results.empty:
        return results, None

    print(f"⚠️ ZONK untuk '{user_query}'. Analisa mendalam...")
    
    processed_query = user_query 
    typo_message_part = ""

    # L.2: CEK TYPO
    corrected_query = get_typo_correction(user_query)
    if corrected_query:
        print(f"💡 Typo Detect: '{user_query}' -> '{corrected_query}'")
        processed_query = corrected_query 
        typo_message_part = f"Apakah maksud Anda **'{corrected_query}'**? "
        
        # Cek langsung kata hasil koreksi (siapa tau ada jasa namanya itu)
        direct_results = intelligent_search_api(processed_query, df, weights)
        if not direct_results.empty:
            return direct_results, f"Kami tidak menemukan '{user_query}'. {typo_message_part}Berikut hasilnya:"

    # L.3: SMART SUGGESTION (GABUNGAN BEBERAPA KATEGORI)
    # ---------------------------------------------------------
    # Logika Baru: Ambil Top 3 Kategori, bukan cuma 1
    # ---------------------------------------------------------
    possible_services = [
        "Jasa Website untuk", "Aplikasi Mobile untuk", 
        "Desain Logo untuk", "Sistem Kasir untuk", "Iklan Digital untuk"
    ]
    
    # List untuk menyimpan semua kandidat template yang relevan
    scored_templates = []

    # Sampling data untuk perbandingan cepat
    sample_df = df.sample(min(len(df), 50))
    all_items_text = (sample_df['NamaJasa'] + ". " + sample_df['DeskripsiJasa']).tolist()
    all_items_emb = sbert_model.encode(all_items_text, convert_to_tensor=True)

    for template in possible_services:
        synthetic_query = f"{template} {processed_query}"
        syn_emb = sbert_model.encode(synthetic_query, convert_to_tensor=True)
        
        # Hitung skor kemiripan
        max_relevance = np.max(util.pytorch_cos_sim(syn_emb, all_items_emb)[0].cpu().numpy())
        
        # Jika cukup relevan (> 0.35), masukkan ke daftar kandidat
        if max_relevance > 0.35:
            scored_templates.append({
                'score': max_relevance,
                'query': synthetic_query,
                'category': template.replace(" untuk", "") # Ambil nama kategori bersih
            })

    # Urutkan berdasarkan skor tertinggi
    scored_templates.sort(key=lambda x: x['score'], reverse=True)

    # AMBIL TOP 3 KATEGORI TERBAIK (Agar variatif)
    top_picks = scored_templates[:3]

    if top_picks:
        combined_results = pd.DataFrame()
        suggested_names = []

        for pick in top_picks:
            # Cari hasil untuk kategori ini
            res = intelligent_search_api(pick['query'], df, weights)
            if not res.empty:
                # Ambil 5 hasil teratas per kategori agar seimbang
                combined_results = pd.concat([combined_results, res.head(5)])
                suggested_names.append(pick['category'])
        
        if not combined_results.empty:
            # Hapus duplikat (jika ada jasa yang muncul di 2 kategori)
            combined_results = combined_results.drop_duplicates(subset=['JasaID'])
            
            # Buat kalimat saran yang natural
            # Contoh: "Website, Aplikasi, atau Logo"
            if len(suggested_names) > 1:
                categories_str = ", ".join(suggested_names[:-1]) + " atau " + suggested_names[-1]
            else:
                categories_str = suggested_names[0]

            if typo_message_part:
                final_message = f"{typo_message_part}Berikut layanan **{categories_str}** untuk {corrected_query} yang relevan:"
            else:
                final_message = f"Tidak ditemukan hasil persis. Apakah maksud Anda layanan **{categories_str} untuk {user_query}**?"
            
            return combined_results, final_message
    
    return pd.DataFrame(), "Maaf, kami tidak menemukan layanan yang relevan."

# ==============================================================================
# 5. API ENDPOINT
# ==============================================================================
app = FastAPI()

@app.get("/search")
async def handle_search(query: str):
    print(f"📩 Request: {query}")
    results_df, message = search_with_smart_suggestion(query, jasa_df, optimal_weights)
    
    if results_df.empty: results_json = []
    else: results_json = results_df.head(20).to_dict(orient='records')
    
    return {"results": results_json, "message": message}

if __name__ == "__main__":
    uvicorn.run("tahap_2_api_server:app", host="0.0.0.0", port=8000, reload=True)