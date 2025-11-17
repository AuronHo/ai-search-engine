# ==============================================================================
# TAHAP 2: API SERVER (UNTUK APLIKASI FLUTTER)
# ==============================================================================
# Versi ini berisi PERBAIKAN untuk masalah di mana 'SemanticScore'
# terlalu mendominasi 'PriceScore'.

import pandas as pd
from sentence_transformers import SentenceTransformer, util
import json
from fastapi import FastAPI
import uvicorn
import warnings
import os # Diperlukan untuk memeriksa file

warnings.filterwarnings('ignore')

# ==============================================================================
# ASET-ASET AI (DIMUAT SAAT SERVER STARTUP)
# ==============================================================================

print("⏳ Memulai server API...")

# 1. Memuat Model SBERT (Model Deep Learning yang besar)
print("⏳ Memuat Model SBERT (ANN)...")
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Model SBERT siap.")

# 2. Memuat "Model" GA (File 'resep' .json yang kecil)
WEIGHTS_FILE = 'optimal_weights.json'
if os.path.exists(WEIGHTS_FILE):
    with open(WEIGHTS_FILE, 'r') as f:
        optimal_weights = json.load(f)
    print(f"✅ 'Resep' Peringkat (Bobot GA) berhasil dimuat dari {WEIGHTS_FILE}")
else:
    print(f"⚠️ PERINGATAN: File '{WEIGHTS_FILE}' tidak ditemukan.")
    print("⚠️ Menggunakan bobot default. Jalankan tahap_1_training_ga.ipynb dulu!")
    optimal_weights = {'semantic': 1.0, 'price': 0.5, 'sales': 0.5}


# 3. KONEKSI DATABASE (Membaca 1.000 data dari CSV)
DATABASE_FILE = 'dummy_services_1000.csv'
print(f"⏳ Mencari database di {DATABASE_FILE}...")

if os.path.exists(DATABASE_FILE):
    jasa_df = pd.read_csv(DATABASE_FILE)
    jasa_df['HargaMulai'] = pd.to_numeric(jasa_df['HargaMulai'])
    jasa_df['RatingRataRata'] = pd.to_numeric(jasa_df['RatingRataRata'])
    jasa_df['JumlahProyekSelesai'] = pd.to_numeric(jasa_df['JumlahProyekSelesai'])
    print(f"✅ Database (Demo) siap. Total {len(jasa_df)} data dimuat.")
else:
    print(f"❌ ERROR: File '{DATABASE_FILE}' tidak ditemukan.")
    print("❌ Pastikan Anda menjalankan 'generate_dummy_data.py' terlebih dahulu.")
    jasa_df = pd.DataFrame(columns=[
        "JasaID", "ProviderID", "Kategori", "NamaJasa", "DeskripsiJasa", 
        "HargaMulai", "RatingRataRata", "JumlahProyekSelesai"
    ])

# ==============================================================================
# LOGIKA APLIKASI (FUZZY LOGIC & SEARCH METHOD)
# ==============================================================================

def intelligent_search_api(query: str, df: pd.DataFrame, weights: dict):
    if df.empty:
        return pd.DataFrame()
        
    lower_query = query.lower()
    
    # 1. Fuzzy Logic & Search Method (Deteksi Niat)
    price_intent = 1 if any(k in lower_query for k in ['murah', 'terjangkau', 'budget', 'paling murah']) else 0
    pop_intent = 1 if any(k in lower_query for k in ['populer', 'terbaik', 'top', 'berpengalaman', 'paling top']) else 0
    
    # Tahap 1: Filtering
    keywords = [word for word in lower_query.split() if word not in ['murah', 'terjangkau', 'budget', 'paling murah', 'populer', 'terbaik', 'top', 'berpengalaman', 'paling top', 'jasa', 'buat']]
    core_query = ' '.join(keywords)
    
    if not core_query.strip():
        candidates_df = df.copy()
    else:
        search_pattern = '|'.join(keywords)
        candidates_df = df[df['NamaJasa'].str.contains(search_pattern, case=False) | df['DeskripsiJasa'].str.contains(search_pattern, case=False)].copy()
    
    if candidates_df.empty:
        return pd.DataFrame()
    
    # Tahap 2: Ranking (Perhitungan AI)
    query_embedding = sbert_model.encode(query, convert_to_tensor=True)
    item_texts = (candidates_df['NamaJasa'] + ". " + candidates_df['DeskripsiJasa']).tolist()
    item_embeddings = sbert_model.encode(item_texts, convert_to_tensor=True)
    cosine_scores = util.pytorch_cos_sim(query_embedding, item_embeddings)
    candidates_df['SemanticScore'] = cosine_scores[0].cpu().numpy()
    
    candidates_df['PriceScore'] = 1 - (candidates_df['HargaMulai'] / df['HargaMulai'].max())
    candidates_df['PopularityScore'] = candidates_df['JumlahProyekSelesai'] / df['JumlahProyekSelesai'].max()

    # ==========================================================================
    # --- LOGIKA PENIMBANGAN BARU (FIX) ---
    # ==========================================================================
    # Kita salin bobot asli dari GA
    weight_semantic = weights['semantic']
    weight_price = weights['price']
    weight_sales = weights['sales']

    # Periksa apakah niat EKSPLISIT diaktifkan.
    # Jika pengguna secara spesifik meminta 'murah', kita harus
    # memaksa bobot harga menjadi jauh lebih penting.
    if price_intent == 1:
        weight_price = weight_price * 2.5  # Lipat gandakan bobot harga (misal: 2.5x)
        weight_semantic = weight_semantic * 0.5 # Kurangi bobot semantik

    # Lakukan hal yang sama untuk niat 'populer'
    if pop_intent == 1:
        weight_sales = weight_sales * 2.0 # Lipat gandakan bobot popularitas
        weight_semantic = weight_semantic * 0.7 # Kurangi bobot semantik
    
    # ==========================================================================

    # Kalkulasi FinalScore (menggunakan bobot yang sudah disesuaikan)
    candidates_df['FinalScore'] = (
        candidates_df['SemanticScore'] * weight_semantic +
        candidates_df['PriceScore'] * price_intent * weight_price +
        candidates_df['PopularityScore'] * pop_intent * weight_sales
    )
    
    return candidates_df.sort_values(by='FinalScore', ascending=False)

# ==============================================================================
# ENDPOINT API (UNTUK FLUTTER)
# ==============================================================================

app = FastAPI()

@app.get("/search")
async def handle_search(query: str):
    """
    Ini adalah endpoint yang akan dipanggil oleh aplikasi Flutter Anda.
    """
    print(f"Menerima kueri: {query}")
    
    results_df = intelligent_search_api(query, jasa_df, optimal_weights)
    
    results_json = results_df.head(20).to_dict(orient='records')
    
    return {"results": results_json}

@app.get("/")
async def root():
    return {"message": "Server API Search Cerdas Anda berjalan. Gunakan endpoint /search"}

print("\n🎉 Server API siap dijalankan!")
print("Gunakan perintah ini di terminal Anda:")
print("uvicorn tahap_2_api_server:app --reload")

if jasa_df.empty:
    print("\n\n********************************************************")
    print("PERINGATAN: DATABASE KOSONG!")
    print("Server berjalan, tapi pencarian tidak akan menemukan apa-apa.")
    print("Jalankan 'python generate_dummy_data.py' untuk membuat data.")
    print("********************************************************")