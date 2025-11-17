import pandas as pd
from faker import Faker
import random

# Inisialisasi Faker
fake = Faker('id_ID') # Menggunakan data palsu berbahasa Indonesia

# --- TEMPLATE UNTUK DATA KITA ---
# Kita buat beberapa template agar datanya terlihat realistis
service_templates = {
    "Web Dev": {
        "nama": ["Jasa Pembuatan Website", "Toko Online Profesional", "Website Company Profile", "Portal Berita Modern", "Web Aplikasi Kustom"],
        "deskripsi": ["Solusi website lengkap dengan {0} dan {1}.", "Dibuat menggunakan {2} untuk performa cepat.", "Desain responsif dan modern untuk {3}."]
    },
    "Desain Grafis": {
        "nama": ["Desain Logo Profesional", "Branding Kit Startup", "Jasa Desain UI/UX", "Desain Konten Sosmed", "Ilustrasi Digital"],
        "deskripsi": ["Desain {0} yang unik dan menarik.", "Fokus pada {1} dan {2} untuk brand Anda.", "Membantu {3} Anda terlihat profesional."]
    },
    "Mobile Dev": {
        "nama": ["Aplikasi Android & iOS", "Aplikasi E-Commerce Mobile", "Flutter Developer", "Aplikasi Hybrid"],
        "deskripsi": ["Pengembangan aplikasi native {0}.", "Solusi {1} untuk platform {2} dan {3}.", "Aplikasi {3} untuk bisnis Anda."]
    },
    "Hardware": {
        "nama": ["Servis Laptop (Semua Merek)", "Rakit PC Gaming", "Instalasi Jaringan Kantor", "Recovery Data Harddisk"],
        "deskripsi": ["Perbaikan {0} bergaransi.", "Spesialis {1} dan {2}.", "Solusi cepat untuk masalah {3} Anda."]
    }
}
# Kata-kata acak untuk mengisi deskripsi
kata_kunci = ["SEO friendly", "database cloud", "sistem keamanan", "UI modern", "UX intuitif", "Python", "React", "Node.js", "performa tinggi", "analisis data", "manajemen proyek"]

categories = list(service_templates.keys())
data_list = []
total_data = 1000

print(f"Memulai pembuatan {total_data} data dummy...")

# --- LOOP PEMBUATAN DATA ---
for i in range(total_data):
    # 1. Pilih kategori acak
    kategori = random.choice(categories)
    
    # 2. Buat Nama Jasa
    nama_dasar = random.choice(service_templates[kategori]["nama"])
    prefix = random.choice(["Terbaik", "Murah", "Profesional", "Cepat", ""])
    nama_jasa = f"{prefix} {nama_dasar}".strip()
    
    # 3. Buat Deskripsi
    deskripsi_dasar = random.choice(service_templates[kategori]["deskripsi"])
    deskripsi = deskripsi_dasar.format(
        random.choice(kata_kunci), 
        random.choice(kata_kunci), 
        random.choice(kata_kunci), 
        fake.bs()
    )
    
    # 4. Buat Angka
    harga = random.choice([500000, 1000000, 1500000, 2000000, 3000000, 5000000, 10000000, 25000000]) + random.randint(0, 500000)
    rating = round(random.uniform(3.5, 5.0), 1)
    proyek = random.randint(5, 300)
    
    # 5. Tambahkan ke list
    data_list.append({
        "JasaID": 1000 + i, # JasaID unik
        "ProviderID": random.randint(1, 50), # Asumsi kita punya 50 provider
        "Kategori": kategori,
        "NamaJasa": nama_jasa,
        "DeskripsiJasa": deskripsi,
        "HargaMulai": harga,
        "RatingRataRata": rating,
        "JumlahProyekSelesai": proyek
    })

# --- SIMPAN KE FILE ---
df = pd.DataFrame(data_list)
df.to_csv('dummy_services_1000.csv', index=False)

print(f"\n✅ Selesai!")
print(f"File 'dummy_services_1000.csv' dengan {len(df)} baris data telah dibuat.")