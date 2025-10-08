# Job Recommendation System

BERTurk embeddings ve FAISS vector database kullanarak Türkçe iş ilanları için öneri sistemi.

## Özellikler

- 🇹🇷 **BERTurk Embeddings**: Türkçe'ye özel BERT modeli
- 🗄️ **FAISS Vector Database**: Hızlı ve ölçeklenebilir benzerlik araması
- 🔄 **Incremental Updates**: Yeni ilanlar otomatik olarak eklenir
- 📊 **Persistent Storage**: Vector DB diske kaydedilir
- 🎯 **Çoklu Özellik**: Pozisyon adı + İş tanımı kombinasyonu

## Proje Yapısı

```
.
├── src/                          # Core source code
│   ├── embeddings.py             # BERTurk embedding olusturma
│   ├── vector_db_manager.py      # FAISS vector DB yoneticisi
│   └── job_recommender_v2.py     # Ana oneri sistemi
│
├── scripts/                      # Komut satırı araçları
│   ├── recommend_job_v2.py       # Oneri getirme CLI
│   └── manage_vector_db.py       # Vector DB yonetimi
│
├── utils/                        # Yardımcı dosyalar (legacy)
│
├── docs/                         # Dokümantasyon
│
├── requirements.txt              # Python bağımlılıkları
├── .gitignore                    # Git ignore kuralları
└── README.md                     # Bu dosya
```

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

### 1. Embeddings Oluşturma

```bash
python src/embeddings.py
```

### 2. İlan Önerisi

```bash
# Basit kullanım
python scripts/recommend_job_v2.py 3985048 5

# Sistem istatistikleri
python scripts/recommend_job_v2.py 0 0 --stats
```

### 3. Vector DB Yönetimi

```bash
python scripts/manage_vector_db.py info
python scripts/manage_vector_db.py delete
python scripts/manage_vector_db.py rebuild
```

## Lisans

MIT
