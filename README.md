# Job Recommendation System

BERTurk embeddings ve FAISS vector database kullanarak Türkçe iş ilanları için öneri sistemi.

## Özellikler

- 🇹🇷 **BERTurk Embeddings**: Türkçe'ye özel BERT modeli
- 🗄️ **FAISS Vector Database**: Hızlı ve ölçeklenebilir benzerlik araması
- 🔄 **Incremental Updates**: Yeni ilanlar otomatik olarak eklenir
- 📊 **Persistent Storage**: Vector DB diske kaydedilir
- 🎯 **Çoklu Özellik**: Pozisyon adı + İş tanımı kombinasyonu
- 🔍 **Graph Embeddings**: (Opsiyonel) Kullanıcı etkileşim graph'ı

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

### 1. Embeddings Oluşturma

```bash
python embeddings.py
```

Bu komut:
- `pozisyon_adi_embeddings.pkl`
- `item_id_aciklama_embeddings.pkl`

dosyalarını oluşturur.

### 2. Öneri Sistemi (V2 - Önerilen)

```bash
# Basit kullanim
python recommend_job_v2.py 3985048 5

# Vector DB'yi yeniden olustur
python recommend_job_v2.py 3985048 5 --rebuild-db

# Sistem istatistikleri
python recommend_job_v2.py 3985048 5 --stats

# Ayni pozisyonu filtrele
python recommend_job_v2.py 3985048 10 --filter-same

# Embedding agirliklarini ayarla
python recommend_job_v2.py 3985048 5 --pozisyon-weight 0.3 --aciklama-weight 0.7
```

### 3. Vector DB Yönetimi

```bash
# DB bilgilerini goster
python manage_vector_db.py info

# DB'yi sil
python manage_vector_db.py delete

# DB'yi yeniden olustur
python manage_vector_db.py rebuild
```

## Proje Yapısı

### Ana Dosyalar

- **embeddings.py**: BERTurk ile embedding oluşturma
- **vector_db_manager.py**: FAISS vector database yöneticisi
- **job_recommender_v2.py**: V2 öneri sistemi (persistent DB)
- **recommend_job_v2.py**: Command-line arayüzü
- **manage_vector_db.py**: DB yönetim aracı

### Eski Versiyon (Backward Compatibility)

- **job_recommender.py**: V1 öneri sistemi (in-memory)
- **recommend_job.py**: V1 command-line arayüzü
- **test_recommender.py**: V1 test scripti

## Veri Yapısı

Gerekli CSV dosyaları:

```
item_information.csv
├── item_id
├── pozisyon_adi
└── item_id_aciklama

user_event_data.csv (opsiyonel - graph embeddings için)
├── client_id
├── item_id
├── event_type
└── timestamp
```

## Mimari

```
Input: ilan_id, N
         ↓
┌────────────────────────┐
│  BERTurk Embeddings    │
│  - pozisyon_adi        │
│  - item_id_aciklama    │
└────────────────────────┘
         ↓
┌────────────────────────┐
│  Weighted Combination  │
│  (Normalization)       │
└────────────────────────┘
         ↓
┌────────────────────────┐
│  FAISS Vector DB       │
│  - Persistent storage  │
│  - Incremental update  │
└────────────────────────┘
         ↓
┌────────────────────────┐
│  Cosine Similarity     │
│  Search (Top-N)        │
└────────────────────────┘
         ↓
Output: Top-N öneriler
```

## Performans

- **Embedding boyutu**: 768 (BERTurk)
- **Benzerlik metriği**: Cosine similarity
- **Index tipi**: FAISS IndexFlatIP
- **Arama hızı**: ~1ms/query (21K vectors için)

## Loglama

Sistem Loguru kullanarak renkli log üretir:

- `embeddings.log`
- `job_recommender_v2.log`
- `recommend_job_v2.log`
- `vector_db_manager.log`
- `manage_vector_db.log`

## Örnek Kullanım

```python
from job_recommender_v2 import JobRecommendationSystemV2

# Sistem baslat
recommender = JobRecommendationSystemV2(
    pozisyon_embedding_path='pozisyon_adi_embeddings.pkl',
    aciklama_embedding_path='item_id_aciklama_embeddings.pkl',
    item_df_path='item_information.csv',
    embedding_weights={'pozisyon': 0.4, 'aciklama': 0.6}
)

# Oneri al
recommendations = recommender.recommend_jobs(
    item_id=3985048,
    top_n=10,
    filter_same_position=True
)

for rec in recommendations:
    print(f"{rec['pozisyon_adi']} - {rec['similarity']:.3f}")
```

## Notlar

- İlk çalıştırmada vector DB oluşturulur (~2-3 dakika)
- Sonraki çalıştırmalarda DB yüklenir (saniyeler)
- Yeni ilanlar otomatik olarak DB'ye eklenir
- `--rebuild-db` ile DB sıfırdan oluşturulabilir

## Lisans

MIT
