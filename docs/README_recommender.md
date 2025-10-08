# İlan Öneri Sistemi

Bu sistem, BERTurk embeddings ve FAISS vector database kullanarak iş ilanları için benzerlik bazlı öneri sistemi sunar.

## 🎯 Özellikler

- **BERTurk Embeddings**: Türkçe metinler için özel eğitilmiş BERT modeli
- **Çoklu Özellik**: Pozisyon adı + İlan açıklaması kombinasyonu
- **FAISS Vector Database**: Hızlı benzerlik araması için optimize edilmiş
- **Graph Embeddings**: (Opsiyonel) Node2Vec ile kullanıcı etkileşim graph'ından öğrenilen embeddings
- **Toplu İşlem**: Birden fazla ilan için paralel öneri

## 📦 Gereksinimler

```bash
pip install faiss-cpu  # veya faiss-gpu (GPU varsa)
pip install pandas numpy scikit-learn
```

## 🚀 Kullanım

### 1. Temel Kullanım

```python
from job_recommender import JobRecommendationSystem

# Sistem başlat
recommender = JobRecommendationSystem(
    pozisyon_embedding_path='pozisyon_adi_embeddings.pkl',
    aciklama_embedding_path='item_id_aciklama_embeddings.pkl',
    item_df_path='item_information.csv'
)

# Bir ilan için öneri al
recommendations = recommender.recommend_jobs(item_id=3985048, top_n=10)

for rec in recommendations:
    print(f"{rec['pozisyon_adi']} (Benzerlik: {rec['similarity']:.3f})")
```

### 2. Embedding Ağırlıklarını Ayarlama

```python
recommender = JobRecommendationSystem(
    pozisyon_embedding_path='pozisyon_adi_embeddings.pkl',
    aciklama_embedding_path='item_id_aciklama_embeddings.pkl',
    item_df_path='item_information.csv',
    embedding_weights={
        'pozisyon': 0.3,    # Pozisyon adı ağırlığı
        'aciklama': 0.7,    # İlan açıklaması ağırlığı
        'graph': 0.0        # Graph embeddings ağırlığı
    }
)
```

### 3. Graph Embeddings ile Kullanım

```python
recommender = JobRecommendationSystem(
    pozisyon_embedding_path='pozisyon_adi_embeddings.pkl',
    aciklama_embedding_path='item_id_aciklama_embeddings.pkl',
    item_df_path='item_information.csv',
    graph_embedding_path='graph_embeddings.pkl',  # Node2Vec embeddings
    embedding_weights={
        'pozisyon': 0.3,
        'aciklama': 0.5,
        'graph': 0.2
    }
)
```

### 4. Toplu Öneri

```python
# Birden fazla ilan için öneri
batch_results = recommender.batch_recommend(
    item_ids=[3985048, 4027375, 4028900],
    top_n=5
)

for item_id, recs in batch_results.items():
    print(f"\nİlan {item_id}:")
    for rec in recs:
        print(f"  - {rec['pozisyon_adi']}")
```

### 5. Görselleştirme

```python
# Konsola güzel formatla yazdır
recommender.visualize_recommendations(item_id=3985048, top_n=5)
```

### 6. Test Scriptini Çalıştırma

```bash
python test_recommender.py
```

## 🔧 API Referansı

### `JobRecommendationSystem`

#### `__init__()`
```python
JobRecommendationSystem(
    pozisyon_embedding_path: str,
    aciklama_embedding_path: str,
    item_df_path: str,
    graph_embedding_path: Optional[str] = None,
    embedding_weights: Dict[str, float] = None
)
```

#### `recommend_jobs()`
```python
recommend_jobs(
    item_id: int,
    top_n: int = 10,
    return_scores: bool = True,
    filter_same_position: bool = False
) -> List[Dict]
```

**Parametreler:**
- `item_id`: Referans ilan ID'si
- `top_n`: Kaç adet öneri getirileceği
- `return_scores`: Benzerlik skorlarını döndür
- `filter_same_position`: Aynı pozisyon adına sahip ilanları filtrele

**Dönüş:**
```python
[
    {
        'item_id': 123,
        'pozisyon_adi': 'Yazılım Geliştirici',
        'item_id_aciklama': '...',
        'rank': 1,
        'similarity': 0.95
    },
    ...
]
```

#### `batch_recommend()`
```python
batch_recommend(
    item_ids: List[int],
    top_n: int = 10
) -> Dict[int, List[Dict]]
```

#### `get_statistics()`
```python
get_statistics() -> Dict
```

Sistem istatistiklerini döndürür.

#### `save_index()`
```python
save_index(output_path: str)
```

FAISS index'ini diske kaydeder.

## 🧪 Örnek Çıktı

```
🚀 İlan Öneri Sistemi başlatılıyor...
📂 Embeddings yükleniyor...
   ✓ 21017 ilan yüklendi
🔗 Embeddings birleştiriliyor...
🗄️ FAISS vector database oluşturuluyor...
✅ Sistem hazır! 21017 ilan üzerinde çalışıyor.

================================================================================
🎯 İlan ID: 3985048 için ÖNERİLER
================================================================================

📋 ORİJİNAL İLAN:
   Pozisyon: Baylan - Engelli Çalışan
   Açıklama: BYLN-ENGLL Kasiyer Kahve Dünyası İstanbul(Avr...

🔍 EN BENZER 5 İLAN:
--------------------------------------------------------------------------------

1. İlan ID: 344828 | Benzerlik: 0.945
   Pozisyon: Genel Başvuru
   Açıklama: 00001 Genel Başvuru Anadolu Sigorta İstanbul...

2. İlan ID: 113980 | Benzerlik: 0.923
   Pozisyon: İnşaat Mühendisi
   Açıklama: INSAAT01 İnşaat Mühendisi Art-Mim Mimarlık...
```

## 📊 Sistem Mimarisi

```
┌─────────────────────────────────────────────────────────┐
│  Input: item_id                                         │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│  Embedding Birleştirme                                  │
│  • Pozisyon Embedding (BERTurk)   → 0.4 ağırlık       │
│  • Açıklama Embedding (BERTurk)   → 0.6 ağırlık       │
│  • Graph Embedding (Node2Vec)     → 0.0 ağırlık       │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│  FAISS Vector Database                                  │
│  • IndexFlatIP (Cosine Similarity)                     │
│  • Normalize edilmiş vektörler                         │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│  Output: Top-N Benzer İlanlar                          │
│  • Sıralanmış (benzerlik skoruna göre)                 │
│  • Filtrelenmiş (opsiyonel)                            │
└─────────────────────────────────────────────────────────┘
```

## 🎛️ Embedding Ağırlıkları Nasıl Ayarlanır?

- **Pozisyon Ağırlığı Yüksek**: İş unvanı benzerlikleri öne çıkar
- **Açıklama Ağırlığı Yüksek**: İş tanımı, gereksinimler benzerlikleri öne çıkar
- **Graph Ağırlığı Yüksek**: Kullanıcı davranışlarına dayalı benzerlikler öne çıkar

**Önerilen Başlangıç Değerleri:**
```python
{
    'pozisyon': 0.3,
    'aciklama': 0.5,
    'graph': 0.2
}
```

## 💡 İpuçları

1. **Hız için**: FAISS GPU versiyonunu kullanın (büyük veri setleri için)
2. **Kalite için**: Embedding ağırlıklarını deneysel olarak optimize edin
3. **Bellek için**: Index'i diske kaydedin ve tekrar yükleyin

## 📝 Notlar

- Embeddings'ler normalize edilmiştir (cosine similarity için)
- FAISS IndexFlatIP kullanır (normalize vektörler için cosine similarity)
- Graph embeddings opsiyoneldir, yoksa sadece text embeddings kullanılır
