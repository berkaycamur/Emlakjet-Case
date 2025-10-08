import pandas as pd
import numpy as np
import pickle
import networkx as nx
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import faiss
from scipy.spatial.distance import cosine
from loguru import logger

logger.add("job_recommender.log", rotation="10 MB", level="INFO")


class JobRecommendationSystem:
    """
    İlan Öneri Sistemi

    Bu sistem üç ana bileşen kullanır:
    1. BERTurk embeddings (pozisyon_adi ve item_id_aciklama)
    2. Node2Vec graph embeddings (kullanıcı etkileşim graphından)
    3. FAISS vector database (hızlı benzerlik araması için)
    """

    def __init__(
        self,
        pozisyon_embedding_path: str,
        aciklama_embedding_path: str,
        item_df_path: str,
        graph_embedding_path: Optional[str] = None,
        embedding_weights: Dict[str, float] = None
    ):
        """
        Parameters:
        -----------
        pozisyon_embedding_path : str
            pozisyon_adi_embeddings.pkl dosyasının path'i
        aciklama_embedding_path : str
            item_id_aciklama_embeddings.pkl dosyasının path'i
        item_df_path : str
            item_information.csv dosyasının path'i
        graph_embedding_path : str, optional
            Node2Vec graph embedding'lerinin path'i (opsiyonel)
        embedding_weights : dict, optional
            Her embedding tipinin ağırlığı {'pozisyon': 0.3, 'aciklama': 0.5, 'graph': 0.2}
        """
        print("Ilan Oneri Sistemi baslatiliyor...")

        if embedding_weights is None:
            self.weights = {
                'pozisyon': 0.3,
                'aciklama': 0.5,
                'graph': 0.2 if graph_embedding_path else 0.0
            }
        else:
            self.weights = embedding_weights

        print("Embeddings yukleniyor...")
        with open(pozisyon_embedding_path, 'rb') as f:
            self.pozisyon_embeddings = pickle.load(f)
        logger.info(f"Pozisyon embeddings yuklendi: {pozisyon_embedding_path}")

        with open(aciklama_embedding_path, 'rb') as f:
            self.aciklama_embeddings = pickle.load(f)
        logger.info(f"Aciklama embeddings yuklendi: {aciklama_embedding_path}")

        self.item_df = pd.read_csv(item_df_path)
        print(f"{len(self.item_df)} ilan yuklendi")

        self.graph_embeddings = None
        if graph_embedding_path and Path(graph_embedding_path).exists():
            with open(graph_embedding_path, 'rb') as f:
                graph_data = pickle.load(f)
                self.graph_embeddings = graph_data
            logger.info(f"Graph embeddings yuklendi: {graph_embedding_path}")

        print("Embeddings birlestiriliyor...")
        self.combined_embeddings = self._combine_embeddings()
        logger.info(f"Combined embeddings olusturuldu - Shape: {self.combined_embeddings.shape}")

        print("FAISS vector database olusturuluyor...")
        self.index = self._build_faiss_index()
        logger.info(f"FAISS index olusturuldu - Boyut: {self.index.ntotal} vectors, Dimension: {self.index.d}")

        print(f"Sistem hazir - {len(self.item_df)} ilan uzerinde calisiyor")

    def _combine_embeddings(self) -> np.ndarray:
        """
        Farklı embedding tiplerini ağırlıklı olarak birleştirir.
        """
        # Pozisyon ve açıklama embeddings'lerini normalize et
        pozisyon_norm = self.pozisyon_embeddings / (np.linalg.norm(self.pozisyon_embeddings, axis=1, keepdims=True) + 1e-8)
        aciklama_norm = self.aciklama_embeddings / (np.linalg.norm(self.aciklama_embeddings, axis=1, keepdims=True) + 1e-8)

        # Ağırlıklı birleştirme
        combined = (
            self.weights['pozisyon'] * pozisyon_norm +
            self.weights['aciklama'] * aciklama_norm
        )

        # Graph embeddings varsa ekle
        if self.graph_embeddings is not None:
            # Graph embedding'i item_df'teki sıraya göre düzenle
            graph_emb_array = self._align_graph_embeddings()
            if graph_emb_array is not None:
                graph_norm = graph_emb_array / (np.linalg.norm(graph_emb_array, axis=1, keepdims=True) + 1e-8)
                combined = combined + self.weights['graph'] * graph_norm

        # Tekrar normalize et
        combined = combined / (np.linalg.norm(combined, axis=1, keepdims=True) + 1e-8)

        return combined.astype('float32')

    def _align_graph_embeddings(self) -> Optional[np.ndarray]:
        """
        Graph embedding'lerini item_df'teki ilan sırasına göre hizalar.
        """
        if self.graph_embeddings is None:
            return None

        # Graph embedding DataFrame'den numpy array'e çevir
        if isinstance(self.graph_embeddings, pd.DataFrame):
            # item_id sütununu kullanarak hizala
            graph_df = self.graph_embeddings.copy()
            if 'ilan_id' in graph_df.columns:
                graph_df = graph_df.rename(columns={'ilan_id': 'item_id'})

            # item_df ile merge et
            merged = self.item_df[['item_id']].merge(
                graph_df,
                on='item_id',
                how='left'
            )

            # Embedding kolonlarını al
            emb_cols = [col for col in merged.columns if col.startswith('emb_')]
            graph_array = merged[emb_cols].fillna(0).values

            return graph_array

        return None

    def _build_faiss_index(self) -> faiss.IndexFlatIP:
        """
        FAISS index oluşturur (Inner Product kullanarak, normalize edilmiş vektörler için cosine similarity).
        """
        dimension = self.combined_embeddings.shape[1]

        # IndexFlatIP: normalize edilmiş vektörler için cosine similarity
        index = faiss.IndexFlatIP(dimension)
        index.add(self.combined_embeddings)

        return index

    def recommend_jobs(
        self,
        item_id: int,
        top_n: int = 10,
        return_scores: bool = True,
        filter_same_position: bool = False
    ) -> List[Dict]:
        """
        Verilen ilan ID'sine en benzer N adet ilanı getirir.

        Parameters:
        -----------
        item_id : int
            Referans ilan ID'si
        top_n : int, default=10
            Kaç adet benzer ilan getirileceği
        return_scores : bool, default=True
            Benzerlik skorlarını da döndür
        filter_same_position : bool, default=False
            Aynı pozisyon adına sahip ilanları filtrele

        Returns:
        --------
        List[Dict] : Önerilen ilanlar ve detayları

        Example:
        --------
        >>> recommender = JobRecommendationSystem(...)
        >>> recommendations = recommender.recommend_jobs(item_id=3985048, top_n=5)
        >>> for rec in recommendations:
        ...     print(f"{rec['pozisyon_adi']} (Benzerlik: {rec['similarity']:.3f})")
        """
        # İlan ID'sinin varlığını kontrol et
        if item_id not in self.item_df['item_id'].values:
            raise ValueError(f"İlan ID {item_id} bulunamadı!")

        # İlan index'ini bul
        item_idx = self.item_df[self.item_df['item_id'] == item_id].index[0]

        # Query vektörü
        query_vector = self.combined_embeddings[item_idx:item_idx+1]

        # FAISS ile benzer ilanları ara
        # top_n + 1 çünkü kendisi de dönecek
        k = min(top_n + 1, len(self.item_df))
        similarities, indices = self.index.search(query_vector, k)

        # Sonuçları işle
        recommendations = []
        original_position = self.item_df.iloc[item_idx]['pozisyon_adi']

        for i, (idx, similarity) in enumerate(zip(indices[0], similarities[0])):
            # Kendisini atla
            if idx == item_idx:
                continue

            item_row = self.item_df.iloc[idx]

            # Aynı pozisyon filtresi
            if filter_same_position and item_row['pozisyon_adi'] == original_position:
                continue

            rec = {
                'item_id': int(item_row['item_id']),
                'pozisyon_adi': item_row['pozisyon_adi'],
                'item_id_aciklama': item_row['item_id_aciklama'],
                'rank': len(recommendations) + 1
            }

            if return_scores:
                rec['similarity'] = float(similarity)

            recommendations.append(rec)

            # Yeterli öneri toplandıysa dur
            if len(recommendations) >= top_n:
                break

        return recommendations

    def batch_recommend(
        self,
        item_ids: List[int],
        top_n: int = 10
    ) -> Dict[int, List[Dict]]:
        """
        Birden fazla ilan için toplu öneri getirir.

        Parameters:
        -----------
        item_ids : List[int]
            İlan ID'leri listesi
        top_n : int, default=10
            Her ilan için kaç öneri

        Returns:
        --------
        Dict[int, List[Dict]] : Her ilan ID'si için öneriler
        """
        results = {}

        for item_id in item_ids:
            try:
                results[item_id] = self.recommend_jobs(item_id, top_n=top_n)
            except ValueError as e:
                logger.warning(f"Ilan {item_id} icin hata: {e}")
                results[item_id] = []

        logger.info(f"Batch recommend tamamlandi - {len(item_ids)} ilan islendi")
        return results

    def get_statistics(self) -> Dict:
        """
        Sistemin istatistiklerini döndürür.
        """
        return {
            'total_jobs': len(self.item_df),
            'embedding_dimension': self.combined_embeddings.shape[1],
            'weights': self.weights,
            'has_graph_embeddings': self.graph_embeddings is not None,
            'index_type': 'FAISS IndexFlatIP (Cosine Similarity)'
        }

    def save_index(self, output_path: str):
        """
        FAISS index'ini diske kaydeder.
        """
        faiss.write_index(self.index, output_path)
        file_size = Path(output_path).stat().st_size / (1024 * 1024)
        logger.info(f"FAISS index kaydedildi: {output_path}, Boyut: {file_size:.2f} MB, Vectors: {self.index.ntotal}")
        print(f"FAISS index kaydedildi: {output_path}")

    def visualize_recommendations(
        self,
        item_id: int,
        top_n: int = 5
    ):
        """
        Onerileri konsola yazdirir.
        """
        print(f"\n{'='*80}")
        print(f"Ilan ID: {item_id} icin ONERILER")
        print(f"{'='*80}")

        original = self.item_df[self.item_df['item_id'] == item_id].iloc[0]
        print(f"\nORIJINAL ILAN:")
        print(f"   Pozisyon: {original['pozisyon_adi']}")
        print(f"   Aciklama: {original['item_id_aciklama'][:100]}...")

        recommendations = self.recommend_jobs(item_id, top_n=top_n)
        logger.info(f"Ilan {item_id} icin {len(recommendations)} oneri getirildi")

        print(f"\nEN BENZER {top_n} ILAN:")
        print(f"{'-'*80}")

        for rec in recommendations:
            print(f"\n{rec['rank']}. Ilan ID: {rec['item_id']} | Benzerlik: {rec['similarity']:.3f}")
            print(f"   Pozisyon: {rec['pozisyon_adi']}")
            print(f"   Aciklama: {rec['item_id_aciklama'][:100]}...")

        print(f"\n{'='*80}\n")


if __name__ == "__main__":
    recommender = JobRecommendationSystem(
        pozisyon_embedding_path='pozisyon_adi_embeddings.pkl',
        aciklama_embedding_path='item_id_aciklama_embeddings.pkl',
        item_df_path='item_information.csv',
        embedding_weights={
            'pozisyon': 0.4,
            'aciklama': 0.6,
            'graph': 0.0
        }
    )

    print("\nSISTEM ISTATISTIKLERI:")
    stats = recommender.get_statistics()
    for key, value in stats.items():
        print(f"   {key}: {value}")

    test_item_id = 3985048
    print(f"\n\n{'='*80}")
    print(f"TEST: Ilan {test_item_id} icin oneriler")
    print(f"{'='*80}")

    recommender.visualize_recommendations(test_item_id, top_n=5)

    print("\n\nTOPLU ONERI ORNEGI:")
    batch_results = recommender.batch_recommend([3985048, 4027375, 4028900], top_n=3)

    for item_id, recs in batch_results.items():
        print(f"\nIlan {item_id}:")
        for rec in recs:
            print(f"  -> {rec['pozisyon_adi']} (Benzerlik: {rec['similarity']:.3f})")
