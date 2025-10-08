import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from typing import List, Dict, Optional
from loguru import logger
from vector_db_manager import VectorDBManager

logger.add("job_recommender_v2.log", rotation="10 MB", level="INFO")


class JobRecommendationSystemV2:
    """
    Ilan Oneri Sistemi V2
    - Persistent FAISS vector database
    - Incremental updates
    - Tum islemler vector DB uzerinden
    """

    def __init__(
        self,
        pozisyon_embedding_path: str,
        aciklama_embedding_path: str,
        item_df_path: str,
        embedding_weights: Dict[str, float] = None,
        db_path: str = "faiss_job_index.bin",
        force_rebuild: bool = False
    ):
        """
        Parameters:
        -----------
        force_rebuild : bool
            True ise mevcut DB'yi yoksay, sifirdan olustur
        """

        print("Job Recommender V2 baslatiliyor...")

        self.weights = embedding_weights or {'pozisyon': 0.4, 'aciklama': 0.6}

        # Embeddings yukle
        print("Embeddings yukleniyor...")
        with open(pozisyon_embedding_path, 'rb') as f:
            self.pozisyon_embeddings = pickle.load(f)
        logger.info(f"Pozisyon embeddings yuklendi: {pozisyon_embedding_path}")

        with open(aciklama_embedding_path, 'rb') as f:
            self.aciklama_embeddings = pickle.load(f)
        logger.info(f"Aciklama embeddings yuklendi: {aciklama_embedding_path}")

        # Item dataframe yukle
        self.item_df = pd.read_csv(item_df_path)
        print(f"{len(self.item_df)} ilan yuklendi")

        # Embeddings birlestir
        print("Embeddings birlestiriliyor...")
        self.combined_embeddings = self._combine_embeddings()
        logger.info(f"Combined embeddings olusturuldu - Shape: {self.combined_embeddings.shape}")

        # Vector DB manager baslat
        print("Vector DB baslatiliyor...")
        self.db_manager = VectorDBManager(db_path=db_path)
        self.db_manager.initialize_db(
            embeddings=self.combined_embeddings,
            item_ids=self.item_df['item_id'].tolist(),
            force_rebuild=force_rebuild
        )

        stats = self.db_manager.get_stats()
        print(f"Vector DB hazir - {stats['total_vectors']} vectors, {stats['db_size_mb']:.2f} MB")
        logger.info(f"Sistem hazir - Vector DB: {stats['total_vectors']} vectors")

    def _combine_embeddings(self) -> np.ndarray:
        """Embeddings'leri agirlikli olarak birlestir"""

        pozisyon_norm = self.pozisyon_embeddings / (
            np.linalg.norm(self.pozisyon_embeddings, axis=1, keepdims=True) + 1e-8
        )
        aciklama_norm = self.aciklama_embeddings / (
            np.linalg.norm(self.aciklama_embeddings, axis=1, keepdims=True) + 1e-8
        )

        combined = (
            self.weights['pozisyon'] * pozisyon_norm +
            self.weights['aciklama'] * aciklama_norm
        )

        combined = combined / (np.linalg.norm(combined, axis=1, keepdims=True) + 1e-8)

        return combined.astype('float32')

    def recommend_jobs(
        self,
        item_id: int,
        top_n: int = 10,
        return_scores: bool = True,
        filter_same_position: bool = False
    ) -> List[Dict]:
        """
        Verilen ilan ID'sine en benzer N adet ilani getirir
        TUM ARAMA VECTOR DB UZERINDEN YAPILIR
        """

        if item_id not in self.item_df['item_id'].values:
            raise ValueError(f"Ilan ID {item_id} bulunamadi!")

        # Query vektorunu vector DB'den al
        query_vector = self.db_manager.get_vector_by_item_id(item_id)
        if query_vector is None:
            # Fallback: local embeddings'den al
            item_idx = self.item_df[self.item_df['item_id'] == item_id].index[0]
            query_vector = self.combined_embeddings[item_idx]
            logger.warning(f"Item {item_id} vector DB'de bulunamadi, local embedding kullanildi")

        # Vector DB'de ara
        k = min(top_n + 20, self.db_manager.metadata['total_vectors'])
        similarities, result_item_ids = self.db_manager.search(query_vector, k=k)

        # Sonuclari isle
        recommendations = []
        original_position = self.item_df[self.item_df['item_id'] == item_id].iloc[0]['pozisyon_adi']

        for similarity, result_item_id in zip(similarities, result_item_ids):
            # Kendisini atla
            if result_item_id == item_id:
                continue

            item_row = self.item_df[self.item_df['item_id'] == result_item_id]
            if item_row.empty:
                continue

            item_row = item_row.iloc[0]

            # Ayni pozisyon filtresi
            if filter_same_position and item_row['pozisyon_adi'] == original_position:
                continue

            rec = {
                'item_id': int(result_item_id),
                'pozisyon_adi': item_row['pozisyon_adi'],
                'item_id_aciklama': item_row['item_id_aciklama'],
                'rank': len(recommendations) + 1
            }

            if return_scores:
                rec['similarity'] = float(similarity)

            recommendations.append(rec)

            if len(recommendations) >= top_n:
                break

        logger.info(f"Ilan {item_id} icin {len(recommendations)} oneri getirildi (vector DB'den)")
        return recommendations

    def batch_recommend(
        self,
        item_ids: List[int],
        top_n: int = 10
    ) -> Dict[int, List[Dict]]:
        """Birden fazla ilan icin toplu oneri"""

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
        """Sistem istatistikleri"""

        db_stats = self.db_manager.get_stats()

        return {
            'total_jobs': len(self.item_df),
            'embedding_dimension': self.combined_embeddings.shape[1],
            'weights': self.weights,
            'vector_db': db_stats
        }

    def rebuild_vector_db(self):
        """Vector DB'yi sifirdan yeniden olustur"""

        print("Vector DB yeniden olusturuluyor...")
        self.db_manager.initialize_db(
            embeddings=self.combined_embeddings,
            item_ids=self.item_df['item_id'].tolist(),
            force_rebuild=True
        )
        logger.info("Vector DB yeniden olusturuldu")
        print("Vector DB yeniden olusturuldu")


if __name__ == "__main__":
    recommender = JobRecommendationSystemV2(
        pozisyon_embedding_path='pozisyon_adi_embeddings.pkl',
        aciklama_embedding_path='item_id_aciklama_embeddings.pkl',
        item_df_path='item_information.csv',
        embedding_weights={'pozisyon': 0.4, 'aciklama': 0.6}
    )

    print("\nSistem Istatistikleri:")
    stats = recommender.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")

    test_item_id = 3985048
    print(f"\n\nTest: Ilan {test_item_id} icin oneriler")
    print("="*80)

    recommendations = recommender.recommend_jobs(test_item_id, top_n=5)

    for rec in recommendations:
        print(f"\n{rec['rank']}. Ilan ID: {rec['item_id']} | Benzerlik: {rec['similarity']:.4f}")
        print(f"   Pozisyon: {rec['pozisyon_adi']}")
        print(f"   Aciklama: {rec['item_id_aciklama'][:80]}...")
