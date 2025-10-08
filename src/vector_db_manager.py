import pandas as pd
import numpy as np
import pickle
import faiss
from pathlib import Path
from typing import Dict, List, Optional
from loguru import logger

logger.add("vector_db_manager.log", rotation="10 MB", level="INFO")


class VectorDBManager:
    """
    FAISS vector database yoneticisi
    - Persistent storage
    - Incremental updates
    - Metadata tracking
    """

    def __init__(
        self,
        db_path: str = "faiss_job_index.bin",
        metadata_path: str = "faiss_metadata.pkl"
    ):
        self.db_path = Path(db_path)
        self.metadata_path = Path(metadata_path)
        self.index = None
        self.metadata = {
            'item_ids': [],
            'dimension': None,
            'total_vectors': 0
        }

    def initialize_db(
        self,
        embeddings: np.ndarray,
        item_ids: List[int],
        force_rebuild: bool = False
    ):
        """
        Vector DB'yi baslat
        - Varsa yukle
        - Yoksa olustur
        - force_rebuild=True ise sifirdan olustur
        """

        if self.db_path.exists() and not force_rebuild:
            logger.info("Mevcut vector DB yukleniyor...")
            self.load_db()

            new_item_ids = set(item_ids) - set(self.metadata['item_ids'])
            if new_item_ids:
                logger.info(f"{len(new_item_ids)} yeni ilan bulundu, ekleniyor...")
                self._add_new_items(embeddings, item_ids, new_item_ids)
            else:
                logger.info("Tum ilanlar vector DB'de mevcut")
        else:
            logger.info("Yeni vector DB olusturuluyor...")
            self._create_new_db(embeddings, item_ids)

    def _create_new_db(self, embeddings: np.ndarray, item_ids: List[int]):
        """Sifirdan vector DB olustur"""

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings.astype('float32'))

        self.metadata = {
            'item_ids': item_ids,
            'dimension': dimension,
            'total_vectors': len(item_ids)
        }

        self.save_db()
        logger.info(f"Vector DB olusturuldu: {self.metadata['total_vectors']} vectors, dim={dimension}")

    def _add_new_items(
        self,
        all_embeddings: np.ndarray,
        all_item_ids: List[int],
        new_item_ids: set
    ):
        """Sadece yeni ilanları ekle"""

        new_indices = [i for i, item_id in enumerate(all_item_ids) if item_id in new_item_ids]
        new_embeddings = all_embeddings[new_indices].astype('float32')
        new_ids = [all_item_ids[i] for i in new_indices]

        self.index.add(new_embeddings)
        self.metadata['item_ids'].extend(new_ids)
        self.metadata['total_vectors'] = len(self.metadata['item_ids'])

        self.save_db()
        logger.info(f"{len(new_ids)} yeni ilan eklendi, toplam: {self.metadata['total_vectors']}")

    def load_db(self):
        """Vector DB ve metadata'yi yukle"""

        if not self.db_path.exists():
            raise FileNotFoundError(f"Vector DB bulunamadi: {self.db_path}")

        self.index = faiss.read_index(str(self.db_path))

        if self.metadata_path.exists():
            with open(self.metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
        else:
            logger.warning("Metadata bulunamadi, sadece index yuklendi")

        logger.info(f"Vector DB yuklendi: {self.metadata['total_vectors']} vectors")

    def save_db(self):
        """Vector DB ve metadata'yi kaydet"""

        faiss.write_index(self.index, str(self.db_path))

        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)

        db_size = self.db_path.stat().st_size / (1024 * 1024)
        logger.info(f"Vector DB kaydedildi: {self.db_path}, {db_size:.2f} MB")

    def search(
        self,
        query_vector: np.ndarray,
        k: int = 10
    ) -> tuple:
        """
        Benzerlik araması yap

        Returns:
            (similarities, item_ids)
        """

        if self.index is None:
            raise RuntimeError("Vector DB yuklenmemis")

        query_vector = query_vector.astype('float32')
        if len(query_vector.shape) == 1:
            query_vector = query_vector.reshape(1, -1)

        similarities, indices = self.index.search(query_vector, k)

        result_item_ids = [self.metadata['item_ids'][idx] for idx in indices[0]]

        return similarities[0], result_item_ids

    def get_vector_by_item_id(self, item_id: int) -> Optional[np.ndarray]:
        """Item ID'ye gore vektor al"""

        if item_id not in self.metadata['item_ids']:
            return None

        idx = self.metadata['item_ids'].index(item_id)
        return self.index.reconstruct(idx)

    def delete_db(self):
        """Vector DB ve metadata'yi sil"""

        if self.db_path.exists():
            self.db_path.unlink()
            logger.info(f"Vector DB silindi: {self.db_path}")

        if self.metadata_path.exists():
            self.metadata_path.unlink()
            logger.info(f"Metadata silindi: {self.metadata_path}")

    def get_stats(self) -> Dict:
        """Istatistikleri dondur"""

        return {
            'db_path': str(self.db_path),
            'total_vectors': self.metadata['total_vectors'],
            'dimension': self.metadata['dimension'],
            'db_exists': self.db_path.exists(),
            'db_size_mb': self.db_path.stat().st_size / (1024 * 1024) if self.db_path.exists() else 0
        }


if __name__ == "__main__":
    # Test
    item_df = pd.read_csv('item_information.csv')

    with open('pozisyon_adi_embeddings.pkl', 'rb') as f:
        pozisyon_emb = pickle.load(f)

    with open('item_id_aciklama_embeddings.pkl', 'rb') as f:
        aciklama_emb = pickle.load(f)

    # Normalize ve birlestiir
    pozisyon_norm = pozisyon_emb / (np.linalg.norm(pozisyon_emb, axis=1, keepdims=True) + 1e-8)
    aciklama_norm = aciklama_emb / (np.linalg.norm(aciklama_emb, axis=1, keepdims=True) + 1e-8)
    combined = (0.4 * pozisyon_norm + 0.6 * aciklama_norm)
    combined = combined / (np.linalg.norm(combined, axis=1, keepdims=True) + 1e-8)

    # Vector DB olustur
    db_manager = VectorDBManager()
    db_manager.initialize_db(
        embeddings=combined,
        item_ids=item_df['item_id'].tolist(),
        force_rebuild=False
    )

    print("\nVector DB Istatistikleri:")
    stats = db_manager.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")

    # Test search
    test_item_id = item_df['item_id'].iloc[0]
    test_vector = combined[0]

    print(f"\nTest search: item_id={test_item_id}")
    similarities, result_ids = db_manager.search(test_vector, k=5)

    for i, (sim, item_id) in enumerate(zip(similarities, result_ids)):
        print(f"  {i+1}. item_id={item_id}, similarity={sim:.4f}")
