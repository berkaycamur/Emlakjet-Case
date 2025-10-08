import argparse
import sys
from pathlib import Path
from job_recommender import JobRecommendationSystem
from loguru import logger

logger.add("recommend_job.log", rotation="10 MB", level="INFO")

VECTOR_DB_PATH = "faiss_job_index.bin"


def main():
    parser = argparse.ArgumentParser(description='Ilan oneri sistemi')
    parser.add_argument('ilan_id', type=int, help='Referans ilan ID\'si')
    parser.add_argument('N', type=int, help='Kac adet oneri getirilecek')
    parser.add_argument('--pozisyon-weight', type=float, default=0.4, help='Pozisyon embedding agirligi (default: 0.4)')
    parser.add_argument('--aciklama-weight', type=float, default=0.6, help='Aciklama embedding agirligi (default: 0.6)')
    parser.add_argument('--filter-same', action='store_true', help='Ayni pozisyon adini filtrele')
    parser.add_argument('--no-scores', action='store_true', help='Benzerlik skorlarini gosterme')
    parser.add_argument('--save-db', action='store_true', help='Vector DB\'yi diske kaydet')

    args = parser.parse_args()

    try:
        print(f"\nSistem yukleniyor...")
        recommender = JobRecommendationSystem(
            pozisyon_embedding_path='pozisyon_adi_embeddings.pkl',
            aciklama_embedding_path='item_id_aciklama_embeddings.pkl',
            item_df_path='item_information.csv',
            embedding_weights={
                'pozisyon': args.pozisyon_weight,
                'aciklama': args.aciklama_weight,
                'graph': 0.0
            }
        )

        if args.save_db:
            print(f"Vector DB kaydediliyor: {VECTOR_DB_PATH}")
            recommender.save_index(VECTOR_DB_PATH)
            logger.info(f"Vector DB kaydedildi: {VECTOR_DB_PATH}")

        logger.info(f"Oneri istegi: ilan_id={args.ilan_id}, N={args.N}")

        recommendations = recommender.recommend_jobs(
            item_id=args.ilan_id,
            top_n=args.N,
            return_scores=not args.no_scores,
            filter_same_position=args.filter_same
        )

        print(f"\n{'='*80}")
        print(f"Ilan {args.ilan_id} icin TOP {args.N} ONERI")
        print(f"{'='*80}\n")

        original = recommender.item_df[recommender.item_df['item_id'] == args.ilan_id].iloc[0]
        print(f"Orijinal Ilan:")
        print(f"  ID: {args.ilan_id}")
        print(f"  Pozisyon: {original['pozisyon_adi']}")
        print(f"  Aciklama: {original['item_id_aciklama'][:80]}...\n")

        print(f"Oneriler:")
        print(f"{'-'*80}")

        for rec in recommendations:
            print(f"\n{rec['rank']}. Ilan ID: {rec['item_id']}")
            if not args.no_scores:
                print(f"   Benzerlik: {rec['similarity']:.4f}")
            print(f"   Pozisyon: {rec['pozisyon_adi']}")
            print(f"   Aciklama: {rec['item_id_aciklama'][:80]}...")

        print(f"\n{'='*80}\n")

        logger.success(f"Oneri istegi tamamlandi: {len(recommendations)} sonuc donduruldu")

    except FileNotFoundError as e:
        logger.error(f"Dosya bulunamadi: {e}")
        print(f"\nHata: Gerekli dosyalar bulunamadi. Embeddings dosyalarinin mevcut oldugunu kontrol edin.")
        sys.exit(1)

    except ValueError as e:
        logger.error(f"Gecersiz ilan ID: {e}")
        print(f"\nHata: {e}")
        sys.exit(1)

    except Exception as e:
        logger.exception(f"Beklenmeyen hata: {e}")
        print(f"\nBeklenmeyen hata olustu. Detaylar icin log dosyasina bakiniz.")
        sys.exit(1)


if __name__ == "__main__":
    main()
