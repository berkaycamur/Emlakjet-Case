import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from vector_db_manager import VectorDBManager
from loguru import logger

logger.add("manage_vector_db.log", rotation="5 MB", level="INFO")


def show_info():
    """Vector DB bilgilerini goster"""

    db_manager = VectorDBManager()

    if not db_manager.db_path.exists():
        print("\nVector DB bulunamadi!")
        print(f"Beklenen konum: {db_manager.db_path}\n")
        return

    try:
        db_manager.load_db()
        stats = db_manager.get_stats()

        print("\n" + "="*80)
        print("VECTOR DATABASE BILGILERI")
        print("="*80)
        print(f"Dosya: {stats['db_path']}")
        print(f"Boyut: {stats['db_size_mb']:.2f} MB")
        print(f"Toplam Vector: {stats['total_vectors']}")
        print(f"Dimension: {stats['dimension']}")
        print(f"Durum: Aktif")
        print("="*80 + "\n")

    except Exception as e:
        logger.error(f"DB bilgisi alinamadi: {e}")
        print(f"\nHata: Vector DB okunamadi - {e}\n")


def delete_db(force=False):
    """Vector DB'yi sil"""

    db_manager = VectorDBManager()

    if not db_manager.db_path.exists():
        print("\nVector DB zaten mevcut degil.\n")
        return

    try:
        db_manager.load_db()
        stats = db_manager.get_stats()

        if not force:
            print(f"\nSilinecek Vector DB:")
            print(f"  Dosya: {stats['db_path']}")
            print(f"  Boyut: {stats['db_size_mb']:.2f} MB")
            print(f"  Vector sayisi: {stats['total_vectors']}")

            confirm = input("\nBu dosyayi silmek istediginize emin misiniz? (e/h): ")
            if confirm.lower() != 'e':
                print("Islem iptal edildi.\n")
                return

        db_manager.delete_db()
        print("\nVector DB basariyla silindi.\n")
        logger.info("Vector DB kullanici tarafindan silindi")

    except Exception as e:
        logger.error(f"DB silme hatasi: {e}")
        print(f"\nHata: Vector DB silinemedi - {e}\n")
        sys.exit(1)


def rebuild_db():
    """Vector DB'yi yeniden olustur"""

    print("\nVector DB yeniden olusturuluyor...")
    print("Bu islem biraz zaman alabilir...\n")

    try:
        from job_recommender_v2 import JobRecommendationSystemV2

        recommender = JobRecommendationSystemV2(
            pozisyon_embedding_path='pozisyon_adi_embeddings.pkl',
            aciklama_embedding_path='item_id_aciklama_embeddings.pkl',
            item_df_path='item_information.csv',
            force_rebuild=True
        )

        print("\nVector DB basariyla yeniden olusturuldu!\n")
        logger.info("Vector DB yeniden olusturuldu")

    except FileNotFoundError as e:
        logger.error(f"Gerekli dosyalar bulunamadi: {e}")
        print(f"\nHata: Gerekli embedding dosyalari bulunamadi.\n")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"DB rebuild hatasi: {e}")
        print(f"\nHata: Vector DB olusturulamadi - {e}\n")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description='Vector Database Yonetim Araci')

    subparsers = parser.add_subparsers(dest='command', help='Komutlar')

    # info komutu
    subparsers.add_parser('info', help='Vector DB bilgilerini goster')

    # delete komutu
    delete_parser = subparsers.add_parser('delete', help='Vector DB\'yi sil')
    delete_parser.add_argument('-f', '--force', action='store_true', help='Onay istemeden sil')

    # rebuild komutu
    subparsers.add_parser('rebuild', help='Vector DB\'yi yeniden olustur')

    args = parser.parse_args()

    if args.command == 'info':
        show_info()
    elif args.command == 'delete':
        delete_db(force=args.force)
    elif args.command == 'rebuild':
        rebuild_db()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
