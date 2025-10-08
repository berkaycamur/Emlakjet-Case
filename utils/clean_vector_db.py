import argparse
import sys
from pathlib import Path
from loguru import logger

logger.add("clean_vector_db.log", rotation="5 MB", level="INFO")

VECTOR_DB_PATH = "faiss_job_index.bin"


def delete_vector_db(force=False):
    """Vector database dosyasini sil"""

    db_path = Path(VECTOR_DB_PATH)

    if not db_path.exists():
        print(f"Vector DB bulunamadi: {VECTOR_DB_PATH}")
        logger.warning(f"Silinmek istenen vector DB bulunamadi: {VECTOR_DB_PATH}")
        return

    file_size = db_path.stat().st_size / (1024 * 1024)

    if not force:
        print(f"\nVector DB bilgileri:")
        print(f"  Dosya: {VECTOR_DB_PATH}")
        print(f"  Boyut: {file_size:.2f} MB")

        confirm = input(f"\nBu dosyayi silmek istediginize emin misiniz? (e/h): ")
        if confirm.lower() != 'e':
            print("Islemi iptal edildi.")
            return

    try:
        db_path.unlink()
        print(f"\nVector DB silindi: {VECTOR_DB_PATH}")
        logger.info(f"Vector DB silindi: {VECTOR_DB_PATH}, Boyut: {file_size:.2f} MB")
    except Exception as e:
        print(f"\nHata: Vector DB silinemedi - {e}")
        logger.error(f"Vector DB silme hatasi: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description='Vector database temizleme araci')
    parser.add_argument('-f', '--force', action='store_true', help='Onay istemeden sil')
    parser.add_argument('--info', action='store_true', help='Sadece bilgi goster, silme')

    args = parser.parse_args()

    if args.info:
        db_path = Path(VECTOR_DB_PATH)
        if db_path.exists():
            file_size = db_path.stat().st_size / (1024 * 1024)
            print(f"\nVector DB bilgileri:")
            print(f"  Dosya: {VECTOR_DB_PATH}")
            print(f"  Boyut: {file_size:.2f} MB")
            print(f"  Mevcut: Evet\n")
        else:
            print(f"\nVector DB bulunamadi: {VECTOR_DB_PATH}\n")
    else:
        delete_vector_db(force=args.force)


if __name__ == "__main__":
    main()
