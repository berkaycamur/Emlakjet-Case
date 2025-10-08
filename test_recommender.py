from job_recommender import JobRecommendationSystem
import pandas as pd


def main():
    print("="*80)
    print("ILAN ONERI SISTEMI - TEST")
    print("="*80)

    print("\nSistem baslatiliyor...\n")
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

    # istatistikler
    print("\nSistem Istatistikleri:")
    print("-"*80)
    stats = recommender.get_statistics()
    for key, value in stats.items():
        print(f"   {key}: {value}")

    # tek ilan testi
    print("\n\nTEST 1: Tek Ilan")
    print("-"*80)
    test_item_id = 3985048
    recommender.visualize_recommendations(test_item_id, top_n=5)

    # farkli pozisyon
    print("\n\nTEST 2: Farkli Pozisyon")
    print("-"*80)
    test_item_id_2 = 4028900
    recommender.visualize_recommendations(test_item_id_2, top_n=5)

    # batch test
    print("\n\nTEST 3: Toplu Oneri")
    print("-"*80)
    batch_item_ids = [3985048, 4027375, 4028900]
    batch_results = recommender.batch_recommend(batch_item_ids, top_n=3)

    for item_id, recs in batch_results.items():
        item_info = recommender.item_df[recommender.item_df['item_id'] == item_id].iloc[0]
        print(f"\nIlan {item_id} - {item_info['pozisyon_adi']}")
        for rec in recs:
            print(f"   {rec['rank']}. {rec['pozisyon_adi']}")
            print(f"      Benzerlik: {rec['similarity']:.3f}")

    # skor analizi
    print("\n\nTEST 4: Benzerlik Skor Analizi")
    print("-"*80)
    recommendations = recommender.recommend_jobs(3985048, top_n=10)

    print(f"\nTop 10 oneri icin benzerlik skorlari:")
    scores = [rec['similarity'] for rec in recommendations]
    print(f"   En yuksek benzerlik: {max(scores):.4f}")
    print(f"   En dusuk benzerlik: {min(scores):.4f}")
    print(f"   Ortalama benzerlik: {sum(scores)/len(scores):.4f}")

    # filtreleme testi
    print("\n\nTEST 5: Ayni Pozisyon Filtreleme")
    print("-"*80)
    test_id_3 = 4028900
    original = recommender.item_df[recommender.item_df['item_id'] == test_id_3].iloc[0]

    print(f"Orijinal Ilan: {original['pozisyon_adi']}")

    print("\nFiltre OLMADAN:")
    recs_no_filter = recommender.recommend_jobs(test_id_3, top_n=5, filter_same_position=False)
    for rec in recs_no_filter:
        print(f"   {rec['rank']}. {rec['pozisyon_adi']}")

    print("\nFiltre ILE:")
    recs_with_filter = recommender.recommend_jobs(test_id_3, top_n=5, filter_same_position=True)
    for rec in recs_with_filter:
        print(f"   {rec['rank']}. {rec['pozisyon_adi']}")

    print("\n\n" + "="*80)
    print("TUM TESTLER TAMAMLANDI")
    print("="*80)

    # index kaydetme
    print("\nFAISS Index Kaydetme")
    save_choice = input("\nFAISS index'i kaydetmek ister misiniz? (e/h): ")
    if save_choice.lower() == 'e':
        recommender.save_index('faiss_job_index.bin')
        print("Index kaydedildi")


if __name__ == "__main__":
    main()
