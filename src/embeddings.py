import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
import re
import pickle
from loguru import logger

logger.add("embeddings.log", rotation="10 MB", level="INFO")


def create_embeddings(df, column_name, model_name='dbmdz/bert-base-turkish-cased'):
    """
    DataFrame'den belirtilen kolonu kullanarak embeddings olusturur ve pickle ile kaydeder.
    """

    if column_name not in df.columns:
        raise ValueError(f"Kolon '{column_name}' dataframe'de bulunamadi!")

    print(f"Model yukleniyor: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    print(f"Islenecek satir: {len(df)}, Kolon: {column_name}")

    def clean_text(text):
        if not isinstance(text, str):
            return ""

        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'\+?90?[\s-]?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}', '', text)
        text = re.sub(r'[!?.]{2,}', '.', text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^a-zA-ZçÇğĞıİöÖşŞüÜ0-9\s.,!?-]', '', text)

        return text.strip()

    embeddings_list = []
    total = len(df)

    for idx, text in enumerate(df[column_name]):
        cleaned_text = clean_text(str(text))

        if not cleaned_text:
            embeddings_list.append(np.zeros(768))
            continue

        inputs = tokenizer(
            cleaned_text,
            return_tensors='pt',
            max_length=512,
            truncation=True,
            padding='max_length'
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy().squeeze()
        embeddings_list.append(embedding)

        if (idx + 1) % 100 == 0 or (idx + 1) == total:
            print(f"Islenen: {idx + 1}/{total} ({((idx + 1) / total * 100):.1f}%)")

    embeddings_array = np.array(embeddings_list)

    print(f"Embedding olusturma tamamlandi - Shape: {embeddings_array.shape}")

    output_filename = f"{column_name}_embeddings.pkl"

    with open(output_filename, 'wb') as f:
        pickle.dump(embeddings_array, f)

    logger.info(f"Embeddings kaydedildi: {output_filename}, Shape: {embeddings_array.shape}")

    return embeddings_array


if __name__ == "__main__":
    item_df = pd.read_csv('item_information.csv')

    pozisyon_embeddings = create_embeddings(item_df, 'pozisyon_adi')
    item_id_aciklama_embeddings = create_embeddings(item_df, 'item_id_aciklama')