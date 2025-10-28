import re
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from loguru import logger


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)  # Remove URLs
    text = re.sub(r"@\w+", "", text)            # Remove mentions
    text = re.sub(r"[^a-z\s']", "", text)       # Keep only letters and spaces
    text = re.sub(r"\s+", " ", text).strip()    # Remove extra spaces

    return text


def preprocess_data(df: pd.DataFrame, tokenizer_name="bert-base-uncased", test_size=0.2, max_length=128):
    logger.info("Starting data preprocessing...")

    # Validate input
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("DataFrame must contain 'text' and 'label' columns")

    # Clean text
    df["clean_text"] = df["text"].apply(clean_text)

    # Split data
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df["clean_text"].tolist(),
        df["label"].tolist(),
        test_size=test_size,
        random_state=42,
        stratify=df["label"]
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Tokenize text
    train_encodings = tokenizer(
        train_texts,
        truncation=True,
        padding=True,
        max_length=max_length
    )
    val_encodings = tokenizer(
        val_texts,
        truncation=True,
        padding=True,
        max_length=max_length
    )

    logger.success(f"Data processed successfully. Train size: {len(train_texts)}, Validation size: {len(val_texts)}")

    return {
        "train_encodings": train_encodings,
        "val_encodings": val_encodings,
        "train_labels": train_labels,
        "val_labels": val_labels
    }


if __name__ == "__main__":
    # Example usage
    sample_data = pd.DataFrame({
        "text": ["I love this product!", "This is terrible..."],
        "label": [1, 0]
    })

    result = preprocess_data(sample_data)
    print("Train Encodings keys:", result["train_encodings"].keys())

