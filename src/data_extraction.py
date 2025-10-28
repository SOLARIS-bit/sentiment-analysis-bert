import os
import pandas as pd
from loguru import logger


def load_data(file_path: str, expected_columns=None) -> pd.DataFrame:
    logger.info(f"Attempting to load dataset from {file_path}")

    # Check if file exists
    if not os.path.exists(file_path):
        logger.error(f"File not found: {file_path}")
        raise FileNotFoundError(f"File not found: {file_path}")

    # Determine file type
    file_ext = os.path.splitext(file_path)[1].lower()
    try:
        if file_ext == ".csv":
            df = pd.read_csv(file_path)
        elif file_ext == ".json":
            df = pd.read_json(file_path, lines=True)
        else:
            logger.error(f"Unsupported file format: {file_ext}")
            raise ValueError(f"Unsupported file format: {file_ext}")
    except Exception as e:
        logger.exception(f"Error reading file {file_path}: {e}")
        raise ValueError(f"Could not read file: {e}")

    # Validate columns
    if expected_columns:
        missing = [col for col in expected_columns if col not in df.columns]
        if missing:
            logger.error(f"Missing columns in dataset: {missing}")
            raise ValueError(f"Missing columns in dataset: {missing}")

    logger.success(f"Dataset loaded successfully: {len(df)} rows, {len(df.columns)} columns")
    return df


if __name__ == "__main__":
    # Example usage
    try:
        dataset = load_data("data/raw/sentiment_data.csv", expected_columns=["text", "label"])
        print(dataset.head())
    except Exception as e:
        print(f"Error: {e}")

