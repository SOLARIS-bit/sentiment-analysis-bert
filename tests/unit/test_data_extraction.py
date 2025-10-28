import os
import pytest
import pandas as pd
from src.data_extraction import load_data


@pytest.fixture
def sample_csv(tmp_path):
    # Create a small sample dataset
    data = pd.DataFrame({
        "text": ["I love this!", "This is bad."],
        "label": ["positive", "negative"]
    })
    file_path = tmp_path / "sample.csv"
    data.to_csv(file_path, index=False)
    return str(file_path)


def test_load_data_valid_csv(sample_csv):
    df = load_data(sample_csv, expected_columns=["text", "label"])
    assert not df.empty
    assert list(df.columns) == ["text", "label"]


def test_load_data_missing_file():
    with pytest.raises(FileNotFoundError):
        load_data("non_existent.csv")


def test_load_data_invalid_format(tmp_path):
    fake_file = tmp_path / "data.txt"
    fake_file.write_text("unsupported format")
    with pytest.raises(ValueError):
        load_data(str(fake_file))


def test_load_data_missing_columns(sample_csv):
    with pytest.raises(ValueError):
        load_data(sample_csv, expected_columns=["text", "sentiment"])
