import pytest
import pandas as pd
from src.data_processing import clean_text, preprocess_data


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "text": ["I LOVE this MOVIE!!!", "Terrible :( http://badmovie.com"],
        "label": [1, 0]
    })


def test_clean_text_basic():
    text = "This MOVIE is AWESOME!!! #cool"
    cleaned = clean_text(text)
    assert cleaned == "this movie is awesome"


def test_clean_text_handles_non_string():
    assert clean_text(None) == ""
    assert clean_text(12345) == ""


def test_preprocess_data_structure(sample_df):
    result = preprocess_data(sample_df, test_size=0.5)
    assert "train_encodings" in result
    assert "val_encodings" in result
    assert "train_labels" in result
    assert len(result["train_labels"]) > 0


def test_preprocess_data_invalid_columns():
    bad_df = pd.DataFrame({"text": ["hello"], "category": [1]})
    with pytest.raises(ValueError):
        preprocess_data(bad_df)
