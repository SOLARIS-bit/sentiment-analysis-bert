"""
Unit tests for inference.py
"""

import pytest
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.inference import predict_sentiment


@pytest.fixture
def mock_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased")
    return tokenizer, model


def test_predict_sentiment_valid_input(mock_model_and_tokenizer):
    tokenizer, model = mock_model_and_tokenizer
    result = predict_sentiment("I love this!", tokenizer, model, device="cpu")

    assert isinstance(result, dict)
    assert "text" in result
    assert "predicted_label" in result
    assert result["predicted_label"] in ["Positive", "Negative"]
    assert 0 <= result["confidence"] <= 1


def test_predict_sentiment_invalid_input(mock_model_and_tokenizer):
    tokenizer, model = mock_model_and_tokenizer
    with pytest.raises(ValueError):
        predict_sentiment("", tokenizer, model)
