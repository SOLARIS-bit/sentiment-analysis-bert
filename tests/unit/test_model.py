"""
Unit tests for model.py
"""

import pytest
import torch
from src.model import SentimentDataset, fine_tune_model


@pytest.fixture
def dummy_encodings():
    return {
        "input_ids": [[101, 2009, 2003, 2204, 102], [101, 2023, 2003, 2919, 102]],
        "attention_mask": [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]]
    }


@pytest.fixture
def dummy_labels():
    return [1, 0]


def test_sentiment_dataset(dummy_encodings, dummy_labels):
    dataset = SentimentDataset(dummy_encodings, dummy_labels)
    assert len(dataset) == 2
    sample = dataset[0]
    assert "input_ids" in sample
    assert "labels" in sample
    assert torch.is_tensor(sample["input_ids"])
    assert torch.is_tensor(sample["labels"])


@pytest.mark.slow
def test_fine_tune_model_runs(dummy_encodings, dummy_labels, tmp_path):
    trainer = fine_tune_model(
        dummy_encodings,
        dummy_encodings,
        dummy_labels,
        dummy_labels,
        model_name="bert-base-uncased",
        output_dir=str(tmp_path),
        epochs=1
    )
    assert trainer.model is not None
