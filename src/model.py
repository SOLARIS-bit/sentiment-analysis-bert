import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from loguru import logger


class SentimentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def fine_tune_model(train_encodings, val_encodings, train_labels, val_labels,
                    model_name="bert-base-uncased", output_dir="./models", num_labels=2, epochs=2):
    logger.info("Initializing BERT model and datasets...")

    # Create PyTorch datasets
    train_dataset = SentimentDataset(train_encodings, train_labels)
    val_dataset = SentimentDataset(val_encodings, val_labels)

    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=epochs,
        weight_decay=0.01,
        logging_dir=f"{output_dir}/logs",
        logging_steps=10,
        report_to="none"  # Avoid W&B or other integrations
    )

    # Define trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=AutoTokenizer.from_pretrained(model_name)
    )

    logger.info("Starting fine-tuning...")
    trainer.train()
    logger.success("Training complete. Saving model...")

    trainer.save_model(output_dir)
    logger.success(f"Model saved successfully to {output_dir}")

    return trainer


if __name__ == "__main__":
    logger.info("Running example training pipeline...")

    from src.data_processing import preprocess_data
    import pandas as pd

    df = pd.DataFrame({
        "text": ["I love this!", "This is awful."],
        "label": [1, 0]
    })

    processed = preprocess_data(df)
    trainer = fine_tune_model(
        processed["train_encodings"],
        processed["val_encodings"],
        processed["train_labels"],
        processed["val_labels"],
        epochs=1
    )
