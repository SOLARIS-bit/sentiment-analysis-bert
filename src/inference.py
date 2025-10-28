import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from loguru import logger


def load_model(model_path: str, model_name: str = "bert-base-uncased"):
    logger.info(f"Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    logger.success("Model and tokenizer loaded successfully.")
    return tokenizer, model


def predict_sentiment(text: str, tokenizer, model, device: str = None):
    if not text or not isinstance(text, str):
        raise ValueError("Input text must be a non-empty string.")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Tokenize input
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    inputs = {key: val.to(device) for key, val in inputs.items()}

    # Run inference
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        pred_label = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred_label].item()

    sentiment = "Positive" if pred_label == 1 else "Negative"
    logger.info(f"Prediction: {sentiment} ({confidence:.2f})")

    return {
        "text": text,
        "predicted_label": sentiment,
        "confidence": round(confidence, 3)
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run BERT Sentiment Inference")
    parser.add_argument("--text", type=str, required=True, help="Text to analyze")
    parser.add_argument("--model_path", type=str, default="./models", help="Path to fine-tuned model")
    args = parser.parse_args()

    tokenizer, model = load_model(args.model_path)
    result = predict_sentiment(args.text, tokenizer, model)
    print(result)
