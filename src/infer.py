import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Define the model ID from the Hugging Face Hub
MODEL_ID = "serverdaun/emotion-distilbert-finetuned"

# Map generic labels to human-readable names
EMOTION_LABELS = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}

# Load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)


# Predict the emotion of the text
def predict(text: str):
    batch = tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**batch).logits
        probs = logits.softmax(-1).squeeze()
        idx = int(probs.argmax())
    return EMOTION_LABELS[idx], probs


# Print the predictions
def print_predictions(text: str):
    """Print human readable predictions with labels and probabilities."""
    label, probs = predict(text)

    print(f"Text: {text}")
    print(f"Predicted: {label}")
    print("\nAll probabilities:")
    for i, prob in enumerate(probs):
        label_name = EMOTION_LABELS[i]
        print(f"{label_name}: {prob:.4f}")


if __name__ == "__main__":
    text = " ".join(sys.argv[1:])
    if not text:
        print("Usage: python infer.py 'your text here'")
        sys.exit(1)
    print_predictions(text)
