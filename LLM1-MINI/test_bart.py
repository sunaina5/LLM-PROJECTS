from transformers import BartForConditionalGeneration, BartTokenizer

# This will auto-download on first run (~1.6 GB)
model_name = "facebook/bart-large-cnn"
tokenizer = BartTokenizer.from_pretrained(model_name)
model = BartForConditionalGeneration.from_pretrained(model_name)

print("✅ Model downloaded and loaded successfully!")