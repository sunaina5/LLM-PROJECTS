# api_flask.py
from flask import Flask, request, jsonify
from summarizer import Summarizer, DecodeConfig

app = Flask(__name__)
_summarizers = {}

def get_summarizer(model_name: str) -> Summarizer:
    if model_name not in _summarizers:
        _summarizers[model_name] = Summarizer(model_name)
    return _summarizers[model_name]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/summarize")
def summarize():
    data = request.get_json(force=True)
    text = data.get("text", "")
    model_name = data.get("model", "facebook/bart-large-cnn")
    cfg = DecodeConfig(
        strategy=data.get("strategy", "beam"),
        num_beams=int(data.get("num_beams", 4)),
        length_penalty=float(data.get("length_penalty", 1.0)),
        no_repeat_ngram_size=int(data.get("no_repeat_ngram_size", 3)),
        min_new_tokens=int(data.get("min_new_tokens", 40)),
        max_new_tokens=int(data.get("max_new_tokens", 160)),
        early_stopping=bool(data.get("early_stopping", True)),
    )

    if not text.strip():
        return jsonify({"error": "text is required"}), 400

    s = get_summarizer(model_name)
    tokenized_len = len(s.tokenizer(text)["input_ids"])
    if tokenized_len <= s.max_src_tokens:
        summary = s.summarize_once(text, cfg)
    else:
        summary = s.summarize_long(text, cfg)

    return jsonify({
        "summary": summary,
        "model": model_name,
        "input_tokens": tokenized_len,
        "encoder_budget": s.max_src_tokens,
        "config": cfg.__dict__,
    })

if __name__ == "__main__":
    # Bind to IPv4; Streamlit will call 127.0.0.1
    app.run(host="127.0.0.1", port=8000, debug=True, threaded=True)