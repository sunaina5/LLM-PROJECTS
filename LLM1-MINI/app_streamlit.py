# app_streamlit.py
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/summarize"  # <- use 127.0.0.1, not localhost

st.set_page_config(page_title="Long Article Summarizer", layout="wide")
st.title("📰 Long Article Summarizer (BART/T5) — API mode")

with st.sidebar:
    model_name = st.selectbox("Model", ["facebook/bart-large-cnn", "t5-small"], index=0)
    strategy = st.radio("Decoding strategy", ["beam", "greedy"], index=0)
    num_beams = st.slider("num_beams (beam only)", 2, 8, 4)
    length_penalty = st.slider("length_penalty (beam)", 0.6, 2.0, 1.0, 0.1)
    no_repeat_ngram_size = st.slider("no_repeat_ngram_size", 1, 6, 3)
    min_new_tokens = st.slider("min_new_tokens", 10, 200, 40, 5)
    max_new_tokens = st.slider("max_new_tokens", 32, 512, 160, 8)
    early_stopping = st.checkbox("early_stopping", value=True)
    two_pass = st.checkbox("Two-pass summarization (server auto-handles long text)", value=True)

text = st.text_area("Paste your article / notes", height=300)

if st.button("Summarize"):
    if not text.strip():
        st.warning("Please paste some text.")
    else:
        with st.spinner("Calling API..."):
            payload = {
                "text": text,
                "model": model_name,
                "strategy": strategy,
                "num_beams": num_beams,
                "length_penalty": length_penalty,
                "no_repeat_ngram_size": no_repeat_ngram_size,
                "min_new_tokens": min_new_tokens,
                "max_new_tokens": max_new_tokens,
                "early_stopping": early_stopping,
                "two_pass": two_pass,  # server ignores safely
            }
            try:
                r = requests.post(API_URL, json=payload, timeout=120)
                r.raise_for_status()
                data = r.json()
                st.subheader("Summary")
                st.write(data["summary"])
                c1, c2 = st.columns(2)
                c1.metric("Input tokens", data.get("input_tokens", "-"))
                c2.metric("Encoder budget", data.get("encoder_budget", "-"))
                st.download_button("Download summary.txt", data["summary"], file_name="summary.txt")
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach API at 127.0.0.1:8000. Did you start the Flask server?")
            except requests.exceptions.HTTPError as e:
                st.error(f"API error {r.status_code}: {r.text}")
            except Exception as e:
                st.error(f"Unexpected error: {e}")