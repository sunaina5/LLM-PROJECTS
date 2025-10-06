'''Goal: Summarize long articles, news, or notes
Model: facebook/bart-large-cnn or t5-small
Tech: Hugging Face + Flask/Streamlit UI
What you learn: Tokenization, model inference, max length handling, decoding strategies (greedy vs beam search).'''

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


@dataclass
class DecodeConfig:
    strategy: str = "beam"  # "greedy" or "beam"
    num_beams: int = 4
    length_penalty: float = 1.0
    no_repeat_ngram_size: int = 3
    min_new_tokens: int = 40
    max_new_tokens: int = 160
    early_stopping: bool = True


class Summarizer:
    """Abstraction over BART/T5 with smart tokenization and long-text chunking."""

    def __init__(self, model_name: str = "facebook/bart-large-cnn", device: Optional[str] = None):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        # Model-specific settings
        # BART encoder budget is typically 1024; T5-small default is 512
        self.max_src_tokens = 1024 if "bart" in model_name else 512
        self.requires_prefix = "t5" in model_name  # T5 needs "summarize:" prefix

    def _prepare_inputs(self, text: str) -> Dict[str, torch.Tensor]:
        if self.requires_prefix and not text.lower().lstrip().startswith("summarize:"):
            text = f"summarize: {text}"
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=False,
            max_length=self.max_src_tokens,
        )
        return {k: v.to(self.device) for k, v in enc.items()}

    def summarize_once(self, text: str, cfg: DecodeConfig) -> str:
        inputs = self._prepare_inputs(text)
        gen_kwargs = {
            "no_repeat_ngram_size": cfg.no_repeat_ngram_size,
            "min_new_tokens": cfg.min_new_tokens,
            "max_new_tokens": cfg.max_new_tokens,
            "early_stopping": cfg.early_stopping,
        }
        if cfg.strategy == "beam":
            gen_kwargs.update({"num_beams": cfg.num_beams, "do_sample": False})
        else:  # greedy
            gen_kwargs.update({"num_beams": 1, "do_sample": False})

        # length_penalty applies to beam search models
        if cfg.strategy == "beam":
            gen_kwargs["length_penalty"] = cfg.length_penalty

        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, **gen_kwargs)
        summary = self.tokenizer.decode(out_ids[0], skip_special_tokens=True)
        return summary.strip()

    def _chunk_by_tokens(self, text: str, chunk_tokens: Optional[int] = None, overlap: int = 50) -> List[str]:
        """Split long text into token-aligned chunks for encoder budget. Adds small overlap to avoid boundary loss."""
        chunk_tokens = chunk_tokens or int(self.max_src_tokens * 0.9)
        enc = self.tokenizer(text, return_attention_mask=False, return_tensors=None)
        ids = enc["input_ids"]
        chunks = []
        i = 0
        while i < len(ids):
            j = min(i + chunk_tokens, len(ids))
            chunk_ids = ids[i:j]
            chunks.append(self.tokenizer.decode(chunk_ids, skip_special_tokens=True))
            if j == len(ids):
                break
            i = j - overlap  # step with overlap
            i = max(i, 0)
        return chunks

    def summarize_long(self, text: str, cfg: DecodeConfig,
                        chunk_tokens: Optional[int] = None,
                        overlap: int = 50,
                        two_pass: bool = True) -> str:
        """Handle arbitrarily long inputs via chunking; optional second-pass to compress chunk summaries."""
        # Fast path if text fits
        enc_len = len(self.tokenizer(text)["input_ids"])
        if enc_len <= self.max_src_tokens:
            return self.summarize_once(text, cfg)

        # 1) Chunking pass
        chunks = self._chunk_by_tokens(text, chunk_tokens=chunk_tokens, overlap=overlap)
        partial_summaries = [self.summarize_once(c, cfg) for c in chunks]
        merged = "\n".join(partial_summaries)

        if not two_pass:
            return merged

        # 2) Second-pass summarization over merged chunk summaries
        return self.summarize_once(merged, cfg)