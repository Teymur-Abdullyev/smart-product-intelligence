"""
llm.py
======
Lightweight wrappers around a small open instruction model (Flan-T5) plus a
sentence-transformer encoder, providing the two Milestone-5 features:

  * ``summarize_reviews`` -> structured pros/cons from a product's reviews
  * ``answer_question``   -> grounded (RAG) or ungrounded buyer Q&A

Both the M5 notebook and the M7 Gradio app import from here so the behaviour is
defined once. All heavy libraries are imported lazily inside the loaders.
"""
from __future__ import annotations

from typing import List

import numpy as np

DEFAULT_GEN_MODEL = "google/flan-t5-base"
DEFAULT_EMB_MODEL = "all-MiniLM-L6-v2"


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_generator(model_name: str = DEFAULT_GEN_MODEL):
    """Return a text2text-generation pipeline for a small open LLM."""
    from transformers import pipeline

    return pipeline("text2text-generation", model=model_name)


def load_encoder(model_name: str = DEFAULT_EMB_MODEL):
    """Return a sentence-transformer encoder (for retrieval)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _pack_reviews(reviews: List[str], max_chars: int = 2000, max_reviews: int = 15) -> str:
    """Join a capped set of reviews into a compact bullet list (context budget)."""
    cleaned = [r.strip() for r in reviews if r and r.strip()][:max_reviews]
    out, total = [], 0
    for r in cleaned:
        snippet = r[:300]
        if total + len(snippet) > max_chars:
            break
        out.append(f"- {snippet}")
        total += len(snippet)
    return "\n".join(out)


def retrieve(question: str, candidate_texts: List[str], encoder, k: int = 4) -> List[str]:
    """Return the top-k reviews most relevant to ``question`` by cosine similarity."""
    if not candidate_texts:
        return []
    q = encoder.encode([question], normalize_embeddings=True)[0]
    emb = np.asarray(encoder.encode(candidate_texts, normalize_embeddings=True))
    sims = emb @ q
    idx = np.argsort(-sims)[: min(k, len(candidate_texts))]
    return [candidate_texts[i] for i in idx]


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def summarize_reviews(reviews: List[str], generator, max_new_tokens: int = 160) -> str:
    """Condense a product's reviews into bullet-point pros and cons."""
    context = _pack_reviews(reviews)
    prompt = (
        "Summarize the customer reviews below into clear bullet-point PROS and CONS "
        "for this product. Only use information present in the reviews.\n\n"
        f"Reviews:\n{context}\n\nPros and Cons:"
    )
    out = generator(prompt, max_new_tokens=max_new_tokens, do_sample=False)
    return out[0]["generated_text"].strip()


def answer_question(
    question: str,
    product_reviews: List[str],
    encoder,
    generator,
    grounded: bool = True,
    k: int = 4,
    max_new_tokens: int = 120,
) -> str:
    """Answer a buyer question, optionally grounded in retrieved reviews (RAG)."""
    if grounded:
        ctx = retrieve(question, product_reviews, encoder, k=k)
        context = "\n".join(f"- {c[:300]}" for c in ctx)
        prompt = (
            "Answer the buyer's question using ONLY the reviews provided. "
            "If the reviews do not contain the answer, say you don't know.\n\n"
            f"Reviews:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
    else:
        prompt = f"Question: {question}\nAnswer:"
    out = generator(prompt, max_new_tokens=max_new_tokens, do_sample=False)
    return out[0]["generated_text"].strip()
