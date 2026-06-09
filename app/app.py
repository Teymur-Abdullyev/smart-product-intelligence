"""
app.py — Milestone 7: Smart Product Assistant
=============================================
Combines every earlier milestone into one Gradio demo. For a selected product it
produces:

  * a predicted rating            (M1 — tabular MLP)
  * a quality tier from its image  (M2 — vision model)
  * semantically similar products  (M3 — embeddings)
  * a pros/cons summary + grounded Q&A  (M5 — LLM + RAG)
  * an optional generated hero image    (M6 — diffusion)

This milestone *assembles* the saved outputs of earlier notebooks; it trains no
new models. Components whose artifacts are missing are disabled gracefully, so
the app still launches if you have only run some of the notebooks.

Run (from the repo root, after running notebooks 00–06):
    python app/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import gradio as gr

# Make `from src import ...` work when launched from anywhere in the repo.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data as D, models as M, llm as L  # noqa: E402

ART = D.ARTIFACT_DIR


# --------------------------------------------------------------------------- #
# Lazy, fault-tolerant loading of artifacts
# --------------------------------------------------------------------------- #
class Registry:
    """Holds models/data loaded once; each loader degrades gracefully."""

    def __init__(self):
        self.product_df = None
        self.reviews_df = None
        self.tab_model = None
        self.tab_bundle = None
        self.vision_model = None
        self.vision_labels = None
        self.prod_emb = None
        self.index_df = None
        self.encoder = None
        self.generator = None
        self.status = {}
        self._load_all()

    def _try(self, name, fn):
        try:
            fn()
            self.status[name] = "ok"
        except Exception as e:  # pragma: no cover
            self.status[name] = f"unavailable ({type(e).__name__})"

    def _load_all(self):
        def _data():
            self.product_df, self.reviews_df = D.load_prepared()
        self._try("data", _data)

        def _tab():
            import tensorflow as tf
            import joblib
            self.tab_model = tf.keras.models.load_model(ART / "tabular_mlp_reg.keras")
            self.tab_bundle = joblib.load(ART / "tabular_preprocessor.joblib")
        self._try("M1 tabular", _tab)

        def _vision():
            import tensorflow as tf
            self.vision_model = tf.keras.models.load_model(ART / "vision_model.keras")
            self.vision_labels = json.loads((ART / "vision_labels.json").read_text())
        self._try("M2 vision", _vision)

        def _emb():
            self.prod_emb = np.load(ART / "product_embeddings.npy")
            self.index_df = pd.read_parquet(ART / "product_index.parquet")
            self.encoder = L.load_encoder()
        self._try("M3 embeddings", _emb)

        def _gen():
            self.generator = L.load_generator()
        self._try("M5 LLM", _gen)


REG = Registry()


# --------------------------------------------------------------------------- #
# Per-feature functions
# --------------------------------------------------------------------------- #
def product_choices():
    if REG.index_df is not None:
        df = REG.index_df
    elif REG.product_df is not None:
        df = REG.product_df.rename(columns={"product_title": "product_title"})
    else:
        return []
    titles = df["product_title"].fillna("(no title)").astype(str).str.slice(0, 70)
    return [f"{i} :: {t}" for i, t in zip(df["parent_asin"], titles)]


def _pid_from_choice(choice: str) -> str:
    return choice.split(" :: ", 1)[0] if choice else ""


def predict_rating(pid: str) -> str:
    if REG.tab_model is None or REG.product_df is None:
        return "M1 model not available — run 01_tabular_mlp.ipynb first."
    row = REG.product_df[REG.product_df["parent_asin"] == pid]
    if row.empty:
        return "Product not found in tabular table."
    cols = REG.tab_bundle["num"] + REG.tab_bundle["cat"]
    X = REG.tab_bundle["preprocessor"].transform(row[cols])
    X = np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)
    pred = float(REG.tab_model.predict(X, verbose=0).ravel()[0])
    actual = float(row["average_rating"].iloc[0])
    return f"Predicted average rating: **{pred:.2f}** / 5  (actual on file: {actual:.2f})"


def predict_image_tier(pid: str):
    if REG.vision_model is None or REG.product_df is None:
        return None, "M2 model not available — run 02_vision_cnn_transfer.ipynb first."
    row = REG.product_df[REG.product_df["parent_asin"] == pid]
    if row.empty or pd.isna(row["image_path"].iloc[0]):
        return None, "No cached image for this product."
    path = row["image_path"].iloc[0]
    img = D.decode_image(path).numpy()
    probs = REG.vision_model.predict(img[None, ...], verbose=0)[0]
    tier = REG.vision_labels[int(np.argmax(probs))]
    return path, f"Predicted quality tier from image: **{tier}**"


def similar_products(pid: str, k: int = 5) -> str:
    if REG.prod_emb is None:
        return "M3 embeddings not available — run 03_text_embeddings.ipynb first."
    idmap = {p: i for i, p in enumerate(REG.index_df["parent_asin"])}
    if pid not in idmap:
        return "Product not in the embedding index."
    i = idmap[pid]
    sims = REG.prod_emb @ REG.prod_emb[i]
    order = [j for j in np.argsort(-sims) if j != i][:k]
    rows = REG.index_df.iloc[order]
    return "\n".join(
        f"- {t[:70]}  (rating {r:.1f}, score {sims[j]:.2f})"
        for j, t, r in zip(order, rows["product_title"], rows["average_rating"])
    )


def _product_reviews(pid: str):
    if REG.reviews_df is None:
        return []
    return REG.reviews_df.loc[REG.reviews_df["parent_asin"] == pid, "review_full"].tolist()


def summarize(pid: str) -> str:
    if REG.generator is None:
        return "M5 LLM not available — install transformers / run 05_llm_rag_finetune.ipynb."
    reviews = _product_reviews(pid)
    if not reviews:
        return "No reviews for this product."
    return L.summarize_reviews(reviews, REG.generator)


def ask(pid: str, question: str) -> str:
    if REG.generator is None or REG.encoder is None:
        return "M5/M3 not available — run notebooks 03 and 05 first."
    reviews = _product_reviews(pid)
    if not reviews:
        return "No reviews to ground the answer."
    return L.answer_question(question, reviews, REG.encoder, REG.generator, grounded=True)


def generate_hero(pid: str):
    """Optional M6 hero-image generation (loads diffusion lazily)."""
    if REG.product_df is None:
        return None, "Data not available."
    row = REG.product_df[REG.product_df["parent_asin"] == pid]
    if row.empty:
        return None, "Product not found."
    try:
        import torch
        from diffusers import AutoPipelineForText2Image
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        pipe = AutoPipelineForText2Image.from_pretrained(
            "stabilityai/sd-turbo", torch_dtype=dtype
        ).to(device)
        base = f"{row['product_title'].iloc[0]}. {str(row['description_text'].iloc[0])[:160]}"
        prompt = (f"professional e-commerce product photo of {base}, studio lighting, "
                  f"clean background, high detail")
        img = pipe(prompt=prompt, num_inference_steps=2, guidance_scale=0.0).images[0]
        return img, "Generated hero image (sd-turbo)."
    except Exception as e:
        return None, f"Diffusion unavailable: {type(e).__name__} — {e}"


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def build_ui():
    choices = product_choices()
    status_md = "  •  ".join(f"**{k}**: {v}" for k, v in REG.status.items())

    with gr.Blocks(title="Smart Product Assistant") as demo:
        gr.Markdown("# 🛍️ Smart Product Assistant")
        gr.Markdown(f"Component status — {status_md}")

        product = gr.Dropdown(choices=choices, label="Select a product",
                              value=choices[0] if choices else None)

        with gr.Row():
            with gr.Column():
                rating_out = gr.Markdown(label="Predicted rating")
                img_out = gr.Image(label="Product image", height=220)
                tier_out = gr.Markdown()
                sim_out = gr.Markdown(label="Similar products")
            with gr.Column():
                summary_out = gr.Markdown(label="Pros & Cons")
                question = gr.Textbox(label="Ask a question about this product",
                                      value="Is this good for sensitive skin?")
                answer_out = gr.Markdown()
                hero_btn = gr.Button("Generate hero image (M6, slow)")
                hero_out = gr.Image(label="Generated hero image", height=220)
                hero_status = gr.Markdown()

        def analyze(choice):
            pid = _pid_from_choice(choice)
            img_path, tier = predict_image_tier(pid)
            return (predict_rating(pid), img_path, tier,
                    similar_products(pid), summarize(pid))

        product.change(analyze, inputs=product,
                       outputs=[rating_out, img_out, tier_out, sim_out, summary_out])
        question.submit(lambda c, q: ask(_pid_from_choice(c), q),
                        inputs=[product, question], outputs=answer_out)
        hero_btn.click(lambda c: generate_hero(_pid_from_choice(c)),
                       inputs=product, outputs=[hero_out, hero_status])

    return demo


if __name__ == "__main__":
    build_ui().launch()
