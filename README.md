# Smart Product Intelligence

End-to-end deep learning capstone built on the **Amazon Reviews 2023** dataset
(McAuley Lab), focused on the **`All_Beauty`** category. One coherent dataset is
attacked with progressively more powerful tools — tabular MLPs, CNNs, embeddings,
transformers, LLMs with retrieval, and diffusion models — and the outputs are
combined into a single **Smart Product Assistant** (Gradio demo).

> **Guiding principle:** every predictive milestone first builds a simple
> baseline and then shows the deep model improves on it.

---

## Repository structure

```
smart-product-intelligence/
├── README.md
├── requirements.txt
├── .gitignore
├── data/                      # cached subsets + images + splits (gitignored)
├── artifacts/                 # saved models/embeddings for the demo (gitignored)
├── notebooks/
│   ├── 00_eda.ipynb                 # M0 — data prep & exploration
│   ├── 01_tabular_mlp.ipynb         # M1 — tabular MLP vs baseline
│   ├── 02_vision_cnn_transfer.ipynb # M2 — CNN vs transfer learning
│   ├── 03_text_embeddings.ipynb     # M3 — TF-IDF vs embeddings + semantic search
│   ├── 04_transformers.ipynb        # M4 — fine-tune DistilBERT
│   ├── 05_llm_rag_finetune.ipynb    # M5 — summariser, RAG Q&A, fine-tune
│   └── 06_diffusion.ipynb           # M6 — Stable Diffusion image generation
├── src/
│   ├── __init__.py
│   ├── data.py                # load / clean / join / split / image pipeline
│   ├── models.py              # baselines + Keras MLP/CNN builders
│   ├── utils.py               # seeding, plotting, missing-data report
│   └── llm.py                 # summariser + retrieval + grounded Q&A
├── app/
│   └── app.py                 # M7 — Gradio demo combining everything
└── report/
    └── final_report_template.md
```

---

## Setup

Runs on a free GPU tier (Google Colab / Kaggle) and locally.

```bash
git clone <your-repo-url> smart-product-intelligence
cd smart-product-intelligence
pip install -r requirements.txt
```

On Colab, every notebook's first code cell adds the repo root to `sys.path`, so
`from src import ...` works regardless of the working directory.

---

## How to run — in order

The notebooks share data and saved models, so run them **in sequence**:

1. **`00_eda.ipynb`** — builds cached tables + frozen **by-product** splits +
   cached images in `data/`. Run this first.
2. **`01_tabular_mlp.ipynb`** — predicts rating from tabular metadata; saves the
   regression model to `artifacts/`.
3. **`02_vision_cnn_transfer.ipynb`** — CNN vs MobileNetV2 on product images;
   saves the vision model.
4. **`03_text_embeddings.ipynb`** — TF-IDF vs embeddings + semantic search; saves
   product embeddings (reused by M5/M7).
5. **`04_transformers.ipynb`** — fine-tunes DistilBERT; compares to M3.
6. **`05_llm_rag_finetune.ipynb`** — summariser, grounded RAG Q&A, fine-tune.
7. **`06_diffusion.ipynb`** — Stable Diffusion hero/lifestyle images.
8. **`app/app.py`** — the integrated demo:
   ```bash
   python app/app.py
   ```
   It loads whatever artifacts exist and disables missing components gracefully.

The pipeline is also scriptable:
```python
from src import data as D
D.prepare_dataset()            # run once; caches to data/
D.load_prepared()              # reload cached tables later
```

---

## Design notes / pitfalls avoided

- **No data leakage** — splits partition unique `parent_asin` values; all reviews
  of a product stay in one split.
- **Images cached up front** in M0; training never fetches links live.
- **Rating imbalance** — classification milestones report **macro-F1**, not
  accuracy alone, with class weighting.
- **Baselines everywhere** — Dummy/Linear/Logistic/TF-IDF before every deep model.
- **Reproducible** — fixed seeds (`utils.set_global_seed`), frozen splits, cached
  artifacts; a fresh clone + `requirements.txt` + notebooks 00→06 regenerates
  everything.
