# Smart Product Intelligence — Final Report

> Writing template. Run the notebooks, then fill each `‹…›` placeholder with your
> own numbers/figures and export to **`report/final_report.pdf`** (e.g. via
> *File → Print → Save as PDF*, or `pandoc final_report_template.md -o final_report.pdf`).

**Team:** ‹names›  •  **Category:** All_Beauty  •  **Repo:** ‹GitHub link›

## 1. Introduction
One-paragraph overview of the Smart Product Intelligence system and the dataset
subset used (‹N products›, ‹N reviews›, ‹N cached images›).

## 2. Milestone 0 — Data preparation
Joining strategy (reviews ↔ metadata on `parent_asin`), the **by-product** split
(train/val/test = ‹…/…/…›), image caching, and key data-quality findings
(broken links ‹%›, 5★ share ‹%›, duplicates ‹n›).

## 3. Milestone 1 — Tabular MLP
Baseline vs MLP results.

| model | RMSE | MAE | R² |
|---|---|---|---|
| Dummy (mean) | ‹…› | ‹…› | ‹…› |
| LinearRegression | ‹…› | ‹…› | ‹…› |
| MLP | ‹…› | ‹…› | ‹…› |

Error analysis: ‹where the model struggles›.

## 4. Milestone 2 — Computer vision
Small CNN vs MobileNetV2 transfer (accuracy, macro-F1, training time, params) and
the confusion matrix. Finding: ‹image is a weak/strong signal because…›.

## 5. Milestone 3 — Text & embeddings
TF-IDF vs learned embeddings (accuracy / macro-F1); semantic-search examples;
t-SNE observation.

## 6. Milestone 4 — Transformers
DistilBERT vs the M3 models (macro-F1, latency). When is the transformer's extra
cost justified? ‹answer›.

## 7. Milestone 5 — LLMs, RAG & fine-tuning
Summariser sample output; grounded vs ungrounded Q&A and the hallucination/overlap
finding; zero-shot vs fine-tuned ROUGE-L (‹…› → ‹…›).

## 8. Milestone 6 — Diffusion
Sample generations and observed failure modes; where generation adds real value.

## 9. Milestone 7 — Integrated demo
Screenshot(s) of the Gradio app and how the components combine.

## 10. Reproducibility & limitations
Confirm a fresh clone + `requirements.txt` + notebooks 00→06 in order regenerate
all artifacts. Note compute caps and any shortcuts taken.
