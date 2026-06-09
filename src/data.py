"""
data.py
=======
Data loading, cleaning, joining, splitting and image-caching utilities for the
Smart Product Intelligence capstone (Amazon Reviews 2023 -- All_Beauty).

Every milestone imports from this module so the data pipeline lives in exactly
one place. The two entry points you will use most often are:

    prepare_dataset(...)   -> run the full Milestone-0 pipeline once and cache it
    load_prepared(...)     -> reload the cached product/review tables + splits

The split is done **by product** (parent_asin), never by individual review,
to prevent leakage between train/val/test.
"""
from __future__ import annotations

import hashlib
import json
import re
from io import BytesIO
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Constants & paths
# --------------------------------------------------------------------------- #
CATEGORY = "All_Beauty"
DATASET_ID = "McAuley-Lab/Amazon-Reviews-2023"
SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
SPLIT_DIR = DATA_DIR / "splits"
CACHE_DIR = DATA_DIR / "cache"

# Image preference order when several resolutions are available.
_IMG_PREFERENCE = ("large", "hi_res", "thumb")
_PRICE_RE = re.compile(r"[-+]?\d*\.?\d+")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_raw(
    category: str = CATEGORY,
    max_reviews: Optional[int] = 80_000,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw reviews + item metadata from Hugging Face as pandas frames.

    Parameters
    ----------
    category : str
        Amazon-Reviews-2023 category config name, e.g. ``"All_Beauty"``.
    max_reviews : int | None
        Cap the number of reviews (sampled reproducibly) to keep the project
        inside a free-GPU budget. ``None`` keeps everything.
    seed : int
        Random seed for the review subsample.
    """
    from datasets import load_dataset  # heavy import kept local

    reviews = load_dataset(
        DATASET_ID, f"raw_review_{category}", split="full", trust_remote_code=True
    )
    meta = load_dataset(
        DATASET_ID, f"raw_meta_{category}", split="full", trust_remote_code=True
    )

    reviews_df = reviews.to_pandas()
    meta_df = meta.to_pandas()

    if max_reviews is not None and len(reviews_df) > max_reviews:
        reviews_df = reviews_df.sample(n=max_reviews, random_state=seed).reset_index(
            drop=True
        )

    return reviews_df, meta_df


# --------------------------------------------------------------------------- #
# Field-level helpers
# --------------------------------------------------------------------------- #
def parse_price(value) -> float:
    """Convert a messy price string (``"$12.99"``, ``"None"``, ``"$10 - $20"``)
    into a float. Returns ``np.nan`` when no number is present."""
    if value is None:
        return np.nan
    s = str(value).strip().lower()
    if s in ("", "none", "nan"):
        return np.nan
    s = s.replace(",", "")
    match = _PRICE_RE.search(s)
    if not match:
        return np.nan
    try:
        return float(match.group())
    except ValueError:
        return np.nan


def join_list(value) -> str:
    """Flatten a list/array of strings into one space-joined string."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, np.ndarray)):
        return " ".join(str(t) for t in value if t is not None and str(t) != "")
    return str(value)


def extract_image_url(images, prefer: Iterable[str] = _IMG_PREFERENCE) -> Optional[str]:
    """Return one representative image URL from a metadata ``images`` field.

    Handles both shapes the dataset can take after ``to_pandas()``:
      * dict-of-lists  -> ``{"large": [...], "hi_res": [...], ...}``
      * list-of-dicts  -> ``[{"large": url, "hi_res": url, ...}, ...]``
    """
    if images is None:
        return None

    # Case 1: dict-of-lists
    if isinstance(images, dict):
        for key in prefer:
            vals = images.get(key)
            if vals is not None and len(vals) > 0 and vals[0]:
                return str(vals[0])
        return None

    # Case 2: list / array
    if isinstance(images, (list, tuple, np.ndarray)) and len(images) > 0:
        first = images[0]
        if isinstance(first, dict):
            for key in prefer:
                if first.get(key):
                    return str(first[key])
        elif isinstance(first, str) and first:
            return first
    return None


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def clean_meta(meta_df: pd.DataFrame) -> pd.DataFrame:
    """Clean item metadata into a tidy, product-level frame keyed by parent_asin."""
    df = meta_df.copy()

    df["price_clean"] = df["price"].apply(parse_price)
    df["image_url"] = df["images"].apply(extract_image_url)
    df["description_text"] = df["description"].apply(join_list)
    df["features_text"] = df["features"].apply(join_list)
    df["n_features"] = df["features"].apply(
        lambda x: len(x) if isinstance(x, (list, tuple, np.ndarray)) else 0
    )
    df["product_title"] = df["title"].fillna("").astype(str)
    df["main_category"] = df["main_category"].fillna("Unknown").astype(str)
    df["store"] = df["store"].fillna("Unknown").astype(str)
    df["average_rating"] = pd.to_numeric(df["average_rating"], errors="coerce")
    df["rating_number"] = pd.to_numeric(df["rating_number"], errors="coerce").fillna(0).astype(int)

    keep = [
        "parent_asin", "product_title", "main_category", "store",
        "average_rating", "rating_number", "price_clean", "image_url",
        "description_text", "features_text", "n_features",
    ]
    return (
        df[keep]
        .dropna(subset=["parent_asin"])
        .drop_duplicates("parent_asin")
        .reset_index(drop=True)
    )


def clean_reviews(reviews_df: pd.DataFrame) -> pd.DataFrame:
    """Clean review-level data and engineer simple text features."""
    df = reviews_df.copy()

    df["review_text"] = df["text"].fillna("").astype(str)
    df["review_title"] = df["title"].fillna("").astype(str)
    df["review_full"] = (df["review_title"] + ". " + df["review_text"]).str.strip()
    df["review_len_words"] = df["review_text"].str.split().apply(len)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    if "helpful_vote" in df.columns:
        df["helpful_vote"] = (
            pd.to_numeric(df["helpful_vote"], errors="coerce").fillna(0).astype(int)
        )
    else:
        df["helpful_vote"] = 0

    if "verified_purchase" in df.columns:
        df["verified_purchase"] = df["verified_purchase"].fillna(False).astype(bool)
    else:
        df["verified_purchase"] = False

    df = df.dropna(subset=["rating", "parent_asin"]).reset_index(drop=True)
    return df


def build_product_table(
    reviews_clean: pd.DataFrame, meta_clean: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate review statistics per product and join with metadata.

    The resulting frame has one row per product (parent_asin) and is the input
    for the tabular milestone (M1). ``average_rating`` (from metadata) is the
    prediction target; review-derived rating columns are kept for EDA only and
    must be excluded from M1 features to avoid leakage.
    """
    agg = (
        reviews_clean.groupby("parent_asin")
        .agg(
            n_reviews=("rating", "size"),
            mean_review_rating=("rating", "mean"),
            std_review_rating=("rating", "std"),
            total_helpful=("helpful_vote", "sum"),
            mean_review_len=("review_len_words", "mean"),
            verified_share=("verified_purchase", "mean"),
        )
        .reset_index()
    )
    prod = meta_clean.merge(agg, on="parent_asin", how="inner")
    prod["std_review_rating"] = prod["std_review_rating"].fillna(0.0)
    return prod.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Splitting (by product, leakage-free)
# --------------------------------------------------------------------------- #
def make_product_splits(
    product_ids: Iterable[str],
    seed: int = SEED,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> tuple[set, set, set]:
    """Partition unique product ids into train/val/test sets reproducibly."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(set(product_ids)))
    rng.shuffle(ids)
    n = len(ids)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    test_ids = set(ids[:n_test].tolist())
    val_ids = set(ids[n_test : n_test + n_val].tolist())
    train_ids = set(ids[n_test + n_val :].tolist())
    return train_ids, val_ids, test_ids


def save_splits(
    train_ids: set, val_ids: set, test_ids: set, split_dir: Path = SPLIT_DIR, seed: int = SEED
) -> Path:
    """Freeze the splits to disk as JSON so every milestone reuses them."""
    split_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "train": sorted(train_ids),
        "val": sorted(val_ids),
        "test": sorted(test_ids),
    }
    path = split_dir / "product_splits.json"
    with open(path, "w") as f:
        json.dump(payload, f)
    return path


def load_splits(split_dir: Path = SPLIT_DIR) -> tuple[set, set, set]:
    """Load the frozen train/val/test product-id splits."""
    path = split_dir / "product_splits.json"
    with open(path) as f:
        payload = json.load(f)
    return set(payload["train"]), set(payload["val"]), set(payload["test"])


def assign_split_column(
    df: pd.DataFrame,
    train_ids: set,
    val_ids: set,
    test_ids: set,
    id_col: str = "parent_asin",
) -> pd.DataFrame:
    """Add a ``split`` column to a frame based on its product id."""

    def _which(pid):
        if pid in train_ids:
            return "train"
        if pid in val_ids:
            return "val"
        if pid in test_ids:
            return "test"
        return "unknown"

    out = df.copy()
    out["split"] = out[id_col].map(_which)
    return out


# --------------------------------------------------------------------------- #
# Image caching
# --------------------------------------------------------------------------- #
def _image_filename(parent_asin: str, url: str) -> str:
    """Deterministic file name = parent_asin + short url hash + extension."""
    ext = Path(url.split("?")[0]).suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
        ext = ".jpg"
    digest = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
    return f"{parent_asin}_{digest}{ext}"


def _download_one(url: str, dest: Path, timeout: int = 10) -> bool:
    """Download a single image and verify it opens. Returns success flag."""
    import requests
    from PIL import Image

    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        img.save(dest)
        return True
    except Exception:
        if dest.exists():
            dest.unlink(missing_ok=True)
        return False


def cache_images(
    product_df: pd.DataFrame,
    image_dir: Path = IMAGE_DIR,
    max_images: Optional[int] = 8_000,
    seed: int = SEED,
    timeout: int = 10,
) -> pd.DataFrame:
    """Download & cache product images locally (Milestone-0 best practice).

    Never fetch images live during training -- many links go stale over time.
    Returns a manifest with ``parent_asin``, ``image_url``, ``image_path`` and
    ``image_ok`` so broken links can be quantified and excluded.
    """
    from tqdm.auto import tqdm

    image_dir.mkdir(parents=True, exist_ok=True)
    subset = product_df.dropna(subset=["image_url"]).copy()
    if max_images is not None and len(subset) > max_images:
        subset = subset.sample(n=max_images, random_state=seed)

    records = []
    for row in tqdm(subset.itertuples(index=False), total=len(subset), desc="images"):
        url = row.image_url
        fname = _image_filename(row.parent_asin, url)
        fpath = image_dir / fname
        ok = True if fpath.exists() else _download_one(url, fpath, timeout)
        records.append(
            {
                "parent_asin": row.parent_asin,
                "image_url": url,
                "image_path": str(fpath) if ok and fpath.exists() else None,
                "image_ok": bool(ok and fpath.exists()),
            }
        )
    return pd.DataFrame(records)


# --------------------------------------------------------------------------- #
# High-level orchestration + caching
# --------------------------------------------------------------------------- #
def prepare_dataset(
    category: str = CATEGORY,
    max_reviews: Optional[int] = 80_000,
    max_images: Optional[int] = 8_000,
    seed: int = SEED,
    download_images: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the entire Milestone-0 pipeline once and cache the results.

    Returns ``(product_df, reviews_clean)`` and writes:
      * data/cache/product_table.parquet
      * data/cache/reviews_clean.parquet
      * data/splits/product_splits.json
      * data/images/*           (cached product images, optional)
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    reviews_raw, meta_raw = load_raw(category, max_reviews=max_reviews, seed=seed)
    reviews_clean = clean_reviews(reviews_raw)
    meta_clean = clean_meta(meta_raw)
    product_df = build_product_table(reviews_clean, meta_clean)

    # Frozen, leakage-free splits keyed on product id.
    train_ids, val_ids, test_ids = make_product_splits(
        product_df["parent_asin"], seed=seed
    )
    save_splits(train_ids, val_ids, test_ids, seed=seed)
    product_df = assign_split_column(product_df, train_ids, val_ids, test_ids)
    reviews_clean = assign_split_column(reviews_clean, train_ids, val_ids, test_ids)

    # Image cache + manifest merge.
    if download_images:
        manifest = cache_images(product_df, max_images=max_images, seed=seed)
        product_df = product_df.merge(manifest, on=["parent_asin", "image_url"], how="left")
        product_df["image_ok"] = product_df["image_ok"].fillna(False)

    product_df.to_parquet(CACHE_DIR / "product_table.parquet", index=False)
    reviews_clean.to_parquet(CACHE_DIR / "reviews_clean.parquet", index=False)
    return product_df, reviews_clean


def load_prepared() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reload the cached product/review tables produced by ``prepare_dataset``."""
    product_df = pd.read_parquet(CACHE_DIR / "product_table.parquet")
    reviews_clean = pd.read_parquet(CACHE_DIR / "reviews_clean.parquet")
    return product_df, reviews_clean


# --------------------------------------------------------------------------- #
# Image tf.data pipeline (used by Milestone 2 and the Milestone 7 app)
# --------------------------------------------------------------------------- #
IMG_SIZE = (160, 160)
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"


def decode_image(path, img_size=IMG_SIZE):
    """Read a JPEG/PNG file path into a normalised float tensor in [0, 1]."""
    import tensorflow as tf

    raw = tf.io.read_file(path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, img_size)
    img = tf.cast(img, tf.float32) / 255.0
    return img


def make_image_dataset(
    df: pd.DataFrame,
    label_col: str,
    label_to_index: dict,
    training: bool = False,
    batch_size: int = 32,
    img_size: tuple = IMG_SIZE,
    seed: int = SEED,
):
    """Build a ``tf.data.Dataset`` of (image, label) from a frame with an
    ``image_path`` column. Rows without a usable image are dropped."""
    import tensorflow as tf

    sub = df.dropna(subset=["image_path"]).copy()
    sub = sub[sub[label_col].map(label_to_index).notna()]
    paths = sub["image_path"].astype(str).to_numpy()
    labels = sub[label_col].map(label_to_index).astype("int32").to_numpy()

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(min(len(paths), 2048), seed=seed, reshuffle_each_iteration=True)

    def _load(path, label):
        return decode_image(path, img_size), label

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        aug = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.05),
                tf.keras.layers.RandomZoom(0.1),
            ]
        )
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
