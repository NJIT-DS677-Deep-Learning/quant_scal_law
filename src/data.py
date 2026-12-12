"""Evaluation sample (PREREGISTRATION.md, section 4).

`python src/data.py` builds the sample once and writes experiments/sample_ids.csv
(parquet row index and link of each sampled article, in sample order). No article
text is written. Every run calls `load_sample` to get the 1,000 token sequences.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

DATASET = "RealTimeData/bbc_news_alltime"
PARQUET = "2025-06/train-00000-of-00001.parquet"
TOKENIZER = "EleutherAI/pythia-70m"   # all Pythia models share one tokenizer
SEQ_LEN = 512
SAMPLE_SIZE = 1000
SEED = 677
SAMPLE_IDS = Path(__file__).resolve().parents[1] / "experiments" / "sample_ids.csv"

# Counts recorded in the protocol before the freeze.
EXPECTED = {"rows": 2671, "with_text": 2668, "long": 1747, "unique": 1204}


def read_articles():
    """The June 2025 parquet file as a DataFrame; the index is the parquet row index."""
    path = hf_hub_download(DATASET, PARQUET, repo_type="dataset")
    return pd.read_parquet(path)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZER)


def build_sample(raw, tok):
    """Apply the five steps of section 4 and return the sampled rows (index = parquet row)."""
    assert len(raw) == EXPECTED["rows"], len(raw)

    # 1. Drop rows with empty content.
    df = raw[raw["content"].fillna("").str.strip() != ""].copy()
    assert len(df) == EXPECTED["with_text"], len(df)

    # 2. Tokenize without special tokens; keep articles with at least 512 tokens.
    ids = tok(df["content"].tolist(), add_special_tokens=False)["input_ids"]
    df["n_tok"] = [len(x) for x in ids]
    df["ids"] = ids
    long = df[df["n_tok"] >= SEQ_LEN].copy()
    assert len(long) == EXPECTED["long"], len(long)

    # 3. Evaluated text = first 512 tokens.
    long["seen"] = [tok.decode(x[:SEQ_LEN]) for x in long["ids"]]

    # 4. Remove duplicates of the evaluated text, keeping the first in parquet row order.
    unique = long.sort_index().drop_duplicates("seen")
    assert len(unique) == EXPECTED["unique"], len(unique)

    # 5. Draw 1,000 without replacement.
    sample = unique.sample(n=SAMPLE_SIZE, random_state=SEED)
    assert len(sample) == SAMPLE_SIZE and sample.index.is_unique
    return sample


def write_sample_ids(sample, path=SAMPLE_IDS):
    out = pd.DataFrame({"row": sample.index, "link": sample["link"].values})
    out.to_csv(path, index=False)
    return out


def load_sample(tok=None, path=SAMPLE_IDS):
    """The 1,000 evaluated sequences as an int64 array of shape (1000, 512), in sample order."""
    tok = tok or tokenizer()
    ids_file = pd.read_csv(path)
    assert len(ids_file) == SAMPLE_SIZE
    raw = read_articles()
    rows = raw.loc[ids_file["row"]]
    assert (rows["link"].values == ids_file["link"].values).all(), "links do not match sample_ids.csv"
    ids = tok(rows["content"].tolist(), add_special_tokens=False)["input_ids"]
    assert all(len(x) >= SEQ_LEN for x in ids)
    return np.array([x[:SEQ_LEN] for x in ids], dtype=np.int64)


if __name__ == "__main__":
    out = write_sample_ids(build_sample(read_articles(), tokenizer()))
    print(f"wrote {len(out)} rows to {SAMPLE_IDS}")
    print(out.head())
