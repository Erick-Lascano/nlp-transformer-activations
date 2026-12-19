"""Fetch only train and validation data. Keep raw files local."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

RAW = Path("data/raw")
BASE = "https://huggingface.co/datasets/"
STORIES = "roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/"
WIKI = "Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/"
PTB = "ptb-text-only/ptb_text_only/resolve/refs%2Fconvert%2Fparquet/penn_treebank/"


def fetch(split):
    for path, source, limit in [
        (f"tiny-{split}.txt", STORIES + f"TinyStories-{'valid' if split == 'validation' else 'train'}.txt", 4000000),
        (f"wiki-{split}.parquet", WIKI + f"{split}-00000-of-00001.parquet", None),
        (f"ptb-{split}.parquet", PTB + f"{split}/0000.parquet", None),
    ]:
        target = RAW / path
        if target.exists():
            continue
        tmp = target.with_suffix(".part")
        cmd = ["curl", "-fsSL", "--retry", "3", "--max-time", "120"]
        if limit:
            cmd += ["--range", f"0-{limit-1}", "--max-filesize", str(limit)]
        subprocess.run(cmd + [BASE + source, "-o", str(tmp)], check=True)
        if limit and tmp.stat().st_size != limit:
            raise ValueError(f"Incomplete download of {path}")
        tmp.replace(target)
        print(path, target.stat().st_size, flush=True)


if __name__ == "__main__":
    RAW.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, ["train", "validation"]))
