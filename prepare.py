"""Build one train-only byte BPE per corpus and freeze contiguous token streams."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from download import RAW
from model import VOCAB

DATA = Path("data")
LENGTHS = {"train": 262144, "validation": 16384}
EOS = "<|endoftext|>"


def records(name, split):
    if name == "tiny":
        path = RAW / f"tiny-{split}.txt"
        rows = path.read_bytes().decode("utf8", errors="ignore").split(EOS)[:-1]
    else:
        path = RAW / f"{name}-{split}.parquet"
        rows = pq.read_table(path).column(0).to_pylist()
    return [row.strip() for row in rows if row.strip()], sha256(path.read_bytes()).hexdigest()


def prepare(name):
    train, _ = records(name, "train")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=[EOS],
                                   initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                   show_progress=False)
    sample = EOS.join(train)[:400000]
    tok.train_from_iterator(sample.split(EOS), trainer=trainer)
    assert tok.get_vocab_size() == VOCAB
    tok.save(str(DATA / f"{name}.json"))
    stats = {}
    for split, length in LENGTHS.items():
        rows, digest = records(name, split)
        ids = []
        for i, row in enumerate(rows):
            ids.extend(tok.encode(row).ids)
            ids.append(tok.token_to_id(EOS))
            if len(ids) >= length + 1:
                break
        assert len(ids) >= length + 1
        arr = np.array(ids[:length+1], dtype="<i4")
        np.save(DATA / f"{name}-{split}.npy", arr)
        stats[split] = dict(raw_sha256=digest, token_sha256=sha256(arr.tobytes()).hexdigest(),
                            targets=length, records_used=i+1, eos_targets=int((arr[1:]==0).sum()))
    return stats


if __name__ == "__main__":
    stats = {name: prepare(name) for name in ["tiny", "wiki", "ptb"]}
    Path("data/manifest.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(stats)
