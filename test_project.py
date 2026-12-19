"""Fast invariants for the model, split preparation and training protocol."""
from hashlib import sha256
import json
from pathlib import Path
import unittest
import numpy as np
import torch

from model import LM, FeedForward, FUNCTIONS, VOCAB, CONTEXT
from train import blocks, batches, CORPORA, CHECKS, BATCH, lr


class Tests(unittest.TestCase):
    def test_budget_and_pairing(self):
        for name in FUNCTIONS:
            torch.manual_seed(43)
            model = LM(name)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 326592)
            for block in model.blocks:
                self.assertEqual(sum(p.numel() for p in block.ff.parameters()), 73728)
            shared = {k: v for k,v in model.state_dict().items() if ".ff." not in k}
            if name == "GELU":
                ref = shared
            for k in shared:
                self.assertTrue(torch.equal(shared[k], ref[k]), k)

    def test_gate(self):
        x = torch.randn(5, 96)
        for name in ("GEGLU", "ReGLU", "SwiGLU"):
            ff = FeedForward(name)
            a, b = ff.up.weight.chunk(2)
            expected = (FUNCTIONS[name](x @ a.T) * (x @ b.T)) @ ff.down.weight.T
            torch.testing.assert_close(ff(x), expected)

    def test_causal(self):
        x = torch.randint(VOCAB, (2, CONTEXT))
        y = x.clone()
        y[:, 30:] = (y[:, 30:] + 1) % VOCAB
        for name in FUNCTIONS:
            model = LM(name).eval()
            torch.testing.assert_close(model(x)[:, :30], model(y)[:, :30])

    def test_splits(self):
        manifest = json.loads(Path("data/manifest.json").read_text())
        self.assertEqual(manifest, json.loads(Path("data/reference.json").read_text()))
        for c in CORPORA:
            for split in ("train", "validation"):
                data = blocks(c, split)
                arr = np.load(f"data/{c}-{split}.npy")
                self.assertEqual(sha256(arr.tobytes()).hexdigest(), manifest[c][split]["token_sha256"])
                self.assertLess(arr.max(), VOCAB)
                self.assertGreaterEqual(arr.min(), 0)
                np.testing.assert_equal(data[:,1:].numpy().ravel(), arr[1:])
                np.testing.assert_equal(data[:,:-1].numpy().ravel(), arr[:-1])
            train = blocks(c, "train")
            gen1, gen2 = batches(train, 17), batches(train, 17)
            self.assertTrue(torch.equal(next(gen1), next(gen2)))
            self.assertEqual(len(train)*3, BATCH*CHECKS[-1])
            self.assertAlmostEqual(lr(20), .003)
            self.assertAlmostEqual(lr(CHECKS[-1]), .0003)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
