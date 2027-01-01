"""Small CPU checks for frame indexing, repetition penalties and training gradients."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from endpoints import describe
from fit import Adapter, backward_head, backward_kl, batch
from pauses import compare, measure
from teacher import OFFSET, SIZE, STOP, first_use, neighbours, score
from usage import stats


class Checks(unittest.TestCase):
    def test_stop_windows(self):
        probabilities = np.full((13, 2), 0.01)
        probabilities[1] = [0.7, 0.6]
        probabilities[2] = [0.5, 0.4]
        probabilities[-1] = [0.2, 0.3]
        end, nll, recent, earlier = describe(np.log(probabilities))
        np.testing.assert_allclose(end, [0.2, 0.3])
        np.testing.assert_allclose(nll, -np.log([0.2, 0.3]))
        np.testing.assert_allclose(recent, [0.5, 0.4])
        np.testing.assert_allclose(earlier, [0.7, 0.6])

    def test_pauses(self):
        # Outer silence and 50 ms gaps do not enter the internal pause count.
        db = (
            [-90] * 8
            + [0] * 20
            + [-90] * 25
            + [0] * 20
            + [-90] * 5
            + [0] * 15
            + [-90] * 12
        )
        row = measure(db, [(28, 53), (73, 78)], ["comma", "period"])
        self.assertEqual(row["g"], [[250, "comma", 0, "comma"]])
        self.assertEqual((row["total"], row["before"], row["after"]), (1060, 80, 120))
        clean = {**row, "g": []}
        r = compare({0: {0: row}}, {0: {0: row, 1: clean}})[0]
        self.assertEqual(
            (r["delta_long"], r["abs_inside"], r["missed_marked"]), (-0.5, 125, 0.5)
        )
        with self.assertRaises(ValueError):
            compare({0: {0: row}}, {1: {0: row}})

    def test_boundary(self):
        codes = np.array([1, 1, 2, 1, 1, 1], dtype=np.int64)
        x, c = stats([(codes, codes > 0), (codes, codes > 0)])
        self.assertEqual(c.tolist(), [[6, 4, 3]] * 2)
        self.assertEqual(x["runs"], [2, 2, 2, 0, 0])
        self.assertEqual(x["longest"], 3)
        self.assertEqual(x["bigrams"], 3)

    def test_neighbours(self):
        y = torch.tensor([0, SIZE - 1, 21845])
        ids, valid, _ = neighbours(y, 4 ** torch.arange(8))
        self.assertEqual(valid.sum(1).tolist(), [8, 8, 16])
        self.assertEqual(set(ids[0][valid[0]].tolist()), {4**j for j in range(8)})

    def test_penalty(self):
        vocab = OFFSET + SIZE + 2
        past = torch.tensor([OFFSET + 2, *STOP, OFFSET, OFFSET, OFFSET + 2])
        first = first_use(past, 3, vocab)
        mask = first[None, :] < torch.arange(3)[:, None]
        self.assertFalse(mask[:, STOP].any())
        self.assertEqual(mask[:, OFFSET].tolist(), [False, True, True])
        self.assertTrue(mask[:, OFFSET + 2].all())
        z = torch.full((3, vocab), -40.0)
        z[:, OFFSET] = 2.0
        z[:, OFFSET + 2] = -1.0
        z[:, STOP[0]] = 1.0
        proj = (
            F.one_hot(torch.arange(SIZE)[:, None] // (4 ** torch.arange(8)) % 4, 4)
            .float()
            .reshape(SIZE, -1)
        )
        metrics = score(z, past[-3:] - OFFSET, mask, proj, True, past[-4:-1])
        self.assertEqual(metrics["adjacent"].tolist(), [0.0, 1.0, 0.0])
        probs = torch.tensor([2 / 1.15, -1.15, 1.0]).softmax(0)
        self.assertAlmostEqual(
            metrics["1_1_exact"][1].item(), probs[0].item(), places=6
        )
        self.assertAlmostEqual(
            metrics["1_1_used"][1].item(), probs[:2].sum().item(), places=6
        )
        self.assertEqual(metrics["1_0_same"][0].item(), 0.0)

    def test_grad(self):
        torch.manual_seed(10)
        x = torch.randn(771, 8, requires_grad=True)
        head = torch.nn.Linear(8, 12, bias=False).requires_grad_(False)
        y = torch.arange(len(x)) % 12
        ref = F.cross_entropy(head(x), y)
        grad = torch.autograd.grad(ref, x)[0]
        loss = backward_head(head, x, y, len(y))
        torch.testing.assert_close(x.grad, grad)
        torch.testing.assert_close(loss / len(y), ref)

    def test_merge(self):
        layer = Adapter(torch.nn.Linear(4, 6), 2)
        torch.nn.init.normal_(layer.b)
        x = torch.randn(7, 4)
        expected = layer(x)
        layer.enabled = False
        torch.testing.assert_close(layer(x), layer.layer(x))
        layer.enabled = True
        torch.testing.assert_close(layer.merge()(x), expected)

    def test_end_grad(self):
        torch.manual_seed(11)
        x = torch.randn(3, 4, requires_grad=True)
        head = torch.nn.Linear(4, OFFSET + 3, bias=False).requires_grad_(False)
        y = torch.tensor([OFFSET, OFFSET + 2, 151645])
        weights = torch.ones(head.out_features)
        weights[151645] = 4
        ref = F.cross_entropy(head(x), y, weight=weights)
        grad = torch.autograd.grad(ref, x)[0]
        loss = backward_head(head, x, y, 6, 4)
        torch.testing.assert_close(x.grad, grad)
        torch.testing.assert_close(loss / 6, ref)

    def test_keep_grad(self):
        torch.manual_seed(12)
        x = torch.randn(771, 4, requires_grad=True)
        teacher = torch.randn_like(x, requires_grad=True)
        head = torch.nn.Linear(4, 12, bias=False).requires_grad_(False)
        ref = F.kl_div(
            head(x).log_softmax(-1),
            head(teacher.detach()).softmax(-1),
            reduction="batchmean",
        )
        grad = torch.autograd.grad(ref, x)[0]
        loss = backward_kl(head, x, teacher, len(x))
        torch.testing.assert_close(x.grad, grad)
        torch.testing.assert_close(loss / len(x), ref)
        self.assertIsNone(teacher.grad)

    def test_targets(self):
        # Echo the input positions to verify which hidden states predict the labels.
        def echo(input_ids, use_cache):
            return SimpleNamespace(last_hidden_state=input_ids)

        model = SimpleNamespace(model=echo)
        h, y = batch(model, [([9, 10], [5, 6]), ([11], [7])], device="cpu")
        self.assertEqual(h.tolist(), [10, OFFSET + 5, 11])
        self.assertEqual(y.tolist(), [OFFSET + 5, OFFSET + 6, OFFSET + 7])
        h, y = batch(
            model, [([9, 10], [5, 6]), ([11], [7])], device="cpu", include_end=True
        )
        self.assertEqual(h.tolist(), [10, OFFSET + 5, OFFSET + 6, 11, OFFSET + 7])
        self.assertEqual(
            y.tolist(), [OFFSET + 5, OFFSET + 6, 151645, OFFSET + 7, 151645]
        )


if __name__ == "__main__":
    unittest.main()
