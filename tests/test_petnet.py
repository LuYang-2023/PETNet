"""CPU checks use synthetic data. No dataset, checkpoints or network access required."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch.utils.data import default_collate

from petnet import CABR, PETNet, make_window, restore
from petnet.cabr import cabr_loss
from petnet.data import TrainingWindows, load_records, match_candidates
from petnet.model import detector_loss
from petnet.online import OnlineNMS, decode, refine, stream


def count(model):
    return sum(p.numel() for p in model.parameters())


class TestPETNet(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(2)
        self.labels = [f"action{i:02}" for i in range(20)]
        self.x = torch.randn(322, 4096)
        self.gt = [{"segment": [302., 306.], "label": self.labels[0]}]

    def test_deployment_parameters(self):
        with torch.device("meta"):
            model = PETNet(reference=True, with_csp=True)
            self.assertEqual(count(model.core), 133264343)
            self.assertEqual(count(model) - count(model.core), 12888597)
            self.assertEqual(count(CABR()), 300100)

    def test_causal_window(self):
        one = make_window(self.x, 0)
        self.assertTrue(one["long_padding"].all())
        self.assertEqual(one["current_padding"].sum().item(), 63)
        full = make_window(self.x, 320)
        torch.testing.assert_close(full["long"], self.x[1:257])
        torch.testing.assert_close(full["current"], self.x[257:321])

    def test_inputs_and_checkpoint_order(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "train.json"
            sample = {"duration": 322., "annotations": self.gt}
            manifest.write_text(json.dumps({"labels": self.labels, "database": {"a": sample}}))
            np.save(root / "a.npy", self.x.numpy())
            labels, videos = load_records(manifest, root)
            self.assertEqual(len(TrainingWindows(labels, videos)), 322)
            del videos
            weights = root / "head.pt"
            torch.save({"labels": labels, "state_dict": CABR(64).state_dict()}, weights)
            self.assertFalse(restore(CABR(64), weights, labels).training)
            with self.assertRaises(ValueError):
                restore(CABR(64), weights, labels[::-1])

    def test_csp_isolation_and_training(self):
        records = {"a": dict(features=self.x, annotations=self.gt, duration=322.)}
        ds = TrainingWindows(self.labels, records)
        inputs, *targets = default_collate([ds[0], ds[306]])
        model = PETNet(reference=True, with_csp=True, dim=64).eval()
        result = model(inputs, return_aux=True)
        self.assertEqual([tuple(t.shape) for t in result], [(2, 6, 21), (2, 6, 2), (2, 16, 21)])
        self.assertEqual(targets[-1][0].sum().item(), 1)
        self.assertTrue(targets[0][1, 0, 0])
        changed = {k: x.clone() for k, x in inputs.items()}
        changed["current"][:, 48:] += 2
        torch.testing.assert_close(result[2], model(changed, return_aux=True)[2])
        loss = detector_loss(result, *targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(model.core.encoder.layers[0].mixer.in_proj.weight.grad.norm(), 0)
        self.assertGreater(model.generator.queries.grad.norm(), 0)
        deployed = PETNet(reference=True, dim=64).eval()
        deployed.core.load_state_dict(model.core.state_dict())
        torch.testing.assert_close(deployed(inputs), result[:2])

    def test_refinement(self):
        head = CABR(64)
        rows = [dict(label=self.labels[0], frame=307, segment=box, gentime=307., score=0.9)
                for box in ([301., 307.], [290., 295.], [300., 308.])]
        boxes, truth, steps, positives = match_candidates(rows, self.gt, 1.)
        self.assertEqual(positives.tolist(), [True, False])
        x = self.x[:, :64]
        out = head(x, boxes, steps)
        torch.testing.assert_close(out["refined"], head(x[:308], boxes, steps)["refined"])
        loss = cabr_loss(out, boxes, truth, positives, head)
        loss.backward()
        self.assertTrue(torch.isfinite(head.end_logits.weight.grad).all())
        self.assertEqual(refine(head, x, rows, 1.)[-1]["segment"], [300., 308.])

    def test_irreversible_submission(self):
        probabilities = torch.zeros(6, 21)
        probabilities[0, 0] = 0.8
        probabilities[:, -1] = 1.
        rows = decode(probabilities.numpy(), torch.zeros(6, 2).numpy(), self.labels, 9, 0.5)
        state = OnlineNMS()
        first = state.step(rows, 4.5)
        self.assertEqual(first[0]["segment"], [2.5, 4.5])
        self.assertEqual(state.step([dict(rows[0], score=0.9)], 5.), [])
        future = dict(rows[0], segment=[2.5, 5.5], score=0.95)
        self.assertFalse(OnlineNMS().step(rows + [future], 4.5))

    def test_stream(self):
        model = PETNet(reference=True, dim=64).eval()
        head = CABR(64).eval()
        steps = list(stream(model, head, self.x[:3], self.labels, 0.2))
        self.assertEqual(len(steps), 3)
        for t, rows in enumerate(steps):
            self.assertTrue(all(row["segment"][1] <= row["gentime"] == t * 0.2 for row in rows))

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("mamba_ssm"),
                         "Needs the optional CUDA stack")
    def test_native_agrees_with_reference(self):
        from petnet.encoder import RecentEncoder
        native = RecentEncoder(256, False).cuda().eval()
        reference = RecentEncoder(256, True).eval()
        reference.load_state_dict(native.state_dict())
        with torch.no_grad():
            for steps in (48, 64):
                x = torch.randn(2, steps, 256)
                torch.testing.assert_close(native(x.cuda()).cpu(), reference(x),
                                           atol=2e-3, rtol=2e-3)


if __name__ == "__main__":
    unittest.main()
