from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import models
import torch
from PIL import Image, ImageDraw, ImageOps

from common import ROOT, config, epoch
from inference import predict, preprocess


class Tests(unittest.TestCase):
    def test_architectures(self):
        with TemporaryDirectory() as tmp:
            paths = []
            for key in ("mlp", "cnn"):
                cfg = config(ROOT / f"configs/{key}.yaml")
                model = models.build(cfg)
                data = [(torch.rand(4, 1, 28, 28), torch.arange(4))]
                metrics = epoch(model, data, "cpu", torch.optim.Adam(model.parameters()))
                self.assertEqual(sum(map(sum, metrics["confusion"])), 4)
                paths.append(Path(tmp) / f"{key}.pt")
                torch.save(dict(config=cfg, weights=model.state_dict()), paths[-1])
            image = Image.new("L", (100, 100), 255)
            ImageDraw.Draw(image).line((15, 10, 15, 80), fill=0, width=8)
            preview, scores = predict(image, paths)
            self.assertEqual(preview.size, (28, 28))
            self.assertEqual(len(scores), 2)
            for probs in scores:
                self.assertEqual(len(probs), 10)
                self.assertAlmostEqual(sum(probs), 1, places=5)
            self.assertEqual(preview.tobytes(), preprocess(ImageOps.invert(image)).tobytes())

    def test_blank(self):
        for color in ("white", "black", (0, 0, 0, 0)):
            self.assertIsNone(preprocess(Image.new("RGBA", (100, 100), color)))

    def test_new_model(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "example.py").write_text(
                "from torch import nn\nclass Model(nn.Sequential):\n"
                "    def __init__(self):\n"
                "        super().__init__(nn.Flatten(), nn.Linear(784, 10))\n")
            (base / "example.yaml").write_text("model: example\n")
            with patch.object(models, "__path__", [tmp]), patch.object(
                    models, "__file__", str(base / "__init__.py")):
                net = models.build(config(base / "example.yaml"))
                self.assertEqual(net(torch.rand(2, 1, 28, 28)).shape, (2, 10))
