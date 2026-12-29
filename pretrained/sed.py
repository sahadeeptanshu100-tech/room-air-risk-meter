"""EfficientSED (Schmid et al., EUSIPCO 2025), used exactly as published.

Clone
https://github.com/theMoro/EfficientSED, set EFFICIENTSED_DIR to it, and put
fmn10_strong.pt from its v0.0.1 release in its resources/ folder.
"""

from __future__ import annotations

import os
import sys
import types

import numpy as np
import torch

LABELS = ("Cough", "Sneeze", "Throat clearing")
FRAME_S = 0.04
WINDOW = 160000                                          # the model takes 10 s


class SED:
    def __init__(self):
        root = os.path.abspath(os.environ.get("EFFICIENTSED_DIR", "./EfficientSED"))
        # mamba_ssm needs a GPU build and is only used by a variant we do not load.
        if "mamba_ssm" not in sys.modules:
            stub = types.ModuleType("mamba_ssm")
            stub.Mamba2 = None
            sys.modules["mamba_ssm"] = stub
        sys.path.insert(0, root)
        here = os.getcwd()
        os.chdir(root)                                   # its checkpoint path is relative
        try:
            from data_util import audioset_classes
            from models.efficient_cnns.fmn.fmn_wrapper import FrameMNWrapper
            from models.prediction_wrapper import PredictionsWrapper
            net = FrameMNWrapper(1.0)
            dim = net.state_dict()["fmn.features.16.1.bias"].shape[0]
            self.model = PredictionsWrapper(net, checkpoint="fmn10_strong", embed_dim=dim).eval()
        finally:
            os.chdir(here)
        names = list(audioset_classes.as_strong_train_classes)
        self.idx = [names.index(x) for x in LABELS]

    def windows(self, batch: np.ndarray) -> np.ndarray:
        """(n, 160000) audio -> (n, 3 labels, 250 frames) probabilities."""
        with torch.inference_mode():
            mel = self.model.mel_forward(torch.from_numpy(batch.astype(np.float32)))
            return torch.sigmoid(self.model(mel)[0]).numpy()[:, self.idx]

    def long(self, x: np.ndarray) -> np.ndarray:
        """Any length -> (3 labels, frames), in consecutive 10 s windows."""
        n = int(np.ceil(len(x) / WINDOW))
        w = np.pad(x, (0, n * WINDOW - len(x))).reshape(n, WINDOW)
        y = np.concatenate([self.windows(w[i:i + 8]) for i in range(0, n, 8)])
        return np.concatenate(list(y), axis=1)[:, :int(np.ceil(len(x) / SR_FRAMES))]


SR_FRAMES = 16000 * FRAME_S


def events(p: np.ndarray, threshold: float = 0.5) -> list:
    """Runs of frames above the threshold, as (start, end) in seconds."""
    on = np.concatenate([[0], (p > threshold).astype(int), [0]])
    d = np.diff(on)
    return [(a * FRAME_S, b * FRAME_S) for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])]
