"""AudioSet-pretrained VGGish features (weights: torchvggish v0.1 release).

Set VGGISH_WEIGHTS to vggish-10086976.pth. The file is an old-style pickle, so it
is read with a loader that refuses everything except plain tensors.
"""

from __future__ import annotations

import collections
import os
import pickle
import types

import numpy as np
import torch
import torch.nn as nn

_ALLOWED = {("collections", "OrderedDict"): collections.OrderedDict,
            ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
            ("torch", "FloatStorage"): torch.FloatStorage}


class _TensorsOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        return _ALLOWED[(module, name)]


_PICKLE = types.SimpleNamespace(__name__="tensors_only", Unpickler=_TensorsOnly,
                                load=lambda f, **k: _TensorsOnly(f, **k).load())


class VGGish(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c = [], 1
        for v in (64, "M", 128, "M", 256, 256, "M", 512, 512, "M"):
            if v == "M":
                layers.append(nn.MaxPool2d(2, 2))
            else:
                layers += [nn.Conv2d(c, v, 3, padding=1), nn.ReLU()]
                c = v
        self.features = nn.Sequential(*layers)
        self.embeddings = nn.Sequential(nn.Linear(512 * 24, 4096), nn.ReLU(),
                                        nn.Linear(4096, 4096), nn.ReLU(),
                                        nn.Linear(4096, 128), nn.ReLU())
        self.load_state_dict(torch.load(os.environ.get("VGGISH_WEIGHTS", "vggish-10086976.pth"),
                                        pickle_module=_PICKLE, weights_only=False))
        self.eval()

    def forward(self, x):
        f = self.features(x)
        return torch.cat([self.embeddings(f.permute(0, 2, 3, 1).flatten(1)), f.amax((2, 3))], 1)

    def clip(self, x: np.ndarray) -> np.ndarray:
        """Mean and maximum over the clip's 0.96 s patches: 1,280 numbers."""
        with torch.inference_mode():
            z = self(torch.from_numpy(patches(x))).numpy()
        return np.concatenate([z.mean(axis=0), z.max(axis=0)])


def _mel():
    def mel(f):
        return 1127 * np.log1p(np.asarray(f) / 700)
    f, e = mel(np.linspace(0, 8000, 257)), np.linspace(mel(125), mel(7500), 66)
    m = np.stack([np.maximum(0, np.minimum((f - e[i]) / (e[i + 1] - e[i]),
                                           (e[i + 2] - f) / (e[i + 2] - e[i + 1])))
                  for i in range(64)], axis=1)
    m[0] = 0
    return m


_MEL = _mel()
_WINDOW = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)


def patches(x: np.ndarray) -> np.ndarray:
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    s = np.log(np.abs(np.fft.rfft(frames * _WINDOW, 512)) @ _MEL + 0.01)
    return np.stack([s[i * 96:(i + 1) * 96] for i in range(len(s) // 96)])[:, None].astype(np.float32)
