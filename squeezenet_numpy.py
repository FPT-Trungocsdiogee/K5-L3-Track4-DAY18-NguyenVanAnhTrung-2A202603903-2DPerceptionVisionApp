"""SqueezeNet (MATLAB fine-tuned) re-implemented in NumPy.

Loads the trained parameters straight from the MATLAB files in
matlab_model/SqueezeNet_Results/ -- no MATLAB, ONNX or PyTorch needed:

  SqueezeNet_Backup.mat  dlnetwork `trainedNet` saved with -v7.3 (HDF5):
                         conv weights/biases + input mean, read with h5py
  Class_Info.mat         class names and input size, read with scipy

Forward pass matches MATLAB's network: zero-center input -> conv1 ->
8 fire modules -> conv10 -> global average pool -> softmax.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import scipy.io
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

DEFAULT_DIR = Path(__file__).resolve().parent / "matlab_model" / "SqueezeNet_Results"

# (name, stride, (top, bottom, left, right) padding) as in the MATLAB network
_POOLS = {"pool1": (2, (0, 0, 0, 0)), "pool3": (2, (0, 1, 0, 1)), "pool5": (2, (0, 1, 0, 1))}
_FIRES_AFTER = {"pool1": [2, 3], "pool3": [4, 5], "pool5": [6, 7, 8, 9]}


def _read_char(ds) -> str:
    return "".join(map(chr, np.asarray(ds).ravel()))


def _load_layers(mat_path: Path):
    """Return {layer name: h5py group} for every layer stored in the .mat file."""
    f = h5py.File(mat_path, "r")
    if f["trainedNet"].attrs.get("MATLAB_class") != b"dlnetwork":
        raise ValueError(f"{mat_path} does not contain a dlnetwork named trainedNet")
    layers = {}
    for group in f["#refs#"].values():
        if isinstance(group, h5py.Group) and "Name" in group:
            layers[_read_char(group["Name"])] = group
    return f, layers


class SqueezeNet:
    def __init__(self, model_dir: str | Path = DEFAULT_DIR):
        model_dir = Path(model_dir)
        info = scipy.io.loadmat(model_dir / "Class_Info.mat", squeeze_me=True,
                                struct_as_record=False)["classInfo"]
        self.class_names = [str(c) for c in np.atleast_1d(info.classNames)]
        self.input_size = tuple(int(v) for v in info.inputSize)  # (H, W, C)

        f, layers = _load_layers(model_dir / "SqueezeNet_Backup.mat")
        with f:
            norm = layers["data"]["Normalization"]
            if _read_char(norm["Type"]) != "zerocenter":
                raise ValueError("Only 'zerocenter' input normalization is supported")
            # MATLAB size 1x1x3 -> per-channel mean, shape (3, 1, 1)
            self.mean = np.asarray(norm["AverageImage"], np.float32).reshape(-1, 1, 1)

            self.convs = {}
            for name, g in layers.items():
                if "Weights" in g and "Value" in g["Weights"]:
                    # MATLAB [H W Cin Cout] is stored by HDF5 as (Cout, Cin, W, H)
                    w = np.asarray(g["Weights"]["Value"], np.float32).transpose(0, 1, 3, 2)
                    b = np.asarray(g["Bias"]["Value"], np.float32).reshape(-1)
                    stride = int(np.asarray(g["Stride"]).ravel()[0])
                    pad = tuple(int(p) for p in np.asarray(g["PaddingSize"]).ravel())
                    self.convs[name] = (np.ascontiguousarray(w), b, stride, pad)

        n_out = self.convs["conv10"][0].shape[0]
        if n_out != len(self.class_names):
            raise ValueError(f"conv10 has {n_out} outputs but {len(self.class_names)} classes")

    # ---------- layers (single image, layout C x H x W) ----------
    def _conv(self, x, name, relu=True):
        w, b, stride, (t, bo, l, r) = self.convs[name]
        if t or bo or l or r:
            x = np.pad(x, ((0, 0), (t, bo), (l, r)))
        cout, cin, kh, kw = w.shape
        if kh == 1 and kw == 1 and stride == 1:
            y = np.tensordot(w[:, :, 0, 0], x, axes=(1, 0))
        else:
            win = sliding_window_view(x, (kh, kw), axis=(1, 2))[:, ::stride, ::stride]
            y = np.tensordot(w, win, axes=([1, 2, 3], [0, 3, 4]))
        y += b[:, None, None]
        return np.maximum(y, 0, out=y) if relu else y

    @staticmethod
    def _maxpool(x, stride, pad, size=3):
        t, bo, l, r = pad
        if t or bo or l or r:
            x = np.pad(x, ((0, 0), (t, bo), (l, r)), constant_values=-np.inf)
        win = sliding_window_view(x, (size, size), axis=(1, 2))[:, ::stride, ::stride]
        return win.max(axis=(3, 4))

    def _fire(self, x, i):
        s = self._conv(x, f"fire{i}-squeeze1x1")
        return np.concatenate([self._conv(s, f"fire{i}-expand1x1"),
                               self._conv(s, f"fire{i}-expand3x3")], axis=0)

    # ---------- public API ----------
    def preprocess(self, image) -> np.ndarray:
        """PIL image / HxW(x3) uint8 RGB array -> float32 C x H x W, zero-centered."""
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        h, w, _ = self.input_size
        # Bilinear matches augmentedImageDatastore's resize most closely
        image = image.convert("RGB").resize((w, h), Image.BILINEAR)
        x = np.asarray(image, np.float32).transpose(2, 0, 1)
        return x - self.mean

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Preprocessed C x H x W input -> class probabilities."""
        x = self._conv(x, "conv1")
        for pool, (stride, pad) in _POOLS.items():
            x = self._maxpool(x, stride, pad)
            for i in _FIRES_AFTER[pool]:
                x = self._fire(x, i)
        x = self._conv(x, "conv10")          # drop9 is a no-op at inference
        logits = x.mean(axis=(1, 2))         # pool10: global average pooling
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def predict(self, image) -> tuple[str, float, np.ndarray]:
        probs = self.forward(self.preprocess(image))
        k = int(probs.argmax())
        return self.class_names[k], float(probs[k]), probs
