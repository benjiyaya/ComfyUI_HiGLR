"""ComfyUI nodes for HiGLR all-in-one image restoration.

Two nodes:
  * HiGLR Model Loader  -> picks AIO-3 / AIO-5 / CDD-11, loads (auto-downloads) weights
  * HiGLR Sampler       -> IMAGE + HIGLR_MODEL -> restored IMAGE

Only the inference subset of the upstream HiGLR package is vendored under ./higlr.
The default ``torch`` backend is pure PyTorch (CPU + CUDA, no Triton required).
"""
from __future__ import annotations

import logging
import os
import urllib.request

import torch
from torch.nn import functional as F

import folder_paths  # provided by ComfyUI

from .higlr import HiGLR

log = logging.getLogger("HiGLR")

# display name -> (HF repo id, weight filename, expected num_classes)
MODEL_CATALOG = {
    "AIO-3 (rain / haze / snow)": ("dslisleedh/HiGLR-AIO3", "HiGLR_AIO3.pth", 3),
    "AIO-5 (+ blur / low-light)": ("dslisleedh/HiGLR-AIO5", "HiGLR_AIO5.pth", 5),
    "CDD-11 (adverse weather)": ("dslisleedh/HiGLR-CDD11", "HiGLR_CDD11.pth", 11),
}

# Evaluation uses remote K16 (see upstream README / inference.py).
_EVAL_REMOTE_K = 16


def _weights_dir() -> str:
    return os.path.join(folder_paths.models_dir, "higlr")


def _download(repo: str, filename: str, dest: str) -> str:
    """Fetch a checkpoint from HuggingFace into dest (atomic .part rename)."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    # Prefer huggingface_hub when present (cache / resume / auth), else plain urllib.
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=repo, filename=filename, local_dir=os.path.dirname(dest))
        if os.path.abspath(path) != os.path.abspath(dest) and os.path.exists(path):
            os.replace(path, dest)
        return dest
    except ImportError:
        pass
    except Exception as exc:  # network / hub error -> fall back to direct download
        log.warning("huggingface_hub download failed (%s); falling back to urllib", exc)

    log.info("Downloading %s -> %s", url, dest)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ComfyUI_HiGLR)"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    os.replace(tmp, dest)
    return dest


def _resolve_checkpoint(repo: str, filename: str) -> str:
    dest = os.path.join(_weights_dir(), filename)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    try:
        return _download(repo, filename, dest)
    except Exception as exc:
        raise RuntimeError(
            f"HiGLR checkpoint '{filename}' not found and auto-download failed: {exc}\n"
            f"Manually download {repo}/{filename} from HuggingFace and place it in:\n  {dest}"
        ) from exc


def _extract_state(ckpt):
    """Accept a model-only state dict or a training checkpoint (ema/model/state_dict)."""
    if isinstance(ckpt, dict):
        for key in ("ema", "model", "state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def _load_state(path: str):
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return _extract_state(ckpt)


def _resolve_device(choice: str) -> torch.device:
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA is not available.")
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_backend(choice: str, device: torch.device) -> str:
    if choice != "triton":
        return "torch"
    try:
        import triton  # noqa: F401
    except ImportError:
        log.warning("Triton not installed; falling back to the portable 'torch' backend.")
        return "torch"
    if device.type != "cuda":
        log.warning("Triton backend requires CUDA; falling back to 'torch'.")
        return "torch"
    return "triton"


class HiGLRModel:
    """Pipeline object passed from the loader to the sampler."""

    def __init__(self, model: HiGLR, device: torch.device, backend: str, name: str, num_classes: int):
        self.model = model
        self.device = device
        self.backend = backend
        self.name = name
        self.num_classes = num_classes


class HiGLR_ModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        names = list(MODEL_CATALOG.keys())
        return {
            "required": {
                "model_type": (names, {"default": names[1]}),
                "backend": (["torch", "triton"], {"default": "torch"}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("HIGLR_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "HiGLR"
    DESCRIPTION = "Load a HiGLR all-in-one restoration model (AIO-3 / AIO-5 / CDD-11). Weights auto-download from HuggingFace on first use."

    def load(self, model_type: str, backend: str, device: str):
        repo, filename, expected = MODEL_CATALOG[model_type]
        path = _resolve_checkpoint(repo, filename)
        state = _load_state(path)

        if "classifier.weight" in state:
            num_classes = int(state["classifier.weight"].shape[0])
        else:
            num_classes = 0
        if expected and num_classes != expected:
            log.warning("%s: checkpoint has %d classes (expected %d).", filename, num_classes, expected)

        dev = _resolve_device(device)
        be = _resolve_backend(backend, dev)

        model = HiGLR(
            num_classes=num_classes,
            backend=be,
            eval_remote_k=_EVAL_REMOTE_K,
            attention_dtype="auto",
        )
        model.load_state_dict(state, strict=True)
        model.eval()
        model.to(dev)
        # Keep parameters FP32 (required by HiGLR.forward); attention may use BF16 internally.
        log.info("HiGLR loaded: %s | classes=%d | backend=%s | device=%s", model_type, num_classes, be, dev)
        return (HiGLRModel(model, dev, be, model_type, num_classes),)


class HiGLR_Sampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("HIGLR_MODEL",),
		"image": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "restore"
    CATEGORY = "HiGLR"
    DESCRIPTION = "Restore an image with a loaded HiGLR model. Same resolution in/out (like an upscale-with-model node). Handles rain, haze, snow, low-light, blur and noise depending on the model."

    def restore(self, image: torch.Tensor, model: HiGLRModel):
        net = model.model
        device = model.device
        # ComfyUI IMAGE: (B, H, W, C) float32 in [0, 1].
        if image.ndim != 4 or image.shape[-1] != 3:
            raise ValueError(f"Expected IMAGE (B,H,W,3), got {tuple(image.shape)}")

        outputs = []
        # HiGLR requires FP32 params/inputs and no outer autocast.
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            for i in range(image.shape[0]):
                x = image[i].permute(2, 0, 1)[None].to(device=device, dtype=torch.float32)
                h, w = x.shape[-2:]
                pad = (0, (-w) % 32, 0, (-h) % 32)
                # reflect32 like upstream inference.py; replicate for images too small to reflect.
                mode = "reflect" if pad[1] < w and pad[3] < h else "replicate"
                if pad[1] or pad[3]:
                    x = F.pad(x, pad, mode=mode)
                y = net(x)  # inference mode, no scores -> restored (1,3,H',W')
                y = y[0, :, :h, :w].clamp(0, 1)
                outputs.append(y.permute(1, 2, 0).to("cpu", torch.float32))

        return (torch.stack(outputs, dim=0),)


NODE_CLASS_MAPPINGS = {
    "HiGLR_ModelLoader": HiGLR_ModelLoader,
    "HiGLR_Sampler": HiGLR_Sampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HiGLR_ModelLoader": "HiGLR Model Loader",
    "HiGLR_Sampler": "HiGLR Sampler",
}
