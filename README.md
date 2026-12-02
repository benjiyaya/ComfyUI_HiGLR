# ComfyUI_HiGLR

Lightweight ComfyUI nodes for **HiGLR** — *High-resolution Global-Local Restoration*, an
efficient **all-in-one image restoration** network (~7M params). One model removes rain, haze,
snow, low-light, blur and noise. Great as a clean-up / restore stage in a diffusion workflow.

- Upstream code: <https://github.com/dslisleedh/HiGLR> (MIT)
- Paper: <https://arxiv.org/abs/2611.33636>
- Weights: <https://huggingface.co/collections/dslisleedh/higlr>

> Only the **inference subset** of upstream is vendored under [`higlr/`](higlr/). All training
> code (trainer, losses, datasets, augmentations, the R2R reference repo, configs, tests) is
> excluded. No need to clone the original repo.

## Demo

Low-light enhancement with AIO-5 — dark input (middle preview) vs restored output (right
preview), same 512×320 resolution, sampler ~1 s:

![ComfyUI workflow: Load Image → Resize → HiGLR Model Loader → HiGLR Sampler, dark input vs brightened output](<assets/Screenshot 2026-12-03 033033.png>)

## Install

Copy / clone this folder into `ComfyUI/custom_nodes/`:

```bash
cd ComfyUI/custom_nodes
git clone <this-repo-url> ComfyUI_HiGLR
```

Restart ComfyUI. **No extra pip installs are required** for the default backend — it uses the
PyTorch + NumPy ComfyUI already ships. (Optional extras are listed in [`requirements.txt`](requirements.txt).)

## Nodes

```
[HiGLR Model Loader] --model--> [HiGLR Sampler] --image--> ...
                                     ^
   Load Image / any IMAGE source ----+
```

### HiGLR Model Loader
Outputs a `HIGLR_MODEL` pipeline object.

| Input | Options | Notes |
|---|---|---|
| `model_type` | AIO-3 / AIO-5 / CDD-11 | see catalog below |
| `backend` | `torch` (default), `triton` | `torch` = pure PyTorch, portable; `triton` = fast path |
| `device` | `auto` (default), `cuda`, `cpu` | `auto` picks CUDA when available |

Weights **auto-download from HuggingFace on first use** into `ComfyUI/models/higlr/`. You can
also place the `.pth` files there manually (offline use).

### HiGLR Sampler
`IMAGE` + `HIGLR_MODEL` → restored `IMAGE`. Same resolution in/out (like an *upscale-with-model*
node, but it restores instead of resizing). Handles batches; each image is padded to a multiple
of 32 (reflect), restored, cropped back and clamped to `[0,1]`.

## Model catalog

| `model_type` | Checkpoint | Classes | Handles |
|---|---|---|---|
| AIO-3 (rain / haze / snow) | `HiGLR_AIO3.pth` | 3 | rain, haze, snow |
| AIO-5 (+ blur / low-light) | `HiGLR_AIO5.pth` | 5 | + deblur, low-light |
| CDD-11 (adverse weather) | `HiGLR_CDD11.pth` | 11 | 11 adverse-weather conditions & combos |

Pick **AIO-5** for general diffusion clean-up (covers low-light + blur), or **CDD-11** for the
broadest real-world weather robustness.

## Backends

- **`torch` (default)** — pure PyTorch. Runs on **CPU and any CUDA GPU**, including Windows.
  No Triton needed. This is the recommended, portable choice.
- **`triton`** — upstream's fused kernels, up to ~4× faster. Requires **Linux + CUDA**, a
  BF16-capable GPU, and very recent **Triton ≥ 3.8 / PyTorch ≥ 2.14** (the kernels use new Triton
  APIs). If Triton is missing or you're on CPU/Windows, the loader logs a warning and falls back
  to `torch` automatically.

The model always keeps **FP32 parameters/inputs** (attention may use BF16 internally on supported
GPUs); the sampler disables outer autocast to satisfy this.

## Notes

- **Not an upscaler.** HiGLR removes degradations (rain, haze, snow, low-light, blur, noise) at the
  same resolution; it does not add detail or enlarge. A clean image passes through nearly unchanged —
  a sharp image that was merely downscaled has no degradation to remove. Feed it genuinely degraded
  photos, or chain a super-resolution model after it for low-res → high-res.
- ~7M params / ~29 MB per checkpoint — tiny VRAM footprint next to a diffusion model.
- Full-resolution inference is the intended use (the architecture is built for high-res
  efficiency). Very large images still cost activation memory; reduce resolution if you OOM.
- Restoration quality depends on the degradation matching the model's training tasks.

## License / attribution

The vendored [`higlr/`](higlr/) inference code is from
[dslisleedh/HiGLR](https://github.com/dslisleedh/HiGLR), **MIT License** (see [`LICENSE`](LICENSE)).
This node pack is an independent ComfyUI wrapper; all model credit belongs to the HiGLR authors
(University of Seoul, NAVER Cloud, Kookmin University).
