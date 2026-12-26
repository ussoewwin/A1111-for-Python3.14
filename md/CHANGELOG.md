# Release Notes (v1.01 to v3.1.2)

This document contains release notes for versions v1.01 through v3.1.2. Through v2.3.5 the published surface was `ussoewwin/A1111-for-Python3.12`; from **v3.0.0** the fork continues as `ussoewwin/A1111-for-Python3.14`.

---

## v3.1.2

### Fixed: PyTorch 2.16.0+cu135 Compatibility and Stale Runtime INT8 Layers on Checkpoint Switch

- **Fixed**: **PyTorch 2.16.0+cu135 startup failed on `torch.jit.script`** - torch 2.16 removed `script`, `trace`, `trace_module`, `freeze`, `optimize_for_inference`, `save` and `load` from the public `torch.jit` namespace, so the `@torch.jit.script` decorators in libraries imported during startup (kornia and others) raised `AttributeError: module 'torch.jit' has no attribute 'script'`. `modules/transformers_compat.py` `_apply_torch_jit_compat()` now restores those symbols from `torch.jit._script` / `_trace` / `_freeze` / `_serialization` at the end of `apply()`, after torch is fully imported (`hasattr`-gated, no-op on 2.15 and earlier); setting them from inside the import hook re-entered the half-built torch module and segfaulted, which is why the call sits after the hook setup. Measured: `apply()` then `import kornia` / `timm` / `open_clip` succeeds, and `apply()` then `import webui` succeeds without a segfault.
- **Fixed**: **the second generation after switching ConvRot INT8 checkpoints produced NaN or a corrupted image** - A1111 reuses the same model object when switching checkpoints, and HSWQ ConvRot INT8 packs keep different fp16-protected layers each (measured: 11 and 8 differing layers on two SD1.5 pairs, 22+ on SDXL pairs). A layer that was runtime INT8 in the previous checkpoint stayed an int8 Parameter with its forward shim when the next checkpoint keeps it float, and `load_state_dict` cast the float weight to int8 and zeroed it. `modules/sd15_int8_convrot.py` and `modules/sdxl_int8_convrot.py` now restore such layers to plain float Parameters (dropping the forward shim and `_hswq_*` attributes, plus the parent MHA shim on SDXL), and `modules/sd_models.py` restores leftover runtime INT8 layers when the next checkpoint is not a ConvRot INT8 pack. Measured: reloaded output equals a fresh load bit for bit (maxdiff 0.0) on both SD1.5 pairs, both SDXL pairs (UNet / CLIP-L / CLIP-G) and int8-to-float switches.
- **Summary**: A1111 starts on PyTorch 2.16.0+cu135, and switching between ConvRot INT8 checkpoints (or to a float checkpoint) now produces the same output as a fresh load of the target checkpoint.
- **Release Note**: [v3.1.2 Release](https://github.com/ussoewwin/A1111-for-Python3.14/releases/tag/v3.1.2)

---

## v3.1.1

### Changed: ControlNet Model List Refresh on UI Build and New SD1.5 IP-Adapter Plus Preprocessor Entry

- **Changed**: **ControlNet model directories are rescanned when the UI is built** - `extensions-builtin/sd-webui-controlnet/scripts/controlnet.py` `Script.ui` now calls `global_state.update_cn_models()` before creating the gradio elements, so a pack copied into the ControlNet model directory while the server is already running appears in the Model dropdown after a UI reload without a restart; the refresh button next to the dropdown keeps working for the running session. Rescan cost measured at 0.04s for 51 files (model hash cache).
- **Added**: **an `ip-adapter_clip_sd15_plus` Preprocessor entry** - the SD1.5 IP-Adapter encoders were only exposed as `ip-adapter_clip_sd15` with the label `ip-adapter_clip_h`, so the SD1.5 plus models had no matching entry in the Preprocessor dropdown; the same CLIP ViT-H/14 encoder is registered under an explicit `ip-adapter_clip_sd15_plus` name (`extensions-builtin/sd-webui-controlnet/scripts/preprocessor/ip_adapter_sd15_plus.py`), with the encode and its cache remaining the legacy `clip` / `unload_clip` pair at `config='clip_h'`, and the legacy entry unchanged. The ConvRot INT8 SD1.5 plus pack `ip-adapter_sd15_plus_hswq_convrot_int8` loads 54/54 Linear layers (22 `image_proj` + 32 `ip_adapter`) and produces `cond` / `uncond` of shape (1, 16, 768) with finite values.
- **Summary**: a pack added to the ControlNet model directory becomes selectable after a UI reload without restarting the server, and SD1.5 IP-Adapter Plus models now have a matching Preprocessor entry.
- **Release Note**: [v3.1.1 Release](https://github.com/ussoewwin/A1111-for-Python3.14/releases/tag/v3.1.1)

---
## v3.1.0

### Added: ConvRot INT8 IP-Adapter (PuLID) Runtime Support, EVA02 CLIP Preprocessor, and EVA02 Unload Fix

- **Added**: **ConvRot INT8 IP-Adapter support** - new `modules/ipadapter_int8_convrot.py` installs the runtime INT8 Linear payload of HSWQ ConvRot INT8 IP-Adapter packs before the float load and strips the `.weight_scale` / `.comfy_quant` sidecar keys, so `IPAdapterModel` no longer hands int8 tensors to `load_state_dict`.
- **Fixed**: **PuLID ConvRot INT8 packs failed to load** - `extensions-builtin/sd-webui-controlnet/scripts/ipadapter/ipadapter_model.py` `IPAdapterModel.__init__` built `image_proj_model` and `ip_layers` from the raw int8 tensors and raised `RuntimeError: Unexpected key(s) in state_dict: ... weight_scale / comfy_quant`; the int8 payload is now installed on the IP-Adapter graph and `To_KV` is built from the int8 layer shapes, because a fully quantised `ip_adapter` sub graph carries no float weight.
- **Added**: **the quantized modules keep `torch.nn.Linear` and execute a true W8A8 GEMM** - weights stay int8 in memory, the forward runs `comfy_kitchen` `int8_linear` with the ConvRot rotation applied online, float32 activations are cast to bfloat16 for the kernel and cast back, and other dtypes or CPU use a dequantised weight cached per `(device, dtype)`; a pack without `int8_tensorwise` markers keeps the unchanged float path.
- **Added**: **the EVA02 CLIP preprocessor PuLID depends on ships with the fork** - `extensions-builtin/sd-webui-controlnet-evaclip` registers `EVA02-CLIP-L-14-336`, which was missing and made `supported_preprocessor.unload_unused` raise `AttributeError: 'NoneType' object has no attribute 'name'` for the `ip-adapter_pulid` unit; `EVA02_CLIP_L_336_psz14_s6B.pt` is placed under the extension HF cache layout, so the preprocessor loads offline.
- **Fixed**: **the EVA02 preprocessor can be unloaded** - `preprocessor_evaclip.unload_model` parked the CLIP on the meta device, which torch cannot copy out of (`NotImplementedError: Cannot copy out of meta tensor`), and the base `Preprocessor.unload` only moved it to the CPU, so the weights stayed resident; the module is now released and rebuilt on the next load.
- **Summary**: HSWQ ConvRot INT8 IP-Adapter (PuLID) packs load and run without the sidecar-key error; verified on `ip-adapter_pulid_sdxl_hswq_convrot_int8`: 173/173 Linear layers installed (33 `image_proj` + 140 `ip_adapter`), `cond_emb` / `uncond_emb` finite with cosine 0.999993 / 0.999995 against the fp16 source, the CUDA kernel path matches the dequantised reference at 0.99994-0.99997 for bf16/fp16/fp32 inputs, and the EVA02 preprocessor unload frees 1713.2 MB of VRAM (1725.0 -> 11.8 MB) with a bit-identical result after reload.
- **Release Note**: [v3.1.0 Release](https://github.com/ussoewwin/A1111-for-Python3.14/releases/tag/v3.1.0)

---
## v3.0.9

### Added: ConvRot INT8 ControlNet Runtime Support

- **Added**: **ConvRot INT8 ControlNet support** - new `modules/controlnet_int8_convrot.py` installs the runtime INT8 Linear payload of HSWQ ConvRot INT8 ControlNet packs before the float load and strips the `.weight_scale` / `.comfy_quant` sidecar keys, so `load_state_dict` can no longer cast the int8 weights to float.
- **Fixed**: **int8 ControlNet checkpoints produced NaN** - `extensions-builtin/sd-webui-controlnet/scripts/cldm.py` `PlugableControlModel.__init__` fed the raw int8 tensors to `load_state_dict(strict=False)`, which cast them to float weights and poisoned the sampling output with NaN.
- **Added**: **the quantized modules keep `torch.nn.Linear` and execute a true W8A8 GEMM** - weights stay int8 in memory; the forward runs `comfy_kitchen` `int8_linear` with the ConvRot rotation applied online, and the instance-level forward shadows the class forward so the LoRA extension's float patch cannot corrupt the int8 payload; LoRA deltas are baked into the int8 weights and requantized.
- **Added**: **non-installed quantized layers are dequantised instead of loaded raw** - any pack layer whose module does not exist in the ControlNet graph is un-rotated to float before the load rather than left as int8.
- **Summary**: HSWQ ConvRot INT8 ControlNet packs load and execute without NaN; verified on `control_v11f1e_sd15_tile_hswq_convrot_int8`: 53/53 Linear layers installed, all 13 outputs finite, worst cosine 0.999726 against the fp16 source.
- **Release Note**: [v3.0.9 Release](https://github.com/ussoewwin/A1111-for-Python3.14/releases/tag/v3.0.9)

---

## v3.0.8

### Fixed: Explicit Checkpoint Loading, Robust ControlNet Infotext Parsing, and Prebuilt Flash-Attention 2 Wheels

- **Fixed**: **Checkpoint switching now loads the weights explicitly** - `modules/ui_settings.py` `run_settings_single` wrote the `sd_model_checkpoint` option and relied on its onchange callback (`wrap_queued_call` registered in `modules/initialize_util.py`) to reload the weights, so a switch returned immediately and the load only happened when the callback fired. The checkpoint path now writes the option without firing the callback and calls `sd_models.reload_model_weights()` directly, so the switch returns after the weights have been read, exactly once (`ffa183b5`).
- **Fixed**: **ControlNet infotext field is interpretable again** - `extensions-builtin/sd-webui-controlnet/internal_controlnet/args.py` `ControlNetUnit.parse` aborted the whole unit when A1111 wrapped the value in quotes (extra generation params containing a comma are written quoted) or when the unit's own validators rejected a single field (a ControlNet module whose preprocessor is not installed, an unknown display text). The parser now strips the surrounding quotes and drops only the fields the unit itself rejects while restoring the remaining ones, so pasting generation parameters no longer discards the whole ControlNet settings and the "legacy format infotext is no longer supported" warning is gone (`e33832f4`).
- **Updated**: **Flash-Attention 2 installs from prebuilt wheels on Windows and Linux** - `modules/launch_utils.py` no longer builds Flash-Attention 2 from source on Linux. Both platforms fetch the prebuilt `flash_attn-2.8.4+cu134torch2.15.0` cp314 wheel from Hugging Face, and the `blackwell` / `legacy` variant is picked from the local GPU compute capability (major >= 10 -> blackwell, otherwise legacy), so a Linux install needs no CUDA toolkit, no compiler and no source build. Verified on Ubuntu with an RTX 5060 Ti (compute capability 12.0): torch 2.15.0+cu134 with flash_attn 2.8.4, and `flash_attn_func` forward passes with finite output on both the causal and the non-causal path.
- **Summary**: Model switching in the settings UI is now a synchronous, observable load, pasting generation parameters keeps every ControlNet field the current extension can interpret instead of discarding all of them on the first unparsable token, and Flash-Attention 2 installs from the prebuilt 2.8.4 wheels on Windows and Linux instead of building from source on Linux.
- **Release Note**: [v3.0.8 Release](https://github.com/ussoewwin/A1111-for-Python3.14/releases/tag/v3.0.8)

---

## v3.0.7

### Updated: PyTorch 2.15.0+cu134 Install Stack, Flash-Attention 2 2.8.4 on Linux, and setuptools 84 Compatibility

- **Updated**: **PyTorch install stack moved to 2.15.0+cu134** - `modules/launch_utils.py` installs `torch==2.15.0+cu134` with `torchvision==0.29.2+cu134` from the cu134 index, and the default index and pip constraint resolve to cu134 as well. Verified in the fork venv: torch `2.15.0+cu134` (CUDA 13.4, `torch.cuda.is_available()` True), torchvision `0.29.2+cu134`.
- **Changed**: **Linux Flash-Attention 2 is built from the upstream 2.8.4 tree** - the PyPI release `2.8.3.post2` hardcodes `-std=c++17`, while torch 2.15 requires C++20 (`ATen/ATen.h` aborts with `#error C++20 or later compatible compiler is required to use ATen.`), so the Linux source build now installs from the upstream tree at commit `819ef26aae39a1838d0597090880e044230d9261` (`__version__ = 2.8.4`, `cxx_standard = c++20` when torch >= 2.13). `packaging`, `psutil` and `ninja` are installed before the build and `--no-build-isolation` is used, because `setup.py` resolves them through `setup_requires`.
- **Added**: **Windows Flash-Attention 2 wheel is selected by GPU architecture** - the cu134 + torch 2.15.0 cp314 wheel is chosen from the local GPU compute capability (Blackwell for compute capability major >= 10, legacy otherwise); both wheel URLs verified HTTP 200.
- **Added**: **The Ubuntu/WSL Flash-Attention 2 source build is pinned to `MAX_JOBS=5`** - the value is passed through a per-command environment (`custom_env`) for the FA2 pip invocation only, so the surrounding process environment is left untouched.
- **Fixed**: **setuptools 81+ removed `pkg_resources`** - `modules/textual_inversion/autocrop.py` imported `parse_version` from `pkg_resources`, which made the `postprocessing-for-training` extension fail to load with `ModuleNotFoundError: No module named 'pkg_resources'`; it now uses `packaging.version.parse`.
- **Updated**: **setuptools pinned to `>=84.2.1`** in both `requirements_versions_py314_windows.txt` and `requirements_versions_py314.txt`, matching the installed 84.2.1.
- **Updated**: **`albumentations` and `pydantic` pins relaxed to minimum versions** - `albumentations==1.4.3` -> `albumentations>=1.4.3` and `pydantic==1.10.25` -> `pydantic>=1.10.25` in the Windows requirements file.
- **Removed**: **the torchaudio install note** - no code imports torchaudio, so the note was dropped from the install defaults.
- **Updated**: **the vendored ComfyUI master tree was refreshed to v0.42.1**.
- **Summary**: The install stack now targets torch 2.15.0 on CUDA 13.4, the Linux Flash-Attention 2 build compiles against torch 2.15 through the upstream 2.8.4 tree instead of the C++17-limited PyPI release, the Ubuntu/WSL build parallelism is fixed at 5, and the setuptools 84 removal of `pkg_resources` no longer breaks extension loading at startup.
- **Release Note**: [v3.0.7 Release](https://github.com/ussoewwin/A1111-for-Python3.14/releases/tag/v3.0.7)

---

## v3.0.6

### Added: True Runtime INT8 Execution for ConvRot INT8 Checkpoints (SD1.5 and SDXL)

- **Added**: **SD1.5 ConvRot INT8 runtime support** — New `modules/sd15_int8_convrot.py` keeps the quantized weights resident as int8 instead of expanding them back to fp16, and runs a real W8A8 ConvRot GEMM: `comfy_kitchen.int8_linear` for Linear layers, and for Conv2d a rotated activation, im2col view, rowwise int8 quantization, `torch._int_mm` against the pre-rotated int8 weight, and a dequantization epilogue. The reference SD1.5 pack installs 282 layers (`conv2d=98 linear=184`) and holds 859.1 MB of int8 weights, against 1719.0 MB for the fp16 equivalent (`64d48fea`).
- **Added**: **SDXL ConvRot INT8 runtime support** — `modules/sdxl_int8_convrot.py` was rewritten from a dequantize-to-fp16 hook into the same runtime INT8 design. The reference SDXL pack installs 686 layers and holds 2221.8 MB of int8 weights, against the fp16 expansion that previously made the model larger than the int8 pack itself (`afaf9e49`).
- **Added**: **Quantized SDXL text encoders** — HSWQ SDXL packs also quantize the CLIP encoders (133 `conditioner.*` layers). Support now covers them: Linear and `NonDynamicallyQuantizableLinear` through the runtime INT8 Linear path, `token_embedding` through a row-gather Embedding shim, and the CLIP-G `out_proj` inside `nn.MultiheadAttention` through a parent-attention forward shim, because the fused projection is consumed functionally. CLIP-L checkpoint keys stored under `...transformer.text_model....` are re-keyed to the module namespace so the remaining float tensors (biases, LayerNorms) load correctly (`ca801ceb`).
- **Changed**: **Module types preserved for LoRA compatibility** — The quantized modules keep their original `torch.nn.Conv2d` / `torch.nn.Linear` classes: the `weight` parameter is replaced in place with the int8 payload and an instance-level `forward` is bound. This keeps the LoRA extension's exact-type checks working, and `half()` / `cuda()` no longer affect the int8 payload. LoRA deltas are read from the extension's loaded networks (read-only) and baked into the int8 weights through `calc_updown`, then re-rotated and requantized.
- **Fixed**: **Broken-layer detection in ConvRot INT8 packs** — Some layers in the published SDXL packs carry an all-zero int8 payload with a NaN weight scale (measured: CLIP-L layer 11, six layers). Such layers carry no weight information and would propagate NaN through the entire text encoder. They are now detected and left on the float path with an explicit warning instead of being silently quantized.
- **Fixed**: **SDXL hook no longer intercepts SD1.5 packs** — The ConvRot INT8 gates are now exclusive: SDXL is matched on the `conditioner.*` signature and SD1.5 on `cond_stage_model.*`, so each checkpoint reaches exactly one code path.
- **Summary**: Replaced the previous dequantize-to-fp16 behavior, which restored the full fp16 weight footprint and saved no VRAM, with real runtime INT8 execution for both SD1.5 and SDXL ConvRot INT8 checkpoints, including the quantized SDXL text encoders, while preserving LoRA application through the existing extension.
- **Release Note**: [v3.0.6 Release](https://github.com/ussoewwin/A1111-for-Python3.14/releases/tag/v3.0.6)

---

## v3.0.5

### Added: transformers 5.6+ Compatibility for the Flattened CLIPTextModel (SDXL CLIP Key Normalization)

- **Summary**: Added the transformers 5.6+ compatibility layer (`modules/transformers_compat.py` lazy import-hook shims for `HybridCache`/`no_init_weights`, eager submodule resolution in `sd_disable_initialization.py`, `transformers>=5.6.2` pin) and flattened-layout CLIP checkpoint-key normalization at model load in `sd_models.py`, fixing silently dropped SDXL CLIP weights that corrupted output; SDXL/SD1.5 verified generating normal images on transformers 5.20.1.
- **Release Note**: [v3.0.5 Release](https://github.com/ussoewwin/A1111-for-Python3.14/releases/tag/v3.0.5)

---

## v3.0.4

### Fixed: Early NumPy 2.5.3 Validation & Self-Healing Against False "Torch is not able to use GPU" Startup Crash

- **Fixed**: **Early NumPy 2.5.3 Validation & Self-Healing** — Added verification and self-healing for `numpy==2.5.3` before `_apply_torch_stack_pip_constraint` and `torch.cuda.is_available()` GPU check in `modules/launch_utils.py`. When a previous startup or uninstall leaves a corrupted/partial `site-packages/numpy` directory without `__init__.py`, Python imports it as a PEP 420 namespace package; `torch.testing._comparison` importing `numpy` then crashes with `AttributeError: module 'numpy' has no attribute 'ndarray'`, which previously aborted `launch.py` with a false `RuntimeError: Torch is not able to use GPU`. Corrupted residual directories are now purged and `numpy==2.5.3` is cleanly installed before PyTorch GPU checks (`6d3613db`).
- **Fixed**: **Startup Reinstall Guard** — Wrapped startup `pip uninstall` and `--no-cache-dir` reinstalls for `numpy==2.5.3` and `scipy==1.16.1` with `check_run_python` verification. Redundant destructive uninstall/reinstall cycles on every launch are eliminated when the packages are already intact, preventing partial-uninstall corruptions (`6d3613db`).
- **Summary**: Resolved startup deadlocks caused by corrupted NumPy namespace packages crashing PyTorch GPU checks, and eliminated redundant startup package reinstalls.
- **Release Note**: [v3.0.4 Release](https://github.com/ussoewwin/A1111-for-Python3.14/releases/tag/v3.0.4)

---

## v3.0.3

### Updated: NumPy 2.5.3 Pinned Across Startup and Requirements

- **Updated**: **NumPy 2.4.6 → 2.5.3** — the startup force-pin in `modules/launch_utils.py` is raised from `numpy==2.4.6` to `numpy==2.5.3` (early install before `-r`, plus post-extension re-pin; PyPI `scipy==1.16.1` retained), and `requirements_versions_py314.txt` / `requirements_versions_py314_windows.txt` are pinned to `numpy==2.5.3` (`ec24aa60`).
- **Fixed**: **numba / NumPy compatibility** — numba upgraded to `0.67.0` (`llvmlite 0.49.0`), which requires `numpy<2.6` and therefore coexists with NumPy 2.5.3; the former `numpy<2.5` conflict from numba `0.66.0` is resolved and `facexlib==0.3.0` remains functional (`ec24aa60`).
- **Summary**: NumPy lifted to 2.5.3 in both the startup pin and the Python 3.14 requirement files, with numba 0.67.0 / llvmlite 0.49.0 keeping the numba-dependent `facexlib` working.
- **Release Note**: [v3.0.3 Release](https://github.com/ussoewwin/A1111-for-Python3.14/releases/tag/v3.0.3)

---

## v3.0.2

### Fixed: Restore Direct Flash-Attention 2 Auto-Detection, Priority, and Forge-Standard Kernel Proof Logging

- **Fixed**: **Direct Flash-Attention 2 Auto-Detection** — Direct `flash_attn` import and capability detection is now performed automatically at startup regardless of whether `--flash-attention` CLI flag is explicitly passed. When `flash_attn` is present in the environment, the direct execution pipeline is available out of the box (`5c9084da`).
- **Fixed**: **Optimizer Priority & Automatic Selection** — `SdOptimizationFlashAttn` priority raised to `110` (highest priority, above `xformers` 100, `Doggettx` 90, and `SDP` 80/70). Removed the obsolete `not shared.xformers_available` constraint from `is_available()`. In `modules/sd_hijack.py`, `apply_optimizations()` now properly prioritizes direct Flash-Attention under `Automatic` cross-attention optimization unless an explicit CLI optimizer flag (`--xformers`, `--opt-sdp-attention`, etc.) is supplied (`5c9084da`).
- **Added**: **Forge-Standard Kernel Proof Logging** — Aligned with Forge-Nunchaku (`backend/attention_backend_info.py`) kernel proof principles: `[A1111] FA-2 kernel ran: <module>.<func> ver=<ver> file=<path>` is emitted strictly **after** the real CUDA kernel returns successfully (logged once per generation job). If kernel execution fails, an honest fallback notice (`[A1111] FA-2 kernel NOT used — flash_attn_func failed (...); fallback pytorch SDPA`) is output before delegating to SDPA/sub_quad (`5c9084da`).
- **Fixed**: **Removal of Premature xformers Log** — Removed the unconditionally hardcoded `print("[A1111] xformers.memory_efficient_attention called ...")` from `modules/processing.py` `process_images_inner()`. Attention kernel logging now accurately reflects the optimizer actually executing (`5c9084da`).
- **Summary**: Restored direct Flash-Attention 2 priority and auto-detection, aligned attention execution proof logging with Forge-Nunchaku kernel standards, and cleaned up premature log outputs.
- **Release Note**: [v3.0.2 Release](https://github.com/ussoewwin/A1111-for-Python3.14/releases/tag/v3.0.2)

---

## v3.0.1

### Added: SDXL ConvRot INT8 / NVFP4 Checkpoint Support

- **Added**: **SDXL ConvRot INT8 checkpoint loading** ? `modules/sdxl_int8_convrot.py` (new) plus a fully isolated hook in `modules/sd_models.py`. Checkpoints quantized with the ComfyUI-native `comfy_quant` format (`int8_tensorwise`, optional `convrot:true`) are detected via `.comfy_quant` keys and **offline-dequantized + Hadamard-unrotated at load time**, then flow through the standard A1111 float16 pipeline (`96a80ed7`). Plain INT8 (scalar scale), ConvRot Linear (`W_rot = W @ H^T`, row-wise `[out,1]` scale) and ConvRot Conv2d (in_channels rotation, channel-wise `[out,1,1,1]` scale) are all supported.
- **Added**: **SDXL ConvRot NVFP4 checkpoint loading** ? NVFP4 (E2M1 packed) Linear layers in mixed-pack checkpoints are dequantized via `comfy_kitchen.dequantize_nvfp4` (padded->logical crop via `orig_shape`), with ConvRot Hadamard unrotate; Conv2d layers in the same checkpoint use the INT8 path (`27891d83`).
- **Fixed**: Combined stats dict `skipped` key collision between the NVFP4 and INT8 passes (NVFP4 counter renamed to `nvfp4_skipped`) (`181e3783`).
- **Docs**: Full technical documentation for the INT8/NVFP4 ConvRot implementation in `docs/SDXL_ConvRot_INT8_NVFP4_Technical_Documentation.md` (`07fa0b3f`).
- **Isolation guarantee**: the dequantize hook is a strict no-op for any checkpoint without `.comfy_quant` keys; no monkey-patches, no custom layer injection, no forward-path changes. Non-quantized SD1.5/SD2/SDXL/fp16/fp8 checkpoints are completely unaffected.
- **Summary**: SDXL ConvRot INT8 + NVFP4 (mixed-pack) checkpoint support via offline dequantize/unrotate at load time, with complete isolation from all other model formats.
- **Release Note**: [v3.0.1 Release](https://github.com/ussoewwin/A1111-for-Python3.14/releases/tag/v3.0.1)

---


## v3.0.0

### 🎉 MAJOR UPDATE: v3.0.0 - Python 3.14 Full Renewal!

- **Summary**: Full renewal for **Python 3.14** — this fork now targets Python 3.14 only (`webui.sh` / install docs / runtime gate). Default first-install CUDA stack is `torch==2.13.0+cu132` and `torchvision==0.28.0+cu132` (torchaudio omitted; matches FA2 `2.8.4+cu132torch2.13.0`), with Windows FA2 prebuilt wheels and Linux FA2 source builds against CUDA toolkit 13.2. Includes the CPython 3.14 `shared.sd_model` LOAD_ATTR shadow fix, **`numpy==2.4.6` / `scipy==1.16.1` from PyPI** (all platforms; `facexlib==0.3.0` enabled; not the interim `1.26.4` local wheel), **first-install PyPI `onnxruntime-gpu`** (Windows / Linux; macOS `onnxruntime`), Gradio pins for 3.14, and README / Linux–macOS launch alignment to the same stack.
- **Release Note**: [v3.0.0 Release](https://github.com/ussoewwin/A1111-for-Python3.14/releases/tag/v3.0.0)

---

## v2.3.5

- **Fixed**: **RES4LYF hybrid `*4h4s` sampler IndexError** — `lawson45-gen-mod_4h4s` / `lawson45-gen-mod_4h4s_ode` crashed mid-run with `IndexError: index 4 is out of bounds for dimension 0 with size 4` in `rk_sampler_beta.py` when rotating `data_prev_`. A1111 shim (`modules/a1111_res4lyf_shim.py`) expands the hardcoded size-4 history buffers to 8 for the duration of a RES4LYF sample; `modules/RES4LYF/` is left unmodified (`302589c0`).
- **Docs**: README Key Features notes native RES4LYF sampler support; technical write-up for the IndexError fix (`4bdb17e6`, `54ac6e36`).
- **Summary**: RES4LYF `4h4s` hybrid sampler crash fix via A1111-side shim; README / docs for RES4LYF support.
- **Release Note**: [v2.3.5 Release](https://github.com/ussoewwin/A1111-for-Python3.12/releases/tag/v2.3.5)

---

## v2.3.4

- **Added**: **LoRA load logging** — when the active LoRA stack changes, `extensions-builtin/Lora/networks.py` prints per-file UNet/CLIP load lines (loaded key count, multiplier, skipped keys) to the console; duplicate prompts are suppressed via a fingerprint of loaded networks (`3798a083`).
- **Fixed**: **SDXL LoRA layer mapping** — SDXL upsampler conv keys map to `output_blocks_*_2_conv` (not SD1.x `type=1` on `up_blocks_0`); SDXL CLIP/OpenCLIP alias keys and Forge-style diffusers lookup paths so more LoRA keys resolve (`3798a083`).
- **Summary**: Console LoRA load diagnostics and SDXL-focused network layer mapping fixes.
- **Release Note**: [v2.3.4 Release](https://github.com/ussoewwin/A1111-for-Python3.12/releases/tag/v2.3.4)

---

## v2.3.3

- **Added**: **RES4LYF samplers and schedulers** — ComfyUI RES4LYF integration for A1111 via `modules/a1111_res4lyf_samplers.py` and `modules/a1111_res4lyf_shim.py`. Registers RES4LYF-derived sampling methods (including dynamic RK variants) plus schedulers `beta57` and `bong_tangent` in the native txt2img/img2img UI. Vendored `ComfyUI-master/` on `sys.path` for `comfy.*` runtime imports; `modules/RES4LYF/` is left unmodified.
- **Added**: Startup hook in `modules/initialize.py` — calls RES4LYF registration immediately after `sd_samplers.set_samplers()`.
- **Fixed**: **RES4LYF / A1111 sampler name collision** — when a RES4LYF sampler name matches a built-in A1111 sampler (e.g. `dpmpp_2m`, `euler`), the RES4LYF entry is skipped so standard samplers keep working (`a194ea56`).
- **Summary**: Native A1111 UI support for RES4LYF samplers and schedulers (Forge-style glue + execution shim).
- **Release Note**: [v2.3.3 Release](https://github.com/ussoewwin/A1111-for-Python3.12/releases/tag/v2.3.3)

---

## v2.3.2

- **Summary**: Documentation only — restored `md/A1111_Img2Img_Forge_Tiled_VAE_Integration.md` to the pre-v2.3.1 integration scope; added standalone Forge tiled VAE encode NaN fix write-up in `md/A1111_Forge_Tiled_VAE_Encode_NaN_Fix_Explained.md` (code unchanged from v2.3.1 commit `1e2f758a`).
- **Release Note**: [v2.3.2 Release](https://github.com/ussoewwin/A1111-for-Python3.12/releases/tag/v2.3.2)

---

## v2.3.1

- **Fixed**: **ControlNet per-tile cache after latent canvas rebuild** — when MultiDiffusion realigns the latent canvas (e.g. Forge tiled VAE encode `240×252` → `241×252`), `batched_bboxes` is recalculated but `control_tensor_batch` was still sized for the init-time tile count. Noise Inversion + ControlNet tile then crashed at step 0 with `IndexError: list index out of range` in `switch_controlnet_tensors`. `_rebuild_latent_canvas()` now calls `_rebuild_controlnet_tile_cache()` to rebuild per-tile hints from `org_control_tensor_batch` (`1cf51f90`).
- **Fixed**: **Forge tiled VAE encode NaN / narrow crash** — VAE encoder returns `floor(H/8)` latent rows but `tiled_scale` buffers use `round(H/8)`. On pass[1] wide tiles (e.g. `1024×256` with image `H=966`) end-align left row 0 as `out_div==0` → NaN; padding the encoder input overshot when `floor==round` (e.g. `H=954`) and crashed `narrow`. Last-tile output is now replicate-padded at the trailing edge in `tiled_scale_multidim` (`1e2f758a`).
- **Summary**: img2img MultiDiffusion + ControlNet tile + Noise Inversion — ControlNet tile cache after canvas realign; Forge tiled VAE encode NaN fix.
- **Release Note**: [v2.3.1 Release](https://github.com/ussoewwin/A1111-for-Python3.12/releases/tag/v2.3.1)

---

## v2.3

- **Added**: **Forge-parity tiled VAE encode/decode** — new `modules/forge_tiled_vae.py` patches SDXL `DiffusionEngine` and SD1.5/2.x `LatentDiffusion` `encode_first_stage` / `decode_first_stage` with Forge-style 3-pass tiled processing and a progress bar. When MultiDiffusion Tiled VAE is enabled in the UI, legacy `VAEHook` in `tilevae.py` is bypassed in favor of the Forge path (`modules/sd_models_xl.py` applies the patch on SDXL load).
- **Fixed**: **img2img bookend VRAM spikes** — full-resolution VAE encode at the start and decode at the end of img2img (MultiDiffusion + ControlNet tile + Noise Inversion) no longer run as monolithic full-res passes; tiled bookends cap per-tile VRAM on ~16GB GPUs.
- **Fixed**: **Forge tiled encode scale** — encode tile blending no longer uses `downscale=True`, which mis-mapped pixel→latent coordinates and shifted H/W relative to the MultiDiffusion latent canvas (`88d89476`).
- **Fixed**: **Noise Inversion / ControlNet hint sizing** — `abstractdiffusion.py` and `multidiffusion.py` align the latent canvas and ControlNet hints to the input latent size for Noise Inversion (`88d89476`).
- **Fixed**: **MultiDiffusion latent canvas alignment** — asymmetric `pixel_to_latent_h` (floor) / `pixel_to_latent_w` (ceil) replace uniform `// 8` sizing; canvas is rebuilt from the input latent when shapes differ; removed `org_func` full-UNet fallback on size mismatch that caused VRAM explosions (`24aefab9`).
- **Fixed**: **Forge VAE edge-tile NaN** — edge tiles in tiled encode/decode no longer produce NaNs when latent width is not a multiple of 8 (`24aefab9`).
- **Fixed**: **Noise Inversion noise/x canvas alignment** — `sample_img2img` aligns `noise` and `x` to `p.init_latent` shape before `renoise_mask` setup, fixing `RuntimeError: The size of tensor a (231) must match the size of tensor b (232)` when Forge tiled VAE uses ceil for latent width (`fd306900`).
- **Summary**: img2img 16GB VRAM stability — Forge Tiled VAE bookends + MultiDiffusion tiled UNet integration without UI setting changes.
- **Technical details**: Refer here for the full technical write-up: [A1111 Img2Img Forge Tiled VAE Integration](A1111_Img2Img_Forge_Tiled_VAE_Integration.md).
- **Release Note**: [v2.3 Release](https://github.com/ussoewwin/A1111-for-Python3.12/releases/tag/v2.3)

---

## v2.2

- **Fixed**: **ControlNet SDXL bf16 dtype mismatch with LoRA** — SDXL UNet in bf16 with ControlNet hooked and LoRAs loaded could crash at step 0 with `RuntimeError: mat1 and mat2 must have the same dtype, but got Float and BFloat16` in main UNet `time_embed` (`hook.py`). Timestep embeddings stayed float32 while LoRA-patched Linear weights were bf16; autocast is a no-op for bf16 on this fork. Aligned dtypes in `extensions-builtin/sd-webui-controlnet` (`hook.py`, `cldm.py`, `controlnet_model_guess.py`); `extensions-builtin/Lora/networks.py` unchanged.
- **Summary**: ControlNet Union Pro Max SDXL + multiple LoRAs + Hi-Res Fix on bf16; technical write-up in `md/A1111_ControlNet_SDXL_bf16_dtype_fix.md`.
- **Release Note**: [v2.2 Release](https://github.com/ussoewwin/A1111-for-Python3.12/releases/tag/v2.2)

---

## v2.1

- **Fixed**: **PCM / Turbo SDXL speed LoRA key mapping** — `convert_diffusers_name_to_compvis()` in `extensions-builtin/Lora/networks.py` now maps `lora_unet_up_blocks_*_upsamplers_0_conv` to `diffusion_model_output_blocks_{N}_2_conv` (upsampler type=2) instead of the wrong `_1_conv` slot. Kohaku-ss / Diffusers-format PCM LoRAs (e.g. `pcm_sdxl_normalcfg_16step_converted.safetensors`) no longer show `3/2364 unmatched keys` and apply correctly on A1111, matching Forge and ComfyUI behavior.
- **Summary**: PCM and Turbo-style SDXL speed LoRA support via upsampler CompVis mapping fix; technical write-up in `md/A1111_PCM_LoRA_Mapping_Fix.md`.
- **Release Note**: [v2.1 Release](https://github.com/ussoewwin/A1111-for-Python3.12/releases/tag/v2.1)

---

## v2.0

### MAJOR UPDATE: Pony and Illustrious (IL) SDXL — Full Support

**The first A1111 fork to fully support Pony and Illustrious SDXL models on native A1111 — including LoRA.**

For years, SDXL derivative models (Pony Diffusion, WAI Illustrious, etc.) were unreliable on A1111: noisy images, LoRAs that seemed to do nothing, and `RuntimeError: attn_mask shape` on load. Users often had to switch to ComfyUI or Forge. **v2.0 resolves the root cause and makes Pony / IL first-class on this fork.**

- **Added**: **Full Pony series support** — base txt2img / img2img and LoRA application verified on Pony-family SDXL checkpoints.
- **Added**: **Full Illustrious (IL) series support** — base generation and LoRA verified on WAI Illustrious and related IL checkpoints.
- **Fixed**: **SDXL CLIP-G `batch_first` compatibility for open_clip 3.1.0** — conditional NLD/LND permute in `repositories/generative-models/sgm/modules/encoders/modules.py` so A1111 matches ComfyUI/Forge text-encoding behavior when `open_clip` sets `batch_first=True` on `nn.MultiheadAttention`. This was the actual root cause of noise, broken LoRA effects, and load-time `attn_mask` shape errors on Pony / IL (not CLIP-L layer selection, not v-prediction, not UNet dtype hacks).
- **Fixed**: **Model load failures** — `RuntimeError` on CLIP-G load (attn_mask vs tensor shape mismatch) no longer occurs on affected checkpoints.
- **Fixed**: **LoRA effectiveness** — style and character LoRAs on Pony / IL checkpoints apply correctly after the CLIP-G fix (previously embeddings were wrong, so LoRAs appeared ineffective).
- **Removed**: **Obsolete CLIP-G workaround** — temporary `attn_mask` disable hack in `modules/sd_hijack_open_clip.py` (no longer needed after the `batch_first` fix).
- **Reverted**: **Filename-based v-prediction auto-detection** — removed the hack that mis-detected Pony / IL as v-pred models; these models use eps prediction, not v-prediction.
- **Verified**: Pony / IL base generation and LoRA on **Flash-Attention 2.9.1**, **PyTorch 2.12.1+cu132**, **open_clip 3.1.0**, **Python 3.12.10** (see environment table in technical doc).

- **Summary**: Major release — full Pony and Illustrious SDXL support (base + LoRA) via CLIP-G `batch_first` fix for open_clip 3.1.0; v-prediction filename hack reverted; documented in `md/A1111_SDXL_CLIP_Fix.md`.
- **Release Note**: [v2.0 Release](https://github.com/ussoewwin/A1111-for-Python3.12/releases/tag/v2.0)

---

## v1.15

- **Summary**: Simplified ADetailer face detection to a YOLO-only inference path. Removed the unused InsightFace hybrid detection branch (`hybrid_face_predict` and related overlap logic) that was not used at runtime; all models now call `ultralytics_predict()` directly.

---

## v1.14

- **Summary**: Fixed img2img CUDA OOM when MultiDiffusion + Tiled VAE is enabled. Removed the "tiny input" short-circuit in `tilevae.py` that skipped tiling and caused global VAE encoder attention to OOM. Forced `chunk_threshold=0` in all `sub_quad_attention` call sites so the "fits VRAM" fast path (which routes to a non-chunked `torch.bmm` on the full `(seq_len, seq_len)` matrix) is never taken. Hardened `memmon.py` with `try/except` around `cuda_mem_get_info` and `memory_stats` so the memory monitor survives sticky CUDA errors after an OOM.
- **Release Note**: [v1.14 Release](https://github.com/ussoewwin/A1111-for-Python3.12/releases/tag/1.14)

---

## v1.13

- **Summary**: Hardened Multidiffusion Tiled VAE attention fallback behavior to avoid SDPA-triggered OOM cascades, with recovery-oriented fallback sequencing and detailed technical documentation.
- **Release Note**: [v1.13 Release](https://github.com/ussoewwin/A1111-for-Python3.12/releases/tag/1.13)

---

## v1.12

- **Summary**: Unified SciPy install flow across all platforms to install `scipy==1.16.1` from PyPI, removing the Windows-specific HuggingFace wheel dependency that caused startup stalls.
- **Updated**: `modules/launch_utils.py` now uses a single cross-platform SciPy install path (`pip install --no-cache-dir scipy==1.16.1`).
- **Release Note**: [v1.12 Release](https://github.com/ussoewwin/A1111-for-Python3.12/releases/tag/1.12)

---

## v1.11

- **Added**: **ControlNet** (`sd-webui-controlnet`) is now vendored as a built-in extension under `extensions-builtin/sd-webui-controlnet` (no nested `.git`), same pattern as other built-ins.
- **Added**: On startup, if the extension still exists under `extensions/`, it is automatically moved to `extensions-builtin/` (`migrate_controlnet_to_builtin` in `modules/launch_utils.py`).
- **Added**: ControlNet runtime dependencies are integrated into main Python 3.12 requirement files (`requirements_versions_py312.txt` and `requirements_versions_py312_windows.txt`). Note: `mediapipe` is excluded per project policy (v1.07).
- **Removed**: `install.py` from built-in copy; dependencies are now managed by the main requirement files.

---

## v1.10

- **Added**: **Aspect Ratio selector** (`forge_aspect_ratio`) is added as a built-in extension under `extensions-builtin/forge_aspect_ratio`.
- **Added**: Built-in aspect ratio logic is adapted from **ControlAltAI-Nodes** for A1111 integration.
- **Updated**: Replaced previous AR implementation (`sd-webui-ar`) with the new built-in aspect ratio extension.

---

## v1.09

- **Added**: **FreeU** (`sd-webui-freeu`) is now vendored as a built-in extension under `extensions-builtin/sd-webui-freeu` (no nested `.git`), same pattern as other built-ins.
- **Added**: On startup, if the extension still exists under `extensions/`, it is automatically moved to `extensions-builtin/` (`migrate_freeu_to_builtin` in `modules/launch_utils.py`).
- **Note**: FreeU has no external Python package dependencies beyond stdlib; no entries added to requirement files.

---

## v1.08

*Tag range: `1.07`..`1.08`*

- **Added**: **sd-dynamic-thresholding** (`sd-dynamic-thresholding`) is now vendored as a built-in extension under `extensions-builtin/sd-dynamic-thresholding` (no nested `.git`), same pattern as other built-ins.
- **Added**: On startup, nested `.git` under the built-in copy is removed; if the extension still exists under `extensions/`, it is automatically moved to `extensions-builtin/` (`migrate_sd_dynamic_thresholding_to_builtin` in `modules/launch_utils.py`).
- **Updated**: `README.md` — license section lists the upstream repository and MIT license.

---

## v1.07

*Tag range: `1.06`..`1.07`*

- **Updated**: ADetailer face detection completely replaced — `mediapipe` is no longer used; all mediapipe-based models (`mediapipe_face_short`, `mediapipe_face_full`, `mediapipe_face_mesh`, `mediapipe_face_mesh_eyes_only`) now route through InsightFace.
- **Fixed**: Removed mediapipe `--no-deps` install logic from `modules/launch_utils.py` (no longer needed).
- **Fixed**: Cleaned up mediapipe-related comments from `requirements_versions_py312.txt` and `requirements_versions_py312_windows.txt`.

---

## v1.06

*Tag range: `1.05`..`1.06`*

- **Added**: **WD14-tagger** (`stable-diffusion-webui-wd14-tagger`) is now vendored as a built-in extension under `extensions-builtin/stable-diffusion-webui-wd14-tagger` (no nested `.git`), same pattern as other built-ins.
- **Updated**: WD14-tagger runtime dependencies are integrated into main Python 3.12 requirement files (`requirements_versions_py312.txt` and `requirements_versions_py312_windows.txt`) to ensure install-time consistency. Only packages not already covered by the main list are added (`deepdanbooru`, `jsonschema`, `opencv_contrib_python`).
- **Updated**: `extensions-builtin/stable-diffusion-webui-wd14-tagger/install.py` now skips its own pip install path when loaded from `extensions-builtin`, preventing duplicate dependency installation.

---

## v1.05

*Tag range: `1.04`..`1.05`*

- **Added**: **Multidiffusion upscaler** (`multidiffusion-upscaler-for-automatic1111`) is now vendored as a built-in extension under `extensions-builtin/multidiffusion-upscaler-for-automatic1111` (no nested `.git`), same pattern as other built-ins.
- **Added**: On startup, if the extension still exists under `extensions/`, it is automatically moved to `extensions-builtin/` and any nested `.git` under the built-in copy is removed (`migrate_multidiffusion_to_builtin` in `modules/launch_utils.py`).

---

## v1.04

*Tag range: `1.03`..`1.04` (2026-04-23)*

- **Added**: ADetailer is now vendored as a built-in extension under `extensions-builtin/adetailer` (no nested `.git`), so it ships with the main repository.
- **Updated**: ADetailer runtime dependencies are integrated into main Python 3.12 requirement files (`requirements_versions_py312.txt` and `requirements_versions_py312_windows.txt`) to ensure install-time consistency.
- **Updated**: `extensions-builtin/adetailer/install.py` now skips its own pip install path when loaded from `extensions-builtin`, preventing duplicate dependency installation.
- **Fixed**: Startup no longer crashes when the default `localizations` directory is missing (`modules/localization.py` now checks directory existence before listing).
- **Fixed**: Removed `mediapipe` from global requirements to resolve pip dependency conflict with pinned `protobuf==7.34.1` + `tensorflow==2.20.0`; mediapipe is now ensured via no-deps install path so ADetailer mediapipe detectors remain usable without downgrading protobuf.
- **Fixed**: [v1.07 backport] Replaced `mediapipe` with `insightface` for all ADetailer face detection; mediapipe dependency and `--no-deps` install logic completely removed from the main codebase.

---

## v1.03

*Tag range: `1.02`..`1.03` (2026-04-22 to 2026-04-23)*

- **Added**: Cross-platform Python 3.12 startup support — created `requirements_versions_py312.txt` for Linux / macOS (byte-identical to the Windows file), resolving the `FileNotFoundError` that blocked non-Windows Python 3.12 users.
- **Added**: Flash-Attention 2 platform branching in `modules/launch_utils.py` — Windows uses prebuilt wheel `flash_attn-2.8.3+cu130torch2.10.0`, Linux source-builds `flash-attn==2.8.3` via PyPI (`--no-build-isolation`, ~30 min, requires CUDA toolkit), macOS is skipped (FA2 requires CUDA).
- **Added**: SciPy platform branching — Windows uses HuggingFace prebuilt `scipy-1.16.1-cp312-cp312-win_amd64` wheel forced via `--no-deps --no-index`; Linux / macOS use PyPI `scipy==1.16.1`.
- **Added**: `clip.py` `pkg_resources` auto-fix path branched by platform — Windows `venv/Lib/...`, Linux / macOS `venv/lib/pythonX.Y/...` (dynamic `sys.version_info`).
- **Added**: OOM prevention + Flash-Attention 2 direct-load optimizations promoted from the A1111 working tree into the fork.
- **Added**: `md/FA2_direct_load_design.md` — English design document for direct Flash-Attention 2 kernel loading (bypassing xformers).
- **Added**: `md/LINUX_MAC_PY312_STARTUP_FIX.md` — English design document for the Linux / macOS startup fix.
- **Added**: `md/INCIDENT_2026-04-22_A1111_Cursor_git_disabled.md` — incident record for the `.git` → `.git_disabled` rename event.
- **Added**: `md/CHANGELOG.md` — per-release notes (this document) covering v1.01 through v1.03, linked from README.
- **Updated**: PyTorch **2.9.1+cu130 → 2.10.0+cu130**.
- **Updated**: Flash-Attention 2 wheel **`2.8.3+cu130torch2.9.1` → `2.8.3+cu130torch2.10.0`** (Windows).
- **Updated**: transformers baseline raised to **5.4.0+** (4.x shims dropped throughout).
- **Updated**: protobuf **4.25.2 → 7.34.1**.
- **Updated**: `configs/v1-inference.yaml` normalized to 2-space indentation while preserving `use_checkpoint: True` (gradient checkpointing, VRAM saving).
- **Updated**: `md/PYTHON312_COMPATIBILITY.md` rewritten for the 1.03 codebase, narrowed strictly to Python 3.12 scope, and translated to English.
- **Updated**: README rewritten for 1.03 — per-OS Installation sections (Windows / Linux / macOS), Default Package Versions table, How Linux / macOS support works, Changelog link.
- **Fixed**: `AttributeError` during quick model load caused by transformers ≥ 5 API changes (`sd_disable_initialization.py` shim removed, `import_hook.py` / `initialize.py` 4.x shims removed).
- **Removed**: Reference to non-existent `requirements_versions_py312_fallback.txt` from documentation.
- **Guarantee**: Windows install flow is byte-identical to pre-1.03 — all Linux / macOS branches are additive.

---

## v1.02

*Tagged commit: `80729aa` (2026-04-22)*

- **Added**: Self-contained installation — all repository dependencies (`ldm`, `sgm`, `k_diffusion`, `BLIP`, `assets`) vendored under `repositories/` so first-time setup performs **no external `git clone`** calls.
- **Fixed**: `RuntimeError: Couldn't fetch assets.` and `fatal: not a git repository` failures on restricted / offline environments.
- **Updated**: README release-notes section now links to GitHub Releases instead of inlined content.

---

## v1.01

*Tagged commit: `b456793` (2025-11-18)*

- **Added**: Direct Flash-Attention 2 kernel load path — FA2 is loaded directly without going through xformers.
- **Updated**: PyTorch baseline to **2.9.1+cu130**.
- **Updated**: Flash-Attention 2 pinned to **`2.8.3+cu130torch2.9.1`**.
- **Fixed**: transformers `GenerationMixin` import corrected for newer releases.
- **Removed**: `xformers` auto-install block (FA2 is loaded directly; xformers no longer required).
- **Removed**: Japanese text from README in favor of English.

---

## Related documents

- [`PYTHON312_COMPATIBILITY.md`](PYTHON312_COMPATIBILITY.md) — Python 3.12 compatibility overview.
- [`LINUX_MAC_PY312_STARTUP_FIX.md`](LINUX_MAC_PY312_STARTUP_FIX.md) — Linux / macOS startup fix design.
- [`FA2_direct_load_design.md`](FA2_direct_load_design.md) — FA2 direct kernel load design.
- [`INCIDENT_2026-04-22_A1111_Cursor_git_disabled.md`](INCIDENT_2026-04-22_A1111_Cursor_git_disabled.md) — `.git` rename incident record.
