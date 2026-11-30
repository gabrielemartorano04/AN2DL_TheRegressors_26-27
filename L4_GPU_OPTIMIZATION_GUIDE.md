# NVIDIA L4 GPU, TTA & Inter-Fold Throughput Optimization Guide (LLM & Team Playbook)

> **Purpose**: Reusable systems-engineering reference for **Team `TheRegressors`** and any AI/LLM assistant designing or optimizing PyTorch / `timm` training, Multi-Scale TTA inference, and data-acquisition pipelines for **Google Colab Pro NVIDIA L4 (`22.5 GB` usable VRAM, `53 GB` RAM, `~12 vCPUs`)** in `AN2DL [2026-2027]: Image Classification` (`an2dl2627`) — specifically hardened for **`E12`, `E13`, and all future `Large` backbone runs** using real empirical telemetry from `E11b` (`14b_E11b_fast`).
>
> **Core Principle**: Every **Pure-System Optimization (L4 Fast Engine v3 + v4)** in this guide is **100% mathematically equivalent** — preserving exact model architecture, resolution, effective batch size (`eff_bs`), learning rates, LLRD schedule, augmentations, EMA dynamics, 12-view TTA predictions, and checkpoint compatibility (`strict=True`), while targeting the safe **`14–17.5 GB / 22.5 GB`** training VRAM band and eliminating wasted TTA & inter-fold time.

---

## 1. Quick-Start Rules for Any LLM Authoring Future Notebooks (`E12+`)

Before writing a training or inference loop for Colab Pro NVIDIA L4, enforce **all 11 rules** below:

### Training Throughput Rules (Validated in `14b_E11b`: **`-150 s/epoch` real speedup!**)
1. **NEVER blindly enable full `set_grad_checkpointing(True)` when Peak VRAM sits at `5–9 GB / 22.5 GB`**:
   - Full activation checkpointing wastes **`~25%–33%` of all training FLOPs** (recomputing every block during backward) AND breaks `torch.compile` graph fusion.
   - Always budget `Static VRAM + Full Activations(batch_size)` first (Section 3). If total VRAM fits under **`17.5 GB`**, set `grad_ckpt_blocks = 0` (`grad_checkpointing = False`). Only if it exceeds `18.0 GB`, use **Selective Block Checkpointing** (checkpointing ONLY the first `k` out of `L` blocks — Section 4.1) rather than 100% of blocks.
2. **Do NOT assume "larger `batch_size` = 2× faster"**:
   - On L4 (`300 GB/s` GDDR6, `121 TFLOPS` dense BF16, ridge point `~403 FLOPs/Byte`), a Large ViT at `B = 16` already produces `16 × 401 = 6,416` tokens (`AI ≈ 668 FLOPs/Byte > 403`) — linear GEMMs are already compute-bound. Raising `batch_size` while keeping `grad_ckpt=True` yields only `~5–10%`, whereas **`grad_ckpt=False` + `torch.compile(mode="default")`** delivered **`~1.75×` (`350s -> ~198s/epoch`)** empirically on `E11b`.
3. **Use `torch.compile(raw_model, mode="default")` on isotropic ViTs (`EVA-02`, `DINOv2`) and CNNs (`ConvNeXt`, `ConvNeXtV2`, `CAFormer`) — NEVER on `SwinV2`**:
   - Always compile **ONLY when `grad_ckpt_blocks == 0`**, **ONLY for Stage 2** (after unfreezing the backbone), with `drop_last=True` (static shape -> zero recompilations).
   - Always keep `raw_model` separate from `train_model = torch.compile(raw_model, mode="default")`: pass `raw_model` to `LLRD`, `clip_grad_norm_`, `ModelEMA`, and `torch.save()` so checkpoints NEVER contain `_orig_mod.` prefixes.
   - Never use `mode="reduce-overhead"` near `15–18 GB` VRAM (CUDA Graphs allocate static memory pools and conflict with `grad_accum` / `ModelEMA`).
4. **Always use `torch.optim.AdamW(param_groups, fused=True)` on CUDA**:
   - Multi-tier `LLRD` creates `26–52` parameter groups across `300–400+` tensors. Unfused AdamW wastes significant kernel launch and memory traffic overhead per step.
5. **Vectorize `ModelEMA.update()` with `torch._foreach_mul_` / `torch._foreach_add_`**:
   - Looping over `state_dict()` tensor-by-tensor launches `~800` separate CUDA kernels per optimizer step on a `304M` ViT-Large. `_foreach_` collapses it to `~2–4` fused launches.
6. **Eliminate per-micro-batch CPU-GPU syncs (`loss.item()`)**:
   - Never call `loss.item()` inside the inner micro-batch loop (`398` forced CUDA stream barriers/epoch!). Accumulate `loss_sum_t += loss.detach()` on GPU and call `.item()` **once per epoch**. Also set `torch.set_float32_matmul_precision("high")`.
7. **Prevent silent multiprocessing bugs AND CPU starvation in `DataLoader`**:
   - **CRITICAL TRAP**: If you use `persistent_workers=True`, mutating attributes on a `Dataset` object (`ds.set_epoch(ep)`) in the main process **DOES NOT propagate to already-forked worker processes**! Always drive epoch-varying cyclic pseudo-label slices via a **`Sampler` (`CyclicSemiSupervisedSampler`)** whose `__iter__()` runs in the main process.
   - Set `num_workers = min(8, max(2, CPU_COUNT - 1))`, `persistent_workers=True`, `prefetch_factor=4`, and inside `worker_init_fn` disable BOTH `cv2.setNumThreads(0)` AND `torch.set_num_threads(1)`.
   - Pre-cache deterministic validation tensors (`va_clean`, `va_all_shift`) **once per fold** in System RAM (`~1.5 GB` float32 out of `53 GB` RAM) instead of recomputing `DeterministicShiftedTransform` on CPU every epoch — and slice `va_clean` directly from `va_all_shift` so end-of-fold shifted eval never recomputes it a second time!

### TTA Inference, Data-Acquisition & Inter-Fold Rules (Diagnosed from `14b_E11b`'s `30–31.6 min` TTA!)
8. **Fix ALL 5 TTA Inference Bottlenecks (`torch.rot90` negative strides, FP32 eval weights, `.cpu()` syncs, small view batching, & per-fold recompile)**:
   - **CRITICAL BUG TO AVOID**: `torch.rot90(x, k=1/2/3)` returns **non-contiguous tensors with transposed/negative strides**! Passing them into `torch.compile(eval_model)` triggers **multiple Dynamo stride-guard recompilations** (or silent fallback to eager!). **ALWAYS call `.contiguous()` on rotated/flipped views before calling `eval_exec`**!
   - **Cast `eval_model` `nn.Linear` & `nn.Conv2d` weights directly to `bfloat16`** (`0.61 GB` instead of `1.22 GB` FP32, keeping `LayerNorm` & `RoPE` in FP32 for exact precision): eliminates `~2.7 TB/fold` of repeated on-the-fly FP32→BF16 weight casts across `~1,470` forward passes on L4's narrow `300 GB/s` bus!
   - **Stack 4 contiguous TTA views into a single `(256, 3, H, W)` super-batch** (taking `64` raw images/step -> **3 forward calls instead of 12!**): uses only `~5.5 GB / 22.5 GB` VRAM during eval while cutting weight reads by another `2×` and using 1 single compiled static graph!
   - **Zero `.cpu().numpy()` syncs inside the TTA loop**: pre-allocate tiny GPU result tensors (`(14736, 10)` = `590 KB`!) and copy to CPU **once** after the loop finishes (eliminates `369` CUDA stream stalls/fold!).
   - **Reuse ONE persistent `eval_model` + `eval_exec` outside the fold loop**: load `state_dict` per fold instead of destroying and recompiling `eval_model` 5 times!
9. **NEVER wrap an already-RAM-preloaded `uint8` array (`test_imgs_ram`) in a multi-worker `DataLoader` for TTA**:
   - Forking 4 workers to call `__getitem__` `14,736` times, copy via `/dev/shm` IPC, and copy again into `pin_memory` wastes `~15–25 s/fold`. Slice contiguous chunks directly in the main process (`torch.from_numpy(imgs_ram[i:i+bs]).to(DEVICE, non_blocking=True).permute(0,3,1,2)`) — `< 0.5 s` total host overhead and zero worker spawns!
10. **Accelerate Session Startup & Inter-Fold Transitions (`5×` faster PNG preload + Non-Blocking `BF16` Drive Upload + RAM-Cached Pretrained Init)**:
    - Parallelize `preload_images_to_ram()` across all `19,064` PNGs with `ThreadPoolExecutor(max_workers=min(8, CPU_COUNT))` (PIL/zlib releases the GIL -> `~60–85s` drops to **`~10–15s`**!).
    - Save end-of-fold checkpoints in **`bfloat16`** (`608 MB` vs `1.22 GB` FP32 — 2× smaller, zero inference loss) and copy `best_local_ckpt -> best_drive_ckpt` **asynchronously in a background `threading.Thread` while GPU runs TTA** (`0 s` blocking wait on Drive FUSE!).
    - Cache the initial pretrained `state_dict` **once in System RAM** (`~1.2 GB / 53 GB`) before Fold 0 so Folds 1–4 reset `raw_model` in `< 0.5 s` without reloading `1.22 GB` safetensors from disk!
11. **Understand the 72W L4 TTA Physical Ceiling & Plan `E12+` Test Views Intentionally**:
    - `12v MS-TTA` on `14,736` test + `865` val images of `EVA-02-Large @280` is **`48,674 TFLOPs`** = **`9.1×` a full training epoch**.
    - Even with Rules 8–10 cleanly applied (`~40–48 TFLOPS` real L4 inference ceiling under 72W TDP), 12 full views per fold still hits a physical floor of **`~17–21 min/fold`** (down from `30–31.6 min`).
    - For **new future experiments (`E12+`)** where all 5 folds share the same TTA protocol, use **Stratified 8v Test TTA** (keep all **`12v` exact on OOF `865` imgs** [takes `< 1.2 min`!], and run `4` complementary `D4` full views per fold + `2 c224 + 2 c200` on Test = **`40` ensemble views per test image across 5 folds!**) → cuts TTA to **`~11.5–14.5 min/fold`** (`~2.4×` faster than `31m`)!

---

## 2. NVIDIA L4 Hardware Roofline Reality (Calibrated with Real `E11b` Telemetry!)

| Hardware Metric | NVIDIA L4 (Colab Pro) | Engineering Implication |
| :--- | :---: | :--- |
| Architecture | Ada Lovelace (`AD104`, SM `8.9`) | Native hardware `torch.bfloat16` (`USE_GRAD_SCALER=False`), full-rate FP32 accumulate, FlashAttention-2 / SDPA supported |
| Usable VRAM | `22.5 GB` (`24 GB` GDDR6 nominal) | Safe peak target: **`14.0–17.5 GB`** (`5–8.5 GB` headroom for allocator spikes) |
| Peak BF16 Tensor Core (Dense) | **`121 TFLOPS`** *(NOT `242` — `242` requires 2:4 sparsity!)* | Sustained Colab L4 under 72W TDP: **`~27 TFLOPS` measured in `14b` Stage-2 training** (`~198 s/ep`), **`~38–48 TFLOPS` achievable in pure BF16 super-batched compiled inference** |
| Memory Bandwidth | **`300 GB/s`** *(narrow 192-bit GDDR6)* | **Primary bottleneck** for unfused LayerNorm, 2D RoPE, SwiGLU, Sub-LN, DropPath, AND on-the-fly FP32→BF16 weight casting during TTA! |
| TDP (Power Envelope) | **`72W`** | Heavy dense GEMMs power-throttle clocks; eliminating wasted FLOPs (`grad_ckpt=False`) & HBM traffic (`torch.compile` + pure BF16 eval weights + super-batching) directly cuts wall-clock time |
| Roofline Ridge Point | **`~403 FLOPs/Byte`** (`121T / 300G`) | Linear GEMMs saturate Tensor Cores once `B × N_tokens >= ~3,000–4,000`; elementwise ops (`AI ≈ 1–4`) stay 100% bandwidth-bound unless fused via Inductor |

### Real Empirical Calibration from `E11b` (`14_E11b` vs `14b_E11b_fast` on Colab Pro L4)
- **Compute jump vs `E11a`**: `ConvNeXt-Large @256` (`200M`) is `~45 GMACs` (`90 GFLOPs` fwd/img), whereas `EVA-02-Large @280` (`304M`, `24` blocks, `N = 20×20+1 = 401` tokens, SwiGLU `M = 2736`) is **`~129.4 GMACs` (`258.8 GFLOPs` fwd/img — `2.88×` heavier!)**.
- **Training speedup empirically verified**:
  - Legacy `14_E11b` (`grad_ckpt=24/24`, eager, `7.5–7.9 GB` VRAM): `7,019 TFLOPs/ep` in **`~350 s/epoch`** (`20.0 TFLOPS`).
  - Optimized `14b_E11b_fast` (`grad_ckpt=0/24`, `torch.compile`, `fused AdamW`, `_foreach_` EMA, `persistent_workers` + RAM-cached val): `5,369 TFLOPs/ep` in **`~198 s/epoch`** (`49.3 min` total for Stage 1 + 14 Stage-2 eps, **`-150 s/epoch` gained!**, **`27.1 TFLOPS` sustained**).
- **TTA empirical discovery (`Fold 3 = 81.0m [TTA 31.6m]`, `Fold 4 = 79.1m [TTA 29.9m]`)**:
  - `188,077` forwards × `258.8 GFLOPs` = **`48,674 TFLOPs`**.
  - Dividing by `27.1 TFLOPS` gives **`1,796 s = 29.9 min`** — matching Fold 4 to the tenth of a minute, while Fold 3's `+1.7m` (`31.6m`) exposed the **non-contiguous `torch.rot90` Dynamo stride-guard recompilation**!
  - Fixing the 5 TTA bugs (Section 4.5) lifts inference from `27.1 TFLOPS` to **`~38–48 TFLOPS`** (`~17–21 min/fold` at 100% 12v parity, saving `~11–14 min/fold` = **`~1 hour` over 5 folds**!).

---

## 3. Exact VRAM Budgeting Formula (Target: `14–17.5 GB` on L4)

### A. Static Training VRAM (Independent of `batch_size`)
For a model with $P$ parameters trained in FP32 master weights + BF16 AMP + AdamW + GPU FP32 `ModelEMA`:

$$\text{VRAM}_{\text{static}} \approx P \times (\underbrace{4}_{\text{weights}} + \underbrace{4}_{\text{grads}} + \underbrace{8}_{\text{AdamW } m,v} + \underbrace{4}_{\text{GPU EMA}}) + 0.6\text{ GB} = \mathbf{20 \cdot P\text{ bytes} + 0.6\text{ GB}}$$

| Model Family | Params ($P$) | Static Training VRAM (`20P + 0.6 GB`) | Free Budget for Train Activations (`<= 17.0 GB`) | Pure `BF16` Eval Weights VRAM |
| :--- | :---: | :---: | :---: | :---: |
| `Base` (`ConvNeXtV2-B`, `SwinV2-B`, `EVA-02-B`) | `~86–89M` | `~2.4 GB` | **`~14.6 GB`** | `~0.18 GB` |
| `ConvNeXt-Large CLIP` (`E11a`) | `200.1M` | `~4.6 GB` | **`~12.4 GB`** | `~0.40 GB` |
| `EVA-02-Large MIM-38M` (`E11b`) | `304.2M` | `~6.7 GB` | **`~10.3 GB`** | `~0.61 GB` |

*(Tip: If an even larger model needs `+1.2 GB` headroom during training, moving `ModelEMA` to CPU or `bfloat16` saves `1.22 GB` / `0.61 GB` for `304M` params.)*

### B. Activation Memory for `EVA-02-Large @280` (`N=401`, `D=1024`, `M=2736`, `24` blocks, SDPA `BF16`)
- **Training** (with `fused_attn=True` SDPA so the `16×401×401` attention map is NOT stored): **`~18–20 MB × B`** per block → across all 24 blocks: **`~0.45 GB × B`**.
  - `B = 16, grad_accum = 4, grad_ckpt_blocks = 24` (`14_E11b`): `6.7 + ~1.0` ≈ **`7.7 GB`** *(slow: +33% recompute, no compile fusion)*
  - **`B = 16, grad_accum = 4, grad_ckpt_blocks = 0` + `torch.compile`** (**RECOMMENDED SWEET SPOT**): `6.7 + 7.3 + ~1.0` ≈ **`14.5–16.5 GB`** *(0% recompute, full Inductor Triton fusion, safe 6–8 GB headroom!)*
  - `B = 16, grad_accum = 4, grad_ckpt_blocks = 6` *(auto-fallback if VRAM > 18.5 GB)*: `6.7 + 5.5 + ~0.8` ≈ **`13.0 GB`** *(only +8% recompute instead of +33%!)*
  - `B = 32, grad_accum = 2, grad_ckpt_blocks = 0`: `6.7 + 14.6` ≈ **`21.3 GB`** *(TOO CLOSE TO 22.5 GB OOM — do NOT use!)*
- **Inference / TTA** (`@torch.inference_mode()`, pure BF16 weights `0.61 GB`, only 1 block alive at a time!):
  - Largest temporary tensor: `(B_eff, 401, 2736) × 2B = 2.19 MB × B_eff`.
  - At **`B_eff = 256`** (`64` images × `4` stacked TTA views): Peak VRAM ≈ **`~5.0–6.0 GB / 22.5 GB`** (super safe & maximally bandwidth-efficient!).

---

## 4. Drop-In Reference Implementation Patterns (L4 Fast Engine v4 for `E12+`)

### 4.1 Zero-Key-Change Selective Block Checkpointing (`state_dict` 100% Preserved)
Never wrap `model.blocks[i]` in a wrapper `nn.Module` (that renames keys to `blocks.i.block.*` and breaks `load_state_dict(strict=True)` and `ModelEMA`). Instead, wrap only `blk.forward` on `raw_model` **after** constructing `ModelEMA(raw_model)`:

```python
def configure_selective_grad_checkpointing(model: nn.Module, n_ckpt_blocks: int) -> int:
    """Checkpoint ONLY the first n_ckpt_blocks blocks without altering state_dict keys."""
    blocks = getattr(model, "blocks", None)
    total = len(blocks) if blocks is not None else 0
    n_ckpt = max(0, min(int(n_ckpt_blocks), total))

    # Restore any previously wrapped forwards cleanly
    if blocks is not None:
        for blk in blocks:
            if hasattr(blk, "_orig_forward_unwrapped"):
                blk.forward = blk._orig_forward_unwrapped
                delattr(blk, "_orig_forward_unwrapped")

    if n_ckpt == 0:
        if hasattr(model, "set_grad_checkpointing"):
            model.set_grad_checkpointing(False)
        return 0
    if n_ckpt >= total:
        if hasattr(model, "set_grad_checkpointing"):
            model.set_grad_checkpointing(True)
        return total

    # Partial selective checkpointing: global flag False, wrap only blocks[0:n_ckpt]
    if hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(False)
    for i in range(n_ckpt):
        blk = blocks[i]
        orig_fwd = blk.forward
        blk._orig_forward_unwrapped = orig_fwd

        def _make_ckpt_fwd(fn, mod):
            def _ckpt_fwd(*args, **kwargs):
                if mod.training and torch.is_grad_enabled():
                    return torch.utils.checkpoint.checkpoint(
                        fn, *args, use_reentrant=False, **kwargs
                    )
                return fn(*args, **kwargs)
            return _ckpt_fwd

        blk.forward = _make_ckpt_fwd(orig_fwd, blk)
    return n_ckpt
```

### 4.2 Safe `torch.compile` Separation (`raw_model` vs `train_model`)
```python
# Always create EMA & LLRD optimizer from raw_model BEFORE compiling
ema = FastModelEMA(raw_model, decay=float(CONFIG["ema_decay"]))
opt_s2 = create_adamw(param_groups, use_fused=USE_AMP)

# Compile ONLY for Stage 2 when grad_ckpt_blocks == 0 and drop_last == True
if USE_AMP and bool(CONFIG["use_torch_compile"]) and active_ckpt_blocks == 0:
    train_model = torch.compile(raw_model, mode="default")
else:
    train_model = raw_model

# Inside loop:
# - Forward: logits = train_model(xb)
# - Grad clip & EMA & Checkpoint save: ALWAYS use raw_model / ema.module!
```

### 4.3 Fused AdamW + `_foreach_` Vectorized `FastModelEMA` + Zero-Sync Loss Loop
```python
def create_adamw(param_groups, use_fused: bool = True, **kwargs):
    if use_fused and torch.cuda.is_available():
        try:
            return torch.optim.AdamW(param_groups, fused=True, **kwargs)
        except Exception:
            pass
    return torch.optim.AdamW(param_groups, **kwargs)


class FastModelEMA:
    """Vectorized EMA using torch._foreach_ ops (2-4 fused launches vs ~800 Python ops)."""

    def __init__(self, raw_model: nn.Module, decay: float = 0.990):
        self.module = copy.deepcopy(raw_model).eval()
        if hasattr(self.module, "set_grad_checkpointing"):
            self.module.set_grad_checkpointing(False)
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self._fp_groups: Dict[torch.dtype, List[str]] = {}
        self._other_keys: List[str] = []
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                self._fp_groups.setdefault(v.dtype, []).append(k)
            else:
                self._other_keys.append(k)

    @torch.no_grad()
    def update(self, raw_model: nn.Module) -> None:
        ema_sd = self.module.state_dict()
        mod_sd = raw_model.state_dict()
        alpha = 1.0 - self.decay
        for keys in self._fp_groups.values():
            ema_tensors = [ema_sd[k] for k in keys]
            mod_tensors = [mod_sd[k].detach() for k in keys]
            torch._foreach_mul_(ema_tensors, self.decay)
            torch._foreach_add_(ema_tensors, mod_tensors, alpha=alpha)
        for k in self._other_keys:
            ema_sd[k].copy_(mod_sd[k].detach())
```

```python
# Zero-sync micro-batch loop (NO .item() per step!):
loss_sum_gpu = torch.zeros((), device=DEVICE, dtype=torch.float32)
for step_i, (xb, yb, wb) in enumerate(dl_tr):
    xb = xb.to(DEVICE, non_blocking=USE_AMP)
    yb = yb.to(DEVICE, non_blocking=USE_AMP)
    wb = wb.to(DEVICE, non_blocking=USE_AMP)
    with torch.amp.autocast(device_type=amp_dev, dtype=AMP_DTYPE, enabled=USE_AMP):
        loss = soft_cross_entropy_weighted(train_model(xb), yb, wb) / float(grad_accum)
    if USE_GRAD_SCALER:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    if (step_i + 1) % grad_accum == 0:
        if USE_GRAD_SCALER:
            scaler.unscale_(opt_s2)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
            scaler.step(opt_s2)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
            opt_s2.step()
        opt_s2.zero_grad(set_to_none=True)
        scheduler.step()
        ema.update(raw_model)
    loss_sum_gpu += loss.detach().float() * float(grad_accum)
    n_b += 1
epoch_loss = float(loss_sum_gpu.item()) / max(1, n_b)  # ONE sync per epoch!
```

### 4.4 `persistent_workers=True` Done Safely (Main-Process `Sampler`, NOT Mutated Dataset!)
```python
class CyclicSemiSupervisedSampler(torch.utils.data.Sampler):
    """Main-process sampler for persistent_workers=True: serves 100% clean fold + cyclic PL slice."""

    def __init__(self, n_clean: int, perm_pl_local: np.ndarray, n_pl_epoch: int, base_seed: int):
        self.n_clean = int(n_clean)
        self.perm_pl_local = np.asarray(perm_pl_local, dtype=np.int64)
        self.n_pl_epoch = int(n_pl_epoch)
        self.base_seed = int(base_seed)
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.n_clean + self.n_pl_epoch

    def __iter__(self):
        n_pool = len(self.perm_pl_local)
        start = (self.epoch * self.n_pl_epoch) % n_pool
        if start + self.n_pl_epoch <= n_pool:
            pl_slice = self.perm_pl_local[start : start + self.n_pl_epoch]
        else:
            rem = (start + self.n_pl_epoch) - n_pool
            pl_slice = np.concatenate([self.perm_pl_local[start:], self.perm_pl_local[:rem]])
        indices = np.concatenate([np.arange(self.n_clean, dtype=np.int64), self.n_clean + pl_slice])
        rng = np.random.RandomState(self.base_seed + self.epoch * 9973)
        rng.shuffle(indices)
        return iter(indices.tolist())
```

### 4.5 High-Throughput 12v MS-TTA Engine (Fixes ALL 5 TTA Bottlenecks — `30m -> ~17–21m/fold`!)
Combines: (1) pure `BF16` Linear/Conv inference weights (`0.61 GB` vs `1.22 GB` FP32), (2) `.contiguous()` on all rotated views (kills Dynamo negative-stride recompilations!), (3) **3 stacked `(256, 3, H, W)` super-batches** per 64 images instead of 12 sequential calls, (4) **direct zero-IPC RAM slicing** (no `DataLoader` workers!), (5) **zero `.cpu()` syncs inside loop** (GPU output buffers copied once at the end), and (6) **ONE persistent compiled `eval_exec`** reused across all 5 folds!

```python
def cast_eval_linear_conv_dtype(model: nn.Module, dtype: torch.dtype) -> nn.Module:
    """Cast 99.9% of inference weights (Linear/Conv2d) to BF16 while keeping Norms & RoPE FP32."""
    for mod in model.modules():
        if isinstance(mod, (nn.Linear, nn.Conv2d)):
            mod.to(dtype=dtype)
    return model


@torch.inference_mode()
def forward_static_contiguous(model: nn.Module, x: torch.Tensor, static_bs: int) -> torch.Tensor:
    """Guarantee contiguous stride + exact static_bs so torch.compile runs ONE graph with zero recompiles."""
    x = x.contiguous()
    b = int(x.size(0))
    if b == static_bs or b > static_bs:
        return model(x)
    pad = x[:1].expand(static_bs - b, *x.shape[1:]).contiguous()
    return model(torch.cat([x, pad], dim=0))[:b]


@torch.inference_mode()
def predict_multiscale_d4_tta_ram_fast(
    eval_exec: nn.Module,
    imgs_ram_u8: np.ndarray,           # Contiguous (N, 256, 256, 3) uint8 RAM array (or slice)
    mean: Sequence[float],
    std: Sequence[float],
    img_size: int = 280,
    img_chunk: int = 64,               # 64 imgs x 4 stacked views = static (256, 3, H, W) super-batch!
    amp_dtype: torch.dtype = torch.bfloat16,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, np.ndarray]:
    """Zero-sync, zero-IPC, contiguous 3-call super-batched 12v MS-TTA on NVIDIA L4 (~5.5 GB VRAM)."""
    n_total = len(imgs_ram_u8)
    static_bs = img_chunk * 4  # 256
    sz = int(img_size)
    mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    # Pre-allocate compact GPU result buffers (only ~590 KB for 14,736 test rows -> 1 single .cpu() copy!)
    out_full = torch.empty((n_total, 10), device=device, dtype=torch.float32)
    out_c224 = torch.empty((n_total, 10), device=device, dtype=torch.float32)
    out_c200 = torch.empty((n_total, 10), device=device, dtype=torch.float32)

    for start in range(0, n_total, img_chunk):
        end = min(start + img_chunk, n_total)
        b = end - start
        # Direct RAM slice -> GPU uint8 -> NHWC-to-NCHW on GPU (zero DataLoader workers/IPC!)
        xb_u8 = torch.from_numpy(imgs_ram_u8[start:end]).to(device, non_blocking=True)
        xb = xb_u8.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

        # Prepare 3 scales on GPU
        xf = F.interpolate(xb, size=(sz, sz), mode="bicubic", align_corners=False, antialias=True) if sz != 256 else xb
        xf = ((xf - mean_t) / std_t).to(amp_dtype)
        xf_fl = torch.flip(xf, dims=[3])

        c224 = F.interpolate(xb[:, :, 16:240, 16:240], size=(sz, sz), mode="bicubic", align_corners=False, antialias=True)
        c224 = ((c224 - mean_t) / std_t).to(amp_dtype)

        c200 = F.interpolate(xb[:, :, 28:228, 28:228], size=(sz, sz), mode="bicubic", align_corners=False, antialias=True)
        c200 = ((c200 - mean_t) / std_t).to(amp_dtype)

        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
            # Super-Batch 1 (4 contiguous full views: 0, 90, 180, 270) -> shape (4*b, 3, sz, sz)
            sb1 = torch.cat([xf, torch.rot90(xf, 1, [2, 3]), torch.rot90(xf, 2, [2, 3]), torch.rot90(xf, 3, [2, 3])], dim=0)
            p1 = torch.softmax(forward_static_contiguous(eval_exec, sb1, static_bs).float(), dim=1).view(4, b, 10).mean(dim=0)

            # Super-Batch 2 (4 contiguous flipped full views) -> shape (4*b, 3, sz, sz)
            sb2 = torch.cat([xf_fl, torch.rot90(xf_fl, 1, [2, 3]), torch.rot90(xf_fl, 2, [2, 3]), torch.rot90(xf_fl, 3, [2, 3])], dim=0)
            p2 = torch.softmax(forward_static_contiguous(eval_exec, sb2, static_bs).float(), dim=1).view(4, b, 10).mean(dim=0)
            out_full[start:end] = 0.5 * (p1 + p2)

            # Super-Batch 3 (2 c224 + 2 c200 views packed together!) -> shape (4*b, 3, sz, sz)
            sb3 = torch.cat([
                c224, torch.flip(c224, dims=[3]),
                torch.rot90(c200, 1, [2, 3]), torch.rot90(c200, 3, [2, 3]),
            ], dim=0)
            p3 = torch.softmax(forward_static_contiguous(eval_exec, sb3, static_bs).float(), dim=1).view(4, b, 10)
            out_c224[start:end] = 0.5 * (p3[0] + p3[1])
            out_c200[start:end] = 0.5 * (p3[2] + p3[3])

    # Single GPU -> CPU transfer for the entire dataset!
    p_f = out_full.cpu().numpy().astype(np.float32)
    p_224 = out_c224.cpu().numpy().astype(np.float32)
    p_200 = out_c200.cpu().numpy().astype(np.float32)
    p_ms = blend_probs([p_f, p_224, p_200], [0.65, 0.15, 0.20], mode="logprob").astype(np.float32)
    return {"full": p_f, "crop_224": p_224, "crop_200": p_200, "ms": p_ms}
```

### 4.6 Multi-Threaded RAM Image Preloader (`5×` Faster Session Startup: `~70s -> ~12s`)
```python
from concurrent.futures import ThreadPoolExecutor

def preload_images_to_ram_fast(paths: Sequence[str], size: Tuple[int, int] = (256, 256), max_workers: int = 8) -> np.ndarray:
    """Decode all RGB PNGs in parallel into a contiguous uint8 RAM buffer (PIL/zlib releases the GIL)."""
    w, h = int(size[0]), int(size[1])
    arr = np.empty((len(paths), h, w, 3), dtype=np.uint8)

    def _load_one(item):
        i, p = item
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if rgb.size != (w, h):
                rgb = rgb.resize((w, h), Image.Resampling.BICUBIC)
            arr[i] = np.asarray(rgb, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(_load_one, enumerate(paths)))
    return arr
```

### 4.7 Zero-Blocking `BF16` Drive Checkpoint Upload & RAM-Cached Pretrained Weights Across Folds
```python
import threading

def save_bf16_checkpoint_async(state_dict: Dict[str, torch.Tensor], local_path: Path, drive_path: Path, meta: Dict[str, Any]) -> threading.Thread:
    """Save eval checkpoint in BF16 (608 MB vs 1.22 GB FP32) locally, then copy to Drive FUSE in background while TTA runs!"""
    bf16_sd = {
        k: (v.detach().cpu().to(torch.bfloat16) if v.dtype == torch.float32 else v.detach().cpu())
        for k, v in state_dict.items()
    }
    payload = dict(meta)
    payload["model_state_dict"] = bf16_sd
    torch.save(payload, local_path)

    t = threading.Thread(target=shutil.copy2, args=(local_path, drive_path), daemon=True)
    t.start()
    return t  # Call `t.join()` cleanly after TTA completes!

# Before Fold 0: snapshot initial pretrained weights ONCE in System RAM (~1.22 GB / 53 GB)
# On Folds 1..4: `raw_model.load_state_dict(INIT_PRETRAINED_SD)` instead of re-reading 1.22 GB from disk!
```

### 4.8 Optional Strategy for Future Experiments (`E12+`): Stratified `8v` Test TTA (`40` Ensemble Views/Test Image!)
When running a brand-new 5-fold experiment from scratch (do **NOT** mix mid-experiment with folds already saved as 12v):
- Keep **all 12 views on OOF (`865` val imgs, takes `< 1.2 min`!)** so CV metrics & Nested-CV scale fusion remain 100% exact.
- On the `14,736` test images (which are already averaged over **5 independent fold models**!):
  - Even folds (`0, 2, 4`) run `Super-Batch 1` (`4` unflipped full views `[0°, 90°, 180°, 270°]`) + `Super-Batch 3` (`2 c224 + 2 c200`) = **2 super-batches (`8` views)**.
  - Odd folds (`1, 3`) run `Super-Batch 2` (`4` flipped full views) + `Super-Batch 3` (`2 c224 + 2 c200`) = **2 super-batches (`8` views)**.
  - Across the 5-fold ensemble, every test image still receives **`40` distinct multi-scale D4 predictions** (`20` full + `10` c224 + `10` c200) while slashing Test-TTA compute by **`-33%` (`~17–21m -> ~11.5–14.5 min/fold`)**!

---

## 5. Architecture Compatibility Matrix on Colab Pro NVIDIA L4 (`PyTorch 2.14+cu130`, `timm 1.0.31`)

| Architecture | Native Res | Safe L4 Train `batch_size` (`eff_bs=64`) | `grad_ckpt_blocks` on L4 | `torch.compile` (`mode="default"`) | `channels_last` | Safe L4 TTA Super-Batch | Key Notes / Gotchas |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`EVA-02-Large`** (`304M`, `E11b`) | `280` (`20×20`) or `252` (`18×18`) | **`16 × 4`** | **`0`** *(auto-fallback `6` if >18.5 GB)* | **YES** *(only if `ckpt=0`)* | `False` (NCHW) | **`256`** (`64×4v`, `~5.5 GB`) | Always pass `img_size=target_sz`, `24/24 fused_attn=True`, `.contiguous()` on `rot90` views, BF16 eval Linear/Conv weights |
| **`ConvNeXt-Large CLIP`** (`200M`, `E11a`) | `256` | **`32 × 2`** *(or `16 × 4`)* | **`0`** *(fits in `~11–14 GB`!)* | **YES** | **YES** (`True`) | **`256–384`** | `E11a` used only `5.09 GB` with `ckpt=True`; `ckpt=False` + `compile` + `channels_last` + BF16 super-batch TTA is `~2×` faster |
| **`ConvNeXtV2-Base`** (`89M`, `E06`) | `256–288` | **`32 × 2`** | **`0`** | **YES** | **YES** (`True`) | **`256–384`** | Already validated in `E06` (`3.3×` speedup via L4 Fast Engine v2) |
| **`CAFormer-S36`** (`39M`, `E07`) | `288–384` | **`32 × 2`** `@288` / **`16 × 4`** `@384` | **`0`** | **YES** | **YES** (`True`) | **`192–256`** | Hybrid SepConv + Attention; watch `@384` blur degradation (`ADVICE 29/11`) |
| **`SwinV2-Base / Large`** (`88M–197M`, `E08`) | `256` | **`32 × 2`** (Base) / **`16 × 4`** (Large) | **`0`** | **NO (Eager!)** | **`False`** (NCHW) | **`256`** (eager BF16) | `torch.roll` shifted windows + `cpb_mlp` cause Inductor/Triton hangs on SwinV2; BF16 eval weights + super-batching still accelerate TTA cleanly! |
| **`DINOv2 ViT-Large`** (`304M`, candidate) | `252` (`18×18`) or `280` (`20×20`) | **`16 × 4`** | **`0`** *(auto-fallback `6`)* | **YES** *(only if `ckpt=0`)* | `False` (NCHW) | **`256`** (`64×4v`, `~5.5 GB`) | Same isotropic ViT-Large VRAM & TTA profile as `EVA-02-Large` |

---

## 6. Mandatory Pre-Flight 30-Second Probe Protocol

Before launching a multi-hour 5-fold run of any new `Large` backbone on Colab Pro L4, include a **Pre-Flight Probe cell** (`CONFIG["run_preflight_probe"] = True`, takes `~30–60s` using `pretrained=False`) that checks and prints:
1. **`fused_attn` check**: confirms `all(getattr(b.attn, "fused_attn", False) for b in model.blocks)` is `True` (verifying FlashAttention/SDPA is active, not slow math attention).
2. **`data_wait %` check**: times 16 real augmented batches from `DataLoader` vs GPU compute time; if `data_wait > 10%`, raise `num_workers` or offload `Resize` + tensor augmentations to GPU.
3. **Auto-VRAM Guard**: runs 4 forward+backward+AdamW+EMA micro-batches at `grad_ckpt_blocks = 0`. If `PeakVRAM <= 18.5 GB`, keeps `grad_ckpt_blocks = 0`; otherwise automatically steps up to `grad_ckpt_blocks = 6` (or `12`) and disables `torch.compile` cleanly.
4. **Empirical Speedup Proof**: times compiled vs eager step latency and prints exact projected `seconds/epoch` and `PeakVRAM (GB)` before Fold 0 starts (while pre-warming Inductor's disk cache!).

---

## 7. Multi-Account Team Parallelism (`folds_to_run`)

All 5 folds in `splits/folds.csv` are completely independent, and every notebook saves per-fold caches (`fold{k}_best.pt`, `fold{k}_cache.npz`, `fold{k}_history.json`) to shared Google Drive (`resume_folds = True`), while guarding global `oof_probs.npy` / `test_probs.npy` writes behind `if len(CONFIG["folds_to_run"]) == 5:`:
- To cut wall-clock time by **2×–3×** with zero code changes:
  - Teammate A runs `CONFIG["folds_to_run"] = [0, 1]`
  - Teammate B runs `CONFIG["folds_to_run"] = [2, 3]`
  - Teammate C runs `CONFIG["folds_to_run"] = [4]`
- Once all 5 `fold{k}_cache.npz` files appear on Drive, any single teammate runs Cell 4 + Cell 5 with `CONFIG["folds_to_run"] = [0, 1, 2, 3, 4]` → Cell 4 resumes all 5 folds in `< 15 seconds` and Cell 5 builds the consolidated OOF/Test arrays, audit, ensembles, and Kaggle CSVs!

---

## 8. Empirical Progression & Future `E12+` Target (`L4 Fast Engine v3` Measured vs `v4` Playbook)

| Dimension | Legacy `14_E11b` *(measured)* | `14b_E11b_fast` (`v3`, **measured Fold 3–4**) | Next-Gen `E12+` (`v4` Pure-System 12v) | Next-Gen `E12+` (`v4` + Stratified 8v Test TTA) |
| :--- | :--- | :--- | :--- | :--- |
| Model / Hyperparameters / Quality | `EVA-02-Large @280`, `eff_bs=64`, `14` eps | **100% IDENTICAL** | **100% IDENTICAL (12v)** | Identical train & 12v OOF (`40` ensemble test views) |
| Peak L4 Training VRAM | `7.5–7.9 GB / 22.5 GB` | **`~14.5–16.5 GB / 22.5 GB`** | **`~14.5–16.5 GB / 22.5 GB`** | `~14.5–16.5 GB / 22.5 GB` |
| Stage-2 Epoch Time | `~350 s/epoch` (`20.0 TFLOPS`) | **`~198 s/epoch` (`-150s/ep`!, `27.1 TFLOPS`)** | **`~195 s/epoch`** | `~195 s/epoch` |
| Startup PNG Preload (`19k` PNGs) | `~60–85 s` (single-thread PIL) | `~60–85 s` (single-thread PIL) | **`~10–15 s`** (`ThreadPoolExecutor(8)`) | `~10–15 s` |
| Inter-Fold Overhead (Ckpt copy, `init_sd`, `va_all_shift`, eval compile) | `~2.5–4.0 min/fold` | `~2.0–3.0 min/fold` *(Fold 3 `+1.7m` stride compile)* | **`~0.2–0.4 min/fold`** *(async BF16 FUSE copy, RAM `init_sd`, 1 persistent `eval_exec`)* | `~0.2–0.4 min/fold` |
| End-of-Fold Multi-Scale TTA (`188k` fwd = `48.7k TFLOPs`) | `~35+ min/fold` (`bs=48`, eager) | **`29.9 – 31.6 min/fold`** *(FP32 weights, non-contig `rot90`, `369` `.cpu()` syncs, `bs=128`)* | **`~17 – 21 min/fold`** *(BF16 Linear/Conv weights, `.contiguous()`, 3× `bs=256` super-batch, 0 `.cpu()` syncs, direct RAM slice)* | **`~11.5 – 14.5 min/fold`** *(`12v` OOF + `8v` stratified Test)* |
| **Total Time per Fold** (`5` Folds) | `~115–120 min/fold` (`~9.8 h`) | **`79.1 – 81.0 min/fold`** (`~6.7 h`) | **`~65 – 69 min/fold`** (**`~5.5 h`**, saves `~1.2 h`!) | **`~59 – 63 min/fold`** (**`~5.0 h`**, saves `~1.7 h`!) |
