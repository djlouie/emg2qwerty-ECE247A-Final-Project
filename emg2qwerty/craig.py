"""Warmup CRAIG (Coresets for Accelerating Incremental Gradient Descent)
for emg2qwerty CTC training.

Implements:
  - Fast per-window last-layer gradient extraction (no encoder backprop)
  - Exact Lazy-Greedy Facility Location coreset selection (Minoux 1978;
    Mirzasoleiman et al., ICML 2020)
  - Random subset selection baseline for controlled comparisons
  - PyTorch Lightning `CRAIGCallback` supporting warmup epochs, periodic
    re-selection, automatic warmup checkpointing, and logging
"""

from __future__ import annotations

import heapq
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


def compute_pairwise_distances(
    features: np.ndarray, metric: str = "euclidean"
) -> np.ndarray:
    """Compute exact (N, N) pairwise distance matrix ('euclidean' or 'cosine')."""
    x = np.asarray(features, dtype=np.float32)
    if metric == "euclidean":
        sq_norms = np.sum(x * x, axis=1, dtype=np.float32)
        dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2.0 * (x @ x.T)
        np.maximum(dist_sq, 0.0, out=dist_sq)
        dist = np.sqrt(dist_sq, dtype=np.float32)
    elif metric == "cosine":
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x_norm = x / np.maximum(norms, 1e-12)
        cos_sim = x_norm @ x_norm.T
        np.clip(cos_sim, -1.0, 1.0, out=cos_sim)
        dist = (1.0 - cos_sim).astype(np.float32)
    else:
        raise ValueError(
            f"Unsupported distance metric={metric!r}. Choose 'euclidean' or 'cosine'."
        )
    np.fill_diagonal(dist, 0.0)
    return dist


def select_craig_subset(
    gradients: np.ndarray,
    subset_size: int,
    normalize_weights: bool = True,
    weight_clip_max: float | None = 3.0,
    use_weights: bool = True,
    distance_metric: str = "euclidean",
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Select a weighted coreset via Lazy-Greedy Facility Location (CRAIG).

    Maximizes:
        F(A) = sum_{i=1}^N max_{j in A} (d_max - ||g_i - g_j||_2)
    which is equivalent to minimizing the sum of Euclidean distances from every
    training example's gradient to its closest representative in A.

    Args:
        gradients: Array of shape (N, D) containing per-example gradient vectors.
        subset_size: Number of examples k to select (1 <= k <= N).
        normalize_weights: If True, scale representative cluster weights so their
            mean equals 1.0 (preserving mini-batch loss scale vs full training).

    Returns:
        indices: Selected indices of shape (k,), dtype int64.
        weights: Representative weights of shape (k,), dtype float32.
        stats: Summary statistics dictionary for logging/analysis.
    """
    n = len(gradients)
    if n == 0:
        raise ValueError("Cannot select a CRAIG subset from an empty dataset.")
    k = max(1, min(int(subset_size), n))

    if k == n:
        indices = np.arange(n, dtype=np.int64)
        weights = np.ones(n, dtype=np.float32)
        return indices, weights, {
            "mean_dist": 0.0,
            "weight_min": 1.0,
            "weight_max": 1.0,
            "weight_std": 0.0,
        }

    dist = compute_pairwise_distances(gradients, metric=distance_metric)
    d_max = float(dist.max())
    if d_max == 0.0:
        # Degenerate case: all gradient vectors are identical
        indices = np.arange(k, dtype=np.int64)
        weights = np.ones(k, dtype=np.float32)
        return indices, weights, {
            "mean_dist": 0.0,
            "weight_min": 1.0,
            "weight_max": 1.0,
            "weight_std": 0.0,
        }

    sim = d_max - dist  # Non-negative similarity matrix, sim[i, i] == d_max

    # Exact Lazy-Greedy maximization of submodular facility location objective
    init_gains = sim.sum(axis=0, dtype=np.float64)
    heap: list[tuple[float, int, int]] = [
        (-float(init_gains[j]), j, -1) for j in range(n)
    ]
    heapq.heapify(heap)

    current_max = np.zeros(n, dtype=np.float32)
    selected: list[int] = []

    for step in range(k):
        while True:
            neg_gain, j, last_updated = heapq.heappop(heap)
            if last_updated == step:
                selected.append(j)
                np.maximum(current_max, sim[:, j], out=current_max)
                break
            # Recompute exact marginal gain for candidate j at current step
            new_gain = float(np.maximum(sim[:, j] - current_max, 0.0).sum(dtype=np.float64))
            if not heap or new_gain >= -heap[0][0]:
                selected.append(j)
                np.maximum(current_max, sim[:, j], out=current_max)
                break
            heapq.heappush(heap, (-new_gain, j, step))

    indices = np.asarray(selected, dtype=np.int64)

    # Assign every training window to its closest selected representative
    dist_to_selected = dist[:, indices]  # (N, k)
    nearest = np.argmin(dist_to_selected, axis=1)
    min_dists = dist_to_selected[np.arange(n), nearest]
    counts = np.bincount(nearest, minlength=k).astype(np.float64)

    if not use_weights:
        weights = np.ones(k, dtype=np.float32)
    elif normalize_weights:
        weights = (counts * (k / float(n))).astype(np.float32)
        if weight_clip_max is not None:
            weights = np.clip(weights, None, float(weight_clip_max))
            weights = (weights / max(float(weights.mean()), 1e-8)).astype(np.float32)
    else:
        weights = counts.astype(np.float32)
        if weight_clip_max is not None:
            weights = np.clip(weights, None, float(weight_clip_max)).astype(np.float32)

    raw_max_weight = float((counts * (k / float(n))).max())
    stats = {
        "mean_dist": float(min_dists.mean()),
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
        "weight_raw_max": raw_max_weight,
        "weight_std": float(weights.std()),
    }
    return indices, weights, stats


def select_random_subset(
    num_samples: int,
    subset_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Uniform random subset baseline (unweighted, weight = 1.0)."""
    k = max(1, min(int(subset_size), num_samples))
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(num_samples, size=k, replace=False)).astype(np.int64)
    weights = np.ones(k, dtype=np.float32)
    stats = {
        "mean_dist": 0.0,
        "weight_min": 1.0,
        "weight_max": 1.0,
        "weight_std": 0.0,
    }
    return indices, weights, stats


def _extract_last_layer_gradients(
    pl_module: Any,
    dataloader: Any,
    grad_mode: str = "last_layer_proj",
    proj_dim: int = 16,
    seed: int = 1501,
) -> np.ndarray:
    """Extract per-window last-layer CTC gradients without encoder backprop.

    For each window i:
      - Computes delta_i = d(ctc_loss_i) / d(logits_i) of shape (T_out, C)
        by differentiating only through LogSoftmax + CTCLoss.
      - In `grad_mode="bias"`, returns sum_t delta_{i,t} of shape (C,).
      - In `grad_mode="last_layer_proj"`, uses a fixed Johnson-Lindenstrauss
        projection P in R^{D x proj_dim} so the Euclidean distance between
        projected weight gradients matches the exact last-layer weight gradient
        distance in expectation, and concatenates with the bias gradient:
        shape (C * (proj_dim + 1),).
    """
    import torch
    import torch.nn.functional as F

    device = pl_module.device
    was_training = pl_module.training
    pl_module.eval()

    proj_matrix: torch.Tensor | None = None
    grad_chunks: list[np.ndarray] = []

    try:
        for batch in dataloader:
            inputs = batch["inputs"].to(device)
            targets = batch["targets"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            target_lengths = batch["target_lengths"].to(device)

            with torch.no_grad():
                features, logits = pl_module.forward_features_and_logits(inputs)

            T_diff = inputs.shape[0] - logits.shape[0]
            emission_lengths = input_lengths - T_diff

            logits_req = logits.detach().requires_grad_(True)
            log_probs = F.log_softmax(logits_req, dim=-1)

            per_sample_loss = pl_module.ctc_loss_none(
                log_probs=log_probs,
                targets=targets.transpose(0, 1),
                input_lengths=emission_lengths,
                target_lengths=target_lengths,
            )
            norm = target_lengths.to(per_sample_loss.dtype).clamp(min=1.0)
            loss_sum = (per_sample_loss / norm).sum()

            (delta,) = torch.autograd.grad(loss_sum, logits_req)
            delta = torch.nan_to_num(delta.detach(), nan=0.0, posinf=0.0, neginf=0.0)

            # Mask any padded timesteps beyond each window's emission length
            T_out = delta.shape[0]
            time_idx = torch.arange(T_out, device=device)[:, None]
            valid_mask = (time_idx < emission_lengths[None, :]).to(delta.dtype)
            delta = delta * valid_mask[:, :, None]

            # Bias gradient: (B, C)
            grad_bias = delta.sum(dim=0)

            if grad_mode == "bias":
                grad_vec = grad_bias
            elif grad_mode == "last_layer_proj":
                feat_dim = features.shape[-1]
                if proj_matrix is None:
                    gen = torch.Generator(device="cpu").manual_seed(seed)
                    proj_cpu = torch.randn(feat_dim, proj_dim, generator=gen) / np.sqrt(
                        proj_dim
                    )
                    proj_matrix = proj_cpu.to(device=device, dtype=features.dtype)
                # Project features (T_out, B, D) -> (T_out, B, K)
                h_proj = torch.matmul(features.detach(), proj_matrix)
                # Projected weight gradient: (B, C, K) -> (B, C * K)
                grad_w = torch.einsum("tbc,tbk->bck", delta, h_proj).reshape(
                    delta.shape[1], -1
                )
                grad_vec = torch.cat([grad_w, grad_bias], dim=-1)
            else:
                raise ValueError(
                    f"Unsupported grad_mode={grad_mode!r}. "
                    "Choose 'last_layer_proj' or 'bias'."
                )

            grad_vec = torch.nan_to_num(grad_vec, nan=0.0, posinf=0.0, neginf=0.0)
            grad_chunks.append(grad_vec.float().cpu().numpy())
    finally:
        if was_training:
            pl_module.train()

    return np.concatenate(grad_chunks, axis=0)


try:
    import pytorch_lightning as pl

    _CALLBACK_BASE: type = pl.Callback
except ImportError:  # Allows importing pure-NumPy CRAIG functions without PL installed
    _CALLBACK_BASE = object


class CRAIGCallback(_CALLBACK_BASE):
    """PyTorch Lightning callback for Warmup CRAIG (and Warmup Random baseline).

    Timeline for `warmup_epochs=15`, `select_every_n_epochs=5`, `max_epochs=40`:
      - Epochs 0..14 (first 15 epochs): train on full dataset.
      - End of epoch 14 (15 epochs completed): optionally save warmup checkpoint,
        run CRAIG selection, and install the weighted subset for epochs 15..19.
      - End of epochs 19, 24, 29, 34: re-select subset every 5 epochs.
      - If resuming from a warmup checkpoint at epoch 15, selection triggers
        immediately in `on_train_start`.
    """

    def __init__(
        self,
        method: str = "craig",
        subset_fraction: float = 0.25,
        warmup_epochs: int = 15,
        select_every_n_epochs: int = 5,
        grad_mode: str = "last_layer_proj",
        proj_dim: int = 16,
        distance_metric: str = "cosine",
        normalize_weights: bool = True,
        weight_clip_max: float | None = 3.0,
        use_weights: bool = True,
        warmup_cer_threshold: float | None = None,
        save_warmup_checkpoint: bool = True,
        eval_batch_size: int | None = None,
        seed: int = 1501,
    ) -> None:
        super().__init__()
        if method not in {"craig", "random"}:
            raise ValueError(f"method must be 'craig' or 'random', got {method!r}")
        if not (0.0 < subset_fraction <= 1.0):
            raise ValueError(
                f"subset_fraction must be in (0, 1], got {subset_fraction}"
            )
        if select_every_n_epochs < 1:
            raise ValueError(
                f"select_every_n_epochs must be >= 1, got {select_every_n_epochs}"
            )

        self.method = method
        self.subset_fraction = float(subset_fraction)
        self.warmup_epochs = int(warmup_epochs)
        self.select_every_n_epochs = int(select_every_n_epochs)
        self.grad_mode = grad_mode
        self.proj_dim = int(proj_dim)
        self.distance_metric = distance_metric
        self.normalize_weights = bool(normalize_weights)
        self.weight_clip_max = (
            float(weight_clip_max) if weight_clip_max is not None else None
        )
        self.use_weights = bool(use_weights)
        self.warmup_cer_threshold = (
            float(warmup_cer_threshold) if warmup_cer_threshold is not None else None
        )
        self.save_warmup_checkpoint = bool(save_warmup_checkpoint)
        self.eval_batch_size = eval_batch_size
        self.seed = int(seed)

        self._active_start_epoch: int | None = None
        self._last_selected_epoch: int | None = None
        self._history: list[dict[str, Any]] = []

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        # Handles warmup_epochs == 0 or resuming directly from a warmup checkpoint
        if (
            self.warmup_cer_threshold is None
            and trainer.current_epoch >= self.warmup_epochs
        ):
            self._active_start_epoch = trainer.current_epoch
            self._select_and_apply(trainer, pl_module, target_epoch=trainer.current_epoch)
            # In PL 1.8, FitLoop.on_run_start() calls setup_data() BEFORE on_train_start(),
            # and skips reload_dataloaders_every_n_epochs on the very first epoch of fit().
            # Reset immediately so the first resumed epoch uses the subset (not 100% data).
            if getattr(trainer, "train_dataloader", None) is not None:
                trainer.reset_train_dataloader(pl_module)
                fit_loop = getattr(trainer, "fit_loop", None)
                if fit_loop is not None and hasattr(fit_loop, "setup_data"):
                    fit_loop.setup_data()
            trainer.reload_dataloaders_every_n_epochs = 0
            log.info(
                f"[CRAIG] Active train_dataloader at start epoch {trainer.current_epoch}: "
                f"{trainer.num_training_batches} batches"
            )

    def on_train_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        # Disarm the one-shot reload flag right after Lightning reloads the loader
        # so workers stay persistent (no respawning) on non-selection epochs.
        if getattr(trainer, "reload_dataloaders_every_n_epochs", 0) != 0:
            trainer.reload_dataloaders_every_n_epochs = 0
            log.info(
                f"[CRAIG] Active train_dataloader at epoch {trainer.current_epoch}: "
                f"{trainer.num_training_batches} batches"
            )

    def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        completed_epochs = trainer.current_epoch + 1
        max_epochs = trainer.max_epochs or 0
        if completed_epochs >= max_epochs:
            return

        # Check whether warmup has finished (optionally waiting for val/CER threshold)
        if self._active_start_epoch is None:
            if completed_epochs < self.warmup_epochs:
                return
            if self.warmup_cer_threshold is not None:
                val_cer = trainer.callback_metrics.get("val/CER")
                if val_cer is None or float(val_cer) > self.warmup_cer_threshold:
                    log.info(
                        f"[CRAIG] Waiting past epoch {completed_epochs}: "
                        f"val/CER={float(val_cer):.2f}% > {self.warmup_cer_threshold:.1f}%"
                        if val_cer is not None
                        else f"[CRAIG] Waiting past epoch {completed_epochs}: val/CER unavailable"
                    )
                    return

            self._active_start_epoch = completed_epochs
            if self.save_warmup_checkpoint and completed_epochs > 0:
                ckpt_dir = Path(trainer.default_root_dir) / "checkpoints"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                warmup_ckpt = ckpt_dir / f"warmup_epoch={completed_epochs}.ckpt"
                trainer.save_checkpoint(str(warmup_ckpt))
                log.info(f"[CRAIG] Saved warmup checkpoint to {warmup_ckpt}")

        if (completed_epochs - self._active_start_epoch) % self.select_every_n_epochs == 0:
            self._select_and_apply(trainer, pl_module, target_epoch=completed_epochs)

    def _select_and_apply(
        self, trainer: Any, pl_module: Any, target_epoch: int
    ) -> None:
        if self._last_selected_epoch == target_epoch:
            return
        self._last_selected_epoch = target_epoch

        datamodule = trainer.datamodule
        total_windows = len(datamodule.train_eval_dataset)
        subset_size = max(1, int(round(total_windows * self.subset_fraction)))

        t0 = time.perf_counter()
        if self.method == "craig":
            eval_loader = datamodule.train_eval_dataloader(
                batch_size=self.eval_batch_size
            )
            gradients = _extract_last_layer_gradients(
                pl_module=pl_module,
                dataloader=eval_loader,
                grad_mode=self.grad_mode,
                proj_dim=self.proj_dim,
                seed=self.seed,
            )
            indices, weights, stats = select_craig_subset(
                gradients=gradients,
                subset_size=subset_size,
                normalize_weights=self.normalize_weights,
                weight_clip_max=self.weight_clip_max,
                use_weights=self.use_weights,
                distance_metric=self.distance_metric,
            )
        else:
            indices, weights, stats = select_random_subset(
                num_samples=total_windows,
                subset_size=subset_size,
                seed=self.seed + target_epoch,
            )
        elapsed = time.perf_counter() - t0

        datamodule.set_train_subset(indices.tolist(), weights.tolist())
        # Arm a one-shot DataLoader reload for the upcoming epoch only
        trainer.reload_dataloaders_every_n_epochs = 1

        # Count how many distinct sessions are represented in the chosen subset
        cum_sizes = datamodule.train_eval_dataset.cumulative_sizes
        session_ids = np.searchsorted(cum_sizes, indices, side="right")
        session_counts = np.bincount(session_ids, minlength=len(cum_sizes)).tolist()

        record = {
            "target_epoch": target_epoch,
            "method": self.method,
            "total_windows": total_windows,
            "subset_size": int(len(indices)),
            "subset_fraction": float(len(indices) / total_windows),
            "selection_time_sec": round(elapsed, 3),
            "unique_sessions": int(sum(c > 0 for c in session_counts)),
            "session_counts": session_counts,
            **stats,
        }
        self._history.append(record)

        log.info(
            f"[CRAIG:{self.method}] Epoch {target_epoch}: selected "
            f"{len(indices)}/{total_windows} windows "
            f"({100.0 * len(indices) / total_windows:.1f}%) in {elapsed:.2f}s | "
            f"weight max={stats['weight_max']:.2f}, std={stats['weight_std']:.2f}, "
            f"mean_dist={stats['mean_dist']:.4f}"
        )

        if trainer.logger is not None:
            trainer.logger.log_metrics(
                {
                    "craig/subset_size": float(len(indices)),
                    "craig/selection_time_sec": float(elapsed),
                    "craig/weight_max": float(stats["weight_max"]),
                    "craig/weight_std": float(stats["weight_std"]),
                    "craig/mean_dist": float(stats["mean_dist"]),
                    "craig/unique_sessions": float(record["unique_sessions"]),
                },
                step=trainer.global_step,
            )

        history_path = Path(trainer.default_root_dir) / "craig_history.json"
        history_path.write_text(json.dumps(self._history, indent=2))
