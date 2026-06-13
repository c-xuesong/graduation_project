"""OpenAI-ES style meta-training for LGA attention parameters."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import optax
from jax import flatten_util
import jax.numpy as jnp

from train.checkpoint_io import (
    assert_checkpoint_compatible,
    load_meta_params,
    save_meta_params,
)
from train.config import MetaESTrainConfig, to_serializable_dict
from train.rollout_adapters import evaluate_meta_params_on_tasks, summarize_scores
from train.task_distribution import build_validation_tasks, sample_task_batch, summarize_target_counts


@dataclass(frozen=True)
class TrainingResult:
    """Final output summary for one training run."""

    run_dir: str
    best_ckpt: str
    last_ckpt: str
    baseline_ckpt: str
    best_val_mean_mps: float
    baseline_val_mean_mps: float
    best_iteration: int
    outer_iterations: int


def _centered_ranks(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 1:
        return np.zeros_like(arr, dtype=np.float32)
    ranks = np.empty_like(arr, dtype=np.float64)
    ranks[np.argsort(arr)] = np.arange(arr.size, dtype=np.float64)
    ranks = ranks / float(arr.size - 1) - 0.5
    return ranks.astype(np.float32)


def _resolve_run_dir(cfg: MetaESTrainConfig) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = Path(cfg.save_dir)
    if cfg.run_name.strip():
        return base / cfg.run_name.strip()
    return base / f"{cfg.variant}_{timestamp}"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _mean_score(
    params: Any,
    tasks,
    cfg: MetaESTrainConfig,
    seed_base: int,
) -> float:
    scores = evaluate_meta_params_on_tasks(
        meta_params=params,
        tasks=tasks,
        variant=cfg.variant,
        inner_cfg=cfg.inner_rollout,
        eval_cfg=cfg.mission_eval,
        seed_base=seed_base,
    )
    return float(np.mean(np.asarray(scores, dtype=float)))


def train_meta_es(cfg: MetaESTrainConfig) -> TrainingResult:
    """Run outer-loop ES training and persist best/last checkpoints."""
    if cfg.outer_iterations <= 0:
        raise ValueError("outer_iterations must be >= 1.")
    if cfg.es_population <= 0:
        raise ValueError("es_population must be >= 1.")
    if cfg.sigma <= 0:
        raise ValueError("sigma must be > 0.")
    if cfg.learning_rate <= 0:
        raise ValueError("learning_rate must be > 0.")
    if cfg.tasks_per_iteration <= 0:
        raise ValueError("tasks_per_iteration must be >= 1.")
    if cfg.validation_tasks <= 0:
        raise ValueError("validation_tasks must be >= 1.")
    if cfg.validate_every <= 0:
        raise ValueError("validate_every must be >= 1.")
    if cfg.checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be >= 1.")

    run_dir = _resolve_run_dir(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    _write_json(run_dir / "config.json", to_serializable_dict(cfg))

    base_params = load_meta_params(cfg.init_ckpt)
    theta0, unravel = flatten_util.ravel_pytree(base_params)
    theta = jnp.asarray(theta0, dtype=jnp.float32)

    optimizer = optax.adam(cfg.learning_rate)
    opt_state = optimizer.init(theta)

    val_seed = int(cfg.seed + cfg.task_distribution.validation_seed_offset)
    val_tasks = build_validation_tasks(
        cfg=cfg.task_distribution,
        count=cfg.validation_tasks,
        seed=val_seed,
    )
    _write_json(
        run_dir / "validation_tasks_summary.json",
        {
            "count": len(val_tasks),
            "target_count_hist": summarize_target_counts(val_tasks),
            "seed": val_seed,
        },
    )

    baseline_scores = evaluate_meta_params_on_tasks(
        meta_params=base_params,
        tasks=val_tasks,
        variant=cfg.variant,
        inner_cfg=cfg.inner_rollout,
        eval_cfg=cfg.mission_eval,
        seed_base=int(cfg.seed + 900_000),
    )
    baseline_summary = summarize_scores(baseline_scores)
    best_val_mean = float(baseline_summary["mean"])
    best_iteration = 0
    best_params = base_params

    baseline_ckpt = run_dir / "baseline_params.pkl"
    best_ckpt = run_dir / "best_params.pkl"
    last_ckpt = run_dir / "last_params.pkl"
    save_meta_params(baseline_ckpt, base_params)
    save_meta_params(best_ckpt, best_params)
    save_meta_params(last_ckpt, best_params)

    _append_jsonl(
        metrics_path,
        {
            "outer_iter": 0,
            "elapsed_s": 0.0,
            "train_proxy_mean_mps": None,
            "val_mean_mps": best_val_mean,
            "best_val_mean_mps": best_val_mean,
            "status": "baseline",
        },
    )

    rng = np.random.default_rng(cfg.seed)
    for outer_iter in range(1, cfg.outer_iterations + 1):
        iter_start = time.perf_counter()

        train_tasks = sample_task_batch(
            rng=rng,
            cfg=cfg.task_distribution,
            batch_size=cfg.tasks_per_iteration,
            prefix=f"train_{outer_iter:04d}",
        )

        theta_np = np.asarray(theta, dtype=np.float32)
        eps = rng.standard_normal((cfg.es_population, theta_np.size)).astype(np.float32)
        plus_scores = np.empty((cfg.es_population,), dtype=np.float64)
        minus_scores = np.empty((cfg.es_population,), dtype=np.float64)

        for i in range(cfg.es_population):
            eps_i = eps[i]
            plus_params = unravel(theta_np + cfg.sigma * eps_i)
            minus_params = unravel(theta_np - cfg.sigma * eps_i)
            run_seed = int(cfg.seed * 1_000_000 + outer_iter * 10_000 + i * 100)

            plus_scores[i] = _mean_score(plus_params, train_tasks, cfg, seed_base=run_seed)
            minus_scores[i] = _mean_score(minus_params, train_tasks, cfg, seed_base=run_seed)

        all_returns = -np.concatenate([plus_scores, minus_scores], axis=0)
        ranked = _centered_ranks(all_returns)
        r_plus = ranked[: cfg.es_population]
        r_minus = ranked[cfg.es_population :]

        grad = ((r_plus - r_minus)[:, None] * eps).mean(axis=0) / (2.0 * cfg.sigma)
        loss_grad = -jnp.asarray(grad, dtype=jnp.float32)
        updates, opt_state = optimizer.update(loss_grad, opt_state, params=theta)
        theta = optax.apply_updates(theta, updates)

        current_params = unravel(np.asarray(theta, dtype=np.float32))
        assert_checkpoint_compatible(base_params, current_params)

        val_mean = None
        if (
            outer_iter % cfg.validate_every == 0
            or outer_iter == 1
            or outer_iter == cfg.outer_iterations
        ):
            val_scores = evaluate_meta_params_on_tasks(
                meta_params=current_params,
                tasks=val_tasks,
                variant=cfg.variant,
                inner_cfg=cfg.inner_rollout,
                eval_cfg=cfg.mission_eval,
                seed_base=int(cfg.seed + 900_000),
            )
            val_summary = summarize_scores(val_scores)
            val_mean = float(val_summary["mean"])
            if val_mean < best_val_mean:
                best_val_mean = val_mean
                best_iteration = outer_iter
                best_params = current_params
                save_meta_params(best_ckpt, best_params)

        if outer_iter % cfg.checkpoint_every == 0 or outer_iter == cfg.outer_iterations:
            save_meta_params(last_ckpt, current_params)

        elapsed_s = float(time.perf_counter() - iter_start)
        _append_jsonl(
            metrics_path,
            {
                "outer_iter": outer_iter,
                "elapsed_s": elapsed_s,
                "train_proxy_mean_mps": float(np.mean(np.concatenate([plus_scores, minus_scores]))),
                "train_proxy_best_mps": float(np.min(np.concatenate([plus_scores, minus_scores]))),
                "val_mean_mps": val_mean,
                "best_val_mean_mps": best_val_mean,
                "sigma": float(cfg.sigma),
                "learning_rate": float(cfg.learning_rate),
            },
        )

    save_meta_params(last_ckpt, unravel(np.asarray(theta, dtype=np.float32)))
    summary = TrainingResult(
        run_dir=str(run_dir),
        best_ckpt=str(best_ckpt),
        last_ckpt=str(last_ckpt),
        baseline_ckpt=str(baseline_ckpt),
        best_val_mean_mps=float(best_val_mean),
        baseline_val_mean_mps=float(baseline_summary["mean"]),
        best_iteration=int(best_iteration),
        outer_iterations=int(cfg.outer_iterations),
    )
    _write_json(run_dir / "summary.json", asdict(summary))
    return summary

