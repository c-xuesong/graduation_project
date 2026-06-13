"""Checkpoint I/O utilities for LGA attention-network parameters."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from jax import tree_util


REQUIRED_TOP_KEYS = ("sampling", "selection", "mutation")


def _reconstruct_array_compat(fun, args, arr_state, aval_state):
    """Compatibility reconstruct function used during legacy checkpoint load."""
    np_value = fun(*args)
    np_value.__setstate__(arr_state)
    jnp_value = jax.device_put(np_value)

    if isinstance(aval_state, dict):
        aval_state = dict(aval_state)
        aval_state.pop("named_shape", None)

    jnp_value.aval = jnp_value.aval.update(**aval_state)
    return jnp_value


def patch_legacy_jax_pickle() -> None:
    """Patch JAX legacy pickle reconstruction (drops deprecated named_shape)."""
    import jax._src.array as jax_array

    patched_flag = "_legacy_pickle_patch_applied"
    if getattr(jax_array, patched_flag, False):
        return

    original_fn = jax_array._reconstruct_array

    jax_array._legacy_pickle_patch_original = original_fn
    jax_array._reconstruct_array = _reconstruct_array_compat
    setattr(jax_array, patched_flag, True)


def _validate_top_keys(params: Any) -> None:
    if not isinstance(params, dict):
        raise TypeError(f"Checkpoint root must be dict-like, got {type(params)}.")
    for key in REQUIRED_TOP_KEYS:
        if key not in params:
            raise ValueError(f"Checkpoint missing required top-level key: {key}")


def load_meta_params(path: str | Path) -> Any:
    """Load LGA meta-parameters from pickle checkpoint."""
    patch_legacy_jax_pickle()
    ckpt_path = Path(path)
    with ckpt_path.open("rb") as f:
        params = pickle.load(f)
    _validate_top_keys(params)
    return params


def save_meta_params(path: str | Path, params: Any) -> None:
    """Save LGA meta-parameters to pickle checkpoint."""
    _validate_top_keys(params)
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_path.open("wb") as f:
        pickle.dump(params, f, protocol=pickle.HIGHEST_PROTOCOL)


def assert_checkpoint_compatible(reference_params: Any, candidate_params: Any) -> None:
    """Raise if tree structure or array shapes do not match."""
    _validate_top_keys(reference_params)
    _validate_top_keys(candidate_params)

    ref_leaves, ref_treedef = tree_util.tree_flatten(reference_params)
    cand_leaves, cand_treedef = tree_util.tree_flatten(candidate_params)
    if ref_treedef != cand_treedef:
        raise ValueError("Checkpoint tree structure mismatch.")
    if len(ref_leaves) != len(cand_leaves):
        raise ValueError("Checkpoint leaf count mismatch.")

    for idx, (ref_leaf, cand_leaf) in enumerate(zip(ref_leaves, cand_leaves, strict=True)):
        ref_shape = tuple(getattr(ref_leaf, "shape", ()))
        cand_shape = tuple(getattr(cand_leaf, "shape", ()))
        if ref_shape != cand_shape:
            raise ValueError(
                f"Leaf shape mismatch at #{idx}: reference {ref_shape} vs candidate {cand_shape}."
            )
        ref_dtype = getattr(ref_leaf, "dtype", None)
        cand_dtype = getattr(cand_leaf, "dtype", None)
        if ref_dtype is not None and cand_dtype is not None:
            if jnp.dtype(ref_dtype) != jnp.dtype(cand_dtype):
                raise ValueError(
                    f"Leaf dtype mismatch at #{idx}: reference {ref_dtype} vs candidate {cand_dtype}."
                )
