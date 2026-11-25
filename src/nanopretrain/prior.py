"""Small adapter around TabICL's official sampling and generation code."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import multiprocessing as mp
import os
import random
import signal
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .common import digest, jsonable, seed_cpu, task_seeds
from .vendor.tabicl_prior.dataset import SCMPrior
from .vendor.tabicl_prior.prior_config import DEFAULT_FIXED_HP, DEFAULT_SAMPLED_HP


def prior_arguments(cfg):
    args = deepcopy(cfg["prior"])
    fixed = deepcopy(DEFAULT_FIXED_HP)
    fixed.update(args.pop("fixed_hp"))
    fixed["mix_probas"] = fixed["mix_probs"]
    fixed["max_depth_lambda"] = fixed["tree_depth_lambda"]
    fixed["n_estimators_lambda"] = fixed["tree_n_estimators_lambda"]
    sampled = deepcopy(DEFAULT_SAMPLED_HP)
    for key, value in args.pop("sampled_hp_max_mean").items():
        sampled[key]["max_mean"] = value
    return {**args, "fixed_hp": fixed, "sampled_hp": sampled,
            "n_jobs": 1, "num_threads_per_generate": 1, "device": "cpu"}


def prior_snapshot(cfg):
    return jsonable(prior_arguments(cfg))


def data_identity(cfg):
    # Execution worker count has no influence on data identity.
    return digest({"seed": cfg["seed"], "prior": prior_snapshot(cfg),
                   "generator_version": "tabicl-c4cd0d02-resource-threads-1"})


class RecordedPrior(SCMPrior):
    # Repeated numerical failure is an error, not a reason to change sampled hyperparameters.
    max_nonfinite_rejections = 10

    def generate_dataset(self, params):
        params = dict(params)
        sampled_causal = params["is_causal"]
        if params["prior_type"] == "tree_scm":
            params["is_causal"] = False  # Explicitly matches upstream TreeSCM.
        self.attempts = 0
        self.nonfinite_rejections = 0
        self.nonfinite_candidates = []
        self.sampled_parameters = jsonable(params)
        self.sampled_parameters["sampled_is_causal"] = bool(sampled_causal)
        return super().generate_dataset(params)

    def delete_unique_features(self, X, d):
        self.attempts += 1
        return super().delete_unique_features(X, d)


    def sanity_check(self, X, y, train_size, **kwargs):
        # Preserve upstream label checks and their random permutations first.
        # Thus every previously successful finite table retains its exact RNG path.
        if not super().sanity_check(X, y, train_size, **kwargs):
            return False
        invalid_X, invalid_y = ~torch.isfinite(X), ~torch.isfinite(y)
        if invalid_X.any() or invalid_y.any():
            self.nonfinite_rejections += 1
            self.nonfinite_candidates.append({"candidate": self.attempts,
                                              "nonfinite_X_values": int(invalid_X.sum()),
                                              "nonfinite_y_values": int(invalid_y.sum())})
            if self.nonfinite_rejections >= self.max_nonfinite_rejections:
                raise FloatingPointError(
                    f"{self.nonfinite_rejections} non-finite candidates under one parameter draw; "
                    f"parameters={self.sampled_parameters}")
            return False  # Upstream loop regenerates with the same sampled params.
        return True


def generate_table(cfg, stream, task_id):
    started = time.perf_counter()
    seeds = task_seeds(cfg["seed"], stream, task_id)
    # Also safe when called directly in tests: do not disturb training CPU RNG.
    saved = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    try:
        seed_cpu(seeds)
        prior = RecordedPrior(**prior_arguments(cfg))
        with torch.no_grad():
            X, y, features, lengths, positions = prior.get_batch()
        d, c = int(features[0]), int(positions[0])
        X = X[0, :, :d].contiguous().numpy()
        y = y[0].long().numpy()
        classes = np.unique(y)
        if not np.isfinite(X).all() or not np.array_equal(classes, np.arange(len(classes))):
            raise ValueError(f"Invalid generated values or label encoding: {stream}/{task_id}")
        if not np.array_equal(np.unique(y[:c]), classes) or not np.array_equal(np.unique(y[c:]), classes):
            raise ValueError("Official split validity check failed")
        checksum = hashlib.sha256(X.tobytes() + y.tobytes() + np.int64(c).tobytes()).hexdigest()
        p = prior.sampled_parameters
        metadata = {"stream": stream, "task_id": task_id, "seeds": seeds,
                    "requested_features": p["num_features"], "actual_features": d,
                    "requested_classes": p["num_classes"], "actual_classes": len(classes),
                    "rows": int(lengths[0]), "context_rows": c,
                    "branch": p["prior_type"], "is_causal": p["is_causal"],
                    "generation_attempts": prior.attempts, "sha256": checksum,
                    "nonfinite_rejections": prior.nonfinite_rejections,
                    "nonfinite_candidates": prior.nonfinite_candidates,
                    "sampled_parameters": p, "generation_seconds": time.perf_counter() - started}
        return {"X": X, "y": y, "context_rows": c, "metadata": metadata}
    except FloatingPointError as error:
        raise FloatingPointError(f"Generation failed for {stream}/{task_id}, seeds={seeds}: {error}") from error
    finally:
        random.setstate(saved[0])
        np.random.set_state(saved[1])
        torch.set_rng_state(saved[2])


def _worker_init(threads):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    # Retain the controller for worker lifetime.
    global _thread_limiter
    _thread_limiter = threadpool_limits(limits=threads)


@contextmanager
def table_stream(cfg, stream, start=0, count=None):
    """Bounded queue; consume in task-id order, regardless of completion order."""
    workers = cfg["generation"]["workers"]
    capacity = cfg["generation"]["prefetch_tables"]
    if workers < 1 or capacity < workers:
        raise ValueError("Prefetch capacity must be at least the positive worker count")
    end = None if count is None else start + count
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                   initializer=_worker_init,
                                   initargs=(cfg["generation"]["threads_per_worker"],))
    pending = deque()
    next_id = start

    def fill():
        nonlocal next_id
        while len(pending) < capacity and (end is None or next_id < end):
            pending.append(executor.submit(generate_table, cfg, stream, next_id))
            next_id += 1

    def iterator():
        fill()
        while pending:
            result = pending.popleft().result()
            fill()
            yield result

    try:
        yield iterator()
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
