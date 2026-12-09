"""Fit a listening model, evaluate held-out plays, and save the run."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src import checks, inference, models, preprocessing

DEFAULT_CONFIG = ROOT / "configs" / "base_config.json"


def read_config(path=DEFAULT_CONFIG):
    with Path(path).open() as stream:
        return json.load(stream)


def data_path(path):
    """Resolve relative data paths against the repository root."""
    return ROOT / Path(path).expanduser()


def predictive_checks(config, X, counts, posterior, directory):
    from jax import random
    from numpyro.infer import Predictive

    options = config["checks"]
    n = options["n_draws"]
    model_type = config["model"]["model_type"]
    catalogue = checks.build_catalogue(X, model_type)
    totals = counts.sum(axis=1).astype(int)
    seed = config["seed"]
    # Pass identical prior settings to the prior sampler and the fitted model.
    prior = Predictive(models.hierarchical_score_model, num_samples=n, return_sites=("theta",))
    theta = prior(random.fold_in(random.key(seed), 2), X, counts,
                  **config["model"], **config["prior"])["theta"]
    for i, (label, draws) in enumerate((("prior", theta), ("posterior", posterior["theta"]))):
        result = checks.predictive_check(
            draws, catalogue, X, counts, totals, np.random.default_rng([seed, i + 2]),
            n_draws=n, top_share=options.get("top_share", 0.01),
        )
        np.savez(directory / f"{label}_checks.npz", **result)


def run_pipeline(config, output_dir=None):
    """Run one JSON-compatible configuration and return its results directory."""
    d = config["data"]
    method = config["inference"]
    model = config["model"]["model_type"]
    if method not in {"mcmc", "svi"}:
        raise ValueError(f"Unknown inference method {method!r}")
    if config.get("checks", {}).get("n_draws", 0) < 0:
        raise ValueError("checks.n_draws must be nonnegative")

    X, train, val, data = preprocessing.load_dataset(
        dataset=d["dataset"], n_users=d["n_users"], preloaded=d.get("preloaded", True),
        pcs=d.get("pcs", 3), whiten=d.get("whiten", False),
        m4a_feature_list=d.get("m4a_feature_list", ["danceability", "energy", "valence"]),
        standardize_music4all=d.get("standardize_music4all", True),
        train_split_frac=d.get("train_val_split", 0.8), sampling_seed=d.get("sampling_seed", 0),
        split_seed=d.get("train_val_split_seed", 0), data_dir=data_path(d.get("data_dir", "data/raw")),
        preloaded_data_dir=data_path(d.get("preloaded_data_dir", "data/downsampled_10user_dataset.npz")),
    )
    try:
        user_ids, track_ids = data["user_ids"], data["track_ids"]
    finally:
        if hasattr(data, "close"):
            data.close()

    start = time.perf_counter()
    if method == "mcmc":
        fit, posterior = inference.run_mcmc(X, train, config=config)
        diagnostics = {"diverging": fit.get_extra_fields(group_by_chain=True)["diverging"]}
    else:
        fit, posterior = inference.run_svi(X, train, config=config)
        diagnostics = {"loss_history": fit.losses}
    elapsed = time.perf_counter() - start

    nlpd_u, nlpd = models.fast_nlpd(X, val, posterior["theta"], model=model)
    baseline = models.uniform_baseline(X)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    name = f"{stamp}_{d['dataset']}_{len(user_ids)}users_{model}_{method}_seed{config['seed']}"
    directory = (Path(output_dir) if output_dir is not None else ROOT / "results") / name
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    np.savez(directory / "posterior.npz", **posterior)
    np.savez(directory / "inputs.npz", X=X, counts_train=train, counts_val=val,
             user_ids=user_ids, track_ids=track_ids)
    np.savez(directory / "diagnostics.npz", fit_seconds=elapsed, **diagnostics)
    np.savez(directory / "metrics.npz", nlpd_per_user=nlpd_u, nlpd_per_event=nlpd,
             uniform_baseline=baseline, active_user_ids=user_ids[val.sum(axis=1) > 0])
    if config.get("checks", {}).get("n_draws", 0):
        predictive_checks(config, X, train, posterior, directory)
    print(f"Validation NLPD: {nlpd:.4f} nats/play (uniform: {baseline:.4f})")
    print(f"Results saved to {directory}")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--data-dir", help="Override the raw dataset directory")
    parser.add_argument("--inference", choices=["svi", "mcmc"])
    args = parser.parse_args()
    config = read_config(args.config)
    if args.data_dir:
        config["data"]["data_dir"] = str(Path(args.data_dir).expanduser().resolve())
    if args.inference:
        config["inference"] = args.inference
    run_pipeline(config, args.output)


if __name__ == "__main__":
    main()
