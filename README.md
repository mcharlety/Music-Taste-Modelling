# BS-26 · Bayesian models of music listening

Fit a listener model on training plays and evaluate its predictions on held-out plays. The notebook and command-line script call the same runner.

## Run the 10-user example

From the repository root, in a Python environment, run

```sh
python -m pip install -r requirements-pipeline.txt
python -m scripts.pipeline_script
```

Alternatively, start Jupyter in this checkout and run all cells in [the pipeline notebook](notebooks/luis/pipeline_script.ipynb). The prepared sample is included. The optional download cell can fetch the raw Yambda listens and embeddings when you set `preloaded` to `false`. The embeddings alone need roughly 14 GiB. Existing files are reused.

## Configure an analysis

[The example config](configs/base_config.json) uses 10 listeners, three whitened PCs, a linear model, a hierarchical prior and diagonal SVI. [The 100-listener config](configs/analysis_100users.json) uses the committed 100-user sample and the inference settings from Luis's Euler config. For example, run

```sh
python -m scripts.pipeline_script --config configs/analysis_100users.json --output results
```

Select `linear` or `quadratic` under `model.model_type`, and `svi` or `mcmc` under `inference` (also available as `--inference`). For Yambda, `pcs: null` retains the original embeddings. For Music4All, set `data.dataset` to `music4all` and place the four Music4All CSV files under `<data_dir>/music4all/`. Relative data paths in the JSON resolve against the repository root. Use `--data-dir` to override the raw data directory.

Prior scaling follows `luis-dev`. With `prior.scale_by_sqrt_p` enabled, the model divides the prior scales by the square root of the number of coefficients. The runner passes the same settings to fitting and prior prediction.

Each timestamped run saves the config, exact inputs, posterior draws, diagnostics and validation metrics. The overall NLPD is weighted by the number of held-out plays. Compare it with the uniform baseline in `metrics.npz`. Prior and posterior predictive checks use the training counts. Set `checks.n_draws` to zero to skip them.
