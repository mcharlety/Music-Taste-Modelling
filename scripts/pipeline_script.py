import argparse
import json

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
from datetime import datetime

from src import preprocessing, models, inference, checks, plotting



def run_pipeline(config, output_dir):
    # setup output directory
    data_config = config['data']
    model_type = config['model']['model_type']
    prior_type = config['prior']['prior_type']
    inference_type = config['inference']

    run_name = f"{data_config['dataset']}_{data_config['n_users']}users"
    if data_config['dataset'] == 'yambda':
        run_name += f"_{data_config['pcs']}pcs"
    run_name += f"_{model_type}_{prior_type}_{inference_type}"
    if inference_type == 'svi':
        run_name += f"_{config['svi']['guide_type']}"
    run_name += f"_seed{config['seed']}"

    timestamp = datetime.now().strftime("%m%d_%H%M%S_%f")
    run_name = f"{timestamp}_{run_name}"

    run_dir = Path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    
    # loading dataset

    X, counts_train, counts_val, data = preprocessing.load_dataset(
        dataset=config['data']['dataset'], 
        preloaded=config['data']['preloaded'],
        n_users=config['data']['n_users'],
        pcs=config['data']['pcs'], 
        train_split_frac=config['data']['train_val_split'],
        sampling_seed=config['data']['sampling_seed'],
        split_seed=config['data']['train_val_split_seed'],
        m4a_feature_list=config['data']['m4a_feature_list'],
        standardize_music4all=config['data']['standardize_music4all'],
        data_dir=Path(config['data']['data_dir']),
        preloaded_data_dir=config['data']['preloaded_data_dir'],
        whiten=config['data']['whiten']
    )
    # Scaling prior
    import copy
    d = X.shape[1]
    p = d if model_type == 'linear' else d + d * (d + 1) // 2
    fit_config = copy.deepcopy(config)
    fit_config['prior']['smu'] = config['prior']['smu'] / np.sqrt(p)
    fit_config['prior']['stau'] = config['prior']['stau'] / np.sqrt(p)

    #prior predictive check
    from jax import random
    import jax.numpy as jnp
    from numpyro.infer import Predictive

    prior_pred = Predictive(models.hierarchical_score_model,
                        num_samples=config['checks']['n_draws'],
                        return_sites=("theta",))
    prior_theta = prior_pred(random.fold_in(random.key(config['seed']), 2),
                         jnp.asarray(X), jnp.asarray(counts_train),
                         **fit_config['prior'], **fit_config['model'])["theta"]

    catalogue = checks.build_catalogue(np.asarray(X), model_type)
    n_u = counts_train.sum(axis=1).astype(int)
    prior_results = checks.predictive_check(
        prior_theta, catalogue, np.asarray(X), counts_train, n_u,
        np.random.default_rng([config['seed'], 2]),
        n_draws=config['checks']['n_draws'], top_share=config['checks']['top_share'],
    )
    np.savez(run_dir / 'prior_checks.npz', **prior_results)
    for name in ("concentration", "BUS", "WUS", "CTP"):
        print(f"prior {name}: observed {prior_results[name + '_obs']:.3f}, p_B {prior_results[name + '_pB']:.2f}")
    
    fig = plotting.plot_check(prior_results, "Prior predictive check")
    fig.savefig(run_dir / 'prior_checks.png', dpi=150)
    plt.close(fig)
    
    with open(run_dir / 'effective_prior.json', 'w') as f:
        json.dump(fit_config['prior'], f, indent=4)
    
    
    # inference of posterior distribution
    inference_type = config['inference']
    
    if inference_type not in ('mcmc', 'svi'):
        raise ValueError(f"Unknown inference method: {inference_type}")
    
    fit_start = time.perf_counter()
    if inference_type == 'mcmc':
        print("Inference using MCMC...")
        mcmc, posterior = inference.run_mcmc(X, counts_train, config=fit_config)
    elif inference_type == 'svi':
        print(f"Inference using SVI with a {config['svi']['guide_type']} guide...")
        fit, posterior = inference.run_svi(X, counts_train, config=fit_config)


    fit_seconds = time.perf_counter() - fit_start
    print(f"Fit time: {fit_seconds:.2f} seconds")

    # save config
    with open(run_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=4)

    # save posterior samples
    np.savez(run_dir / 'posterior.npz', **posterior)

    # save the exact data used for this fit
    np.savez(
        run_dir / 'inputs.npz',
        X=X,
        counts_train=counts_train,
        counts_val=counts_val,
        user_ids=data['user_ids'],
        track_ids=data['track_ids'],
    )

    # save inference diagnostics
    if inference_type == 'mcmc':
        extra_fields = mcmc.get_extra_fields(group_by_chain=True)
        np.savez(
            run_dir / 'diagnostics.npz',
            fit_seconds=fit_seconds,
            diverging=extra_fields['diverging'],
        )
    elif inference_type == 'svi':
        np.savez(run_dir / 'diagnostics.npz', fit_seconds=fit_seconds, loss_history=fit.losses)

    # validation
    nlpd_u, nlpd = models.fast_nlpd(
        X, counts_val, posterior['theta'], model=model_type
    )
    uniform_nlpd = models.uniform_baseline(X)
    active_user_ids=data['user_ids'][counts_val.sum(axis=1) > 0]
    np.savez(
        run_dir / 'metrics.npz',
        nlpd_per_user=nlpd_u,
        nlpd_per_event=nlpd,
        uniform_baseline=uniform_nlpd,
        active_user_ids=active_user_ids,
    )
    

# posterior predictive check on the training counts
    rng = np.random.default_rng(config['seed'])
    check_results = checks.predictive_check(
        posterior['theta'], catalogue, np.asarray(X), counts_train, n_u, rng,
        n_draws=config['checks']['n_draws'], top_share=config['checks']['top_share'],
    )
    np.savez(run_dir / 'checks.npz', **check_results)
    for name in ("concentration", "BUS", "WUS", "CTP"):
        print(f"{name}: observed {check_results[name + '_obs']:.3f}, p_B {check_results[name + '_pB']:.2f}")

    fig = plotting.plot_check(check_results, "Posterior predictive check")
    fig.savefig(run_dir / 'checks.png', dpi=150)
    plt.close(fig)

    print(f"Results saved to {run_dir}")
    print(f"Fit time: {fit_seconds:.1f} seconds")
    print(f"Validation NLPD overall: {nlpd:.4f}")
    print(f"Uniform NLPD baseline: {uniform_nlpd:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the pipeline script for the hierarchical score model.")
    parser.add_argument("--config", required=True, help="Path to the configuration file")
    parser.add_argument("--output", required=True, help="Path to the output directory")
    args = parser.parse_args()
    with open(args.config, "r") as f:
        config = json.load(f)
    run_pipeline(config, args.output)
    print("Pipeline completed successfully.")
