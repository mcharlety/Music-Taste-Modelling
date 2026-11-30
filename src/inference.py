from jax import random
import jax.numpy as jnp
from numpyro.infer import MCMC, NUTS

from numpyro.infer import Predictive, SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoDiagonalNormal, AutoMultivariateNormal, AutoIAFNormal
from numpyro.optim import Adam

from src import models

DEFAULT_CONFIG = {
    'seed': 0,
    'verbose': False,
    'prior': {
        'mu0': 0,
        'smu': 1,
        'stau': 1,
        'prior_type': 'hierarchical'
    },
    'mcmc': {
        'num_warmup': 300,
        'num_samples': 500,
        'num_chains': 2,
        'chain_method': 'sequential',
    },
    'svi': {
        'guide_type': 'diagonal',
        'adam_lr': 0.01,
        'n_steps': 2000,
        'posterior_samples': 1000
    },
    'model': {
        'weights_scale': 'log',
        'model_type': 'linear',
    },
    'inference': 'svi',
}

def run_mcmc(X, counts, *, config):
    """
    Run MCMC for the hierarchical score model.
    """

    mcmc = MCMC(
        NUTS(models.hierarchical_score_model),
        **config['mcmc'],
    )

    mcmc.run(
        random.key(config['seed']),
        jnp.asarray(X),
        jnp.asarray(counts),
        **config['prior'],
        **config['model'],
    )

    posterior = mcmc.get_samples(group_by_chain=True)
    if config['verbose']:
        mcmc.print_summary(exclude_deterministic=False)
        print(f"Posterior samples: {posterior.keys()}")
        print(f"Chains: {posterior['theta'].shape[0]}, Samples: {posterior['theta'].shape[1]}")
        print(f"Users: {posterior['theta'].shape[2]}, Features: {posterior['theta'].shape[3]}")
    return mcmc, posterior


def run_svi(X, counts, *, config):

    model = models.hierarchical_score_model
    seed = config['seed']
    guide_type = config['svi']['guide_type']
    adam_lr = config['svi']['adam_lr']
    n_steps = config['svi']['n_steps']
    posterior_samples = config['svi']['posterior_samples']

    if guide_type == 'diagonal':
        guide = AutoDiagonalNormal(model)
    elif guide_type == 'multivariate':
        guide = AutoMultivariateNormal(model)
    elif guide_type == 'AutoIAFNormal':
        guide = AutoIAFNormal(model)
    else:
        raise ValueError("Unknown vi guide_type setting...")

    svi = SVI(model, guide, Adam(adam_lr), loss=Trace_ELBO())
    fit = svi.run(
        random.PRNGKey(seed), 
        n_steps, 
        jnp.asarray(X),
        jnp.asarray(counts),
        **config['prior'],
        **config['model'],
    )

    posterior = Predictive(
        model,
        guide=guide,
        params=fit.params,
        num_samples=posterior_samples,
        return_sites=("mu", "tau", "z", "theta"),
        )
    
    draws = posterior(
        random.fold_in(random.PRNGKey(seed), 1),
        X,
        counts,
        **config['prior'],
        **config["model"],
    )
    return fit, draws