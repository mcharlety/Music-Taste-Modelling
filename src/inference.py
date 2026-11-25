from jax import random
import jax.numpy as jnp
from numpyro.infer import MCMC, NUTS

from src import models

DEFAULT_CONFIG = {
    'seed': 0,
    'verbose': False,
    'prior': {
        'mu0': 0,
        'smu': 1,
        'stau': 1,
        'prior_type': 'hierachical'
    },
    'mcmc': {
        'num_warmup': 300,
        'num_samples': 500,
        'num_chains': 2,
        'chain_method': 'sequential',
    },
    'model': {
        'weights_scale': 'log',
        'model_type': 'linear',
    }
}

def run_mcmc(X, counts, *, config):
    """
    Run MCMC for the hierarchical score model.
    """

    prior = config['prior']
    mu0 = prior['mu0']
    smu = prior['smu']
    stau = prior['stau']
    prior_type = prior['prior_type']


    mcmc = MCMC(
        NUTS(models.hierarchical_score_model),
        **config['mcmc'],
    )
    
    mcmc.run(
        random.key(config['seed']), 
        jnp.asarray(X), 
        jnp.asarray(counts), 
        mu0, 
        smu, 
        stau, 
        prior_type, 
        **config['model'], 
    )
    
    posterior = mcmc.get_samples(group_by_chain=True)
    if config['verbose']:
        mcmc.print_summary(exclude_deterministic=False)
        print(f"Posterior samples: {posterior.keys()}")
        print(f"Chains: {posterior['theta'].shape[0]}, Samples: {posterior['theta'].shape[1]}")
        print(f"Users: {posterior['theta'].shape[2]}, Features: {posterior['theta'].shape[3]}")
    return mcmc, posterior

