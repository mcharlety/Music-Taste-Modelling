# src/models.py

import jax
import numpy as np
from scipy.special import logsumexp
import jax.numpy as jnp
from jax.nn import log_softmax
import numpyro
import numpyro.distributions as dist
from tqdm.auto import tqdm


def linear_scores(X, beta):
    """
    Compute every user's score for every song
    using linear weighted features.

    X:      (n_songs, n_features)
    beta:   (n_users, n_features)

    Returns:    (n_users, n_songs)
    """
    return beta @ X.T


def quadratic_scores(X, beta, Q):
    """
    Compute every user's score for every song
    using linear weighted features.

    X:      (n_songs, n_features)
    beta:   (n_users, n_features)
    Q:      (n_users, n_features, n_features)

    Returns:    (n_users, n_songs)
    """
    first = linear_scores(X, beta)  # (n_users, n_songs)
    QX = Q @ X.T                    # (n_users, n_features, n_songs)
    second = np.sum(X.T * QX, axis=1) # (n_users, n_songs)

    return first + second


def song_log_probs(scores):
    """
    Compute log probabilites for all songs for each user

    scores: (n_users, n_songs)

    Returns: (n_users, n_songs)
    """

    return scores - logsumexp(scores, axis=1, keepdims=True)

def song_probs(scores):
    return np.exp(song_log_probs(scores))


def weighted_log_likelihood(log_probs, weights):
    """
    log_probs:  (n_users, n_songs)
    weights: (n_users, n_songs)
    Returns: (1,)
    """

    return np.sum(weights * log_probs)


def hierarchical_score_model(
        X,
        play_counts,
        mu0=0,
        smu=1,
        stau=1,
        prior_type="hierarchical",
        weights_scale="lin",
        model_type="linear",
        scale_by_sqrt_p=False,
        s_ind=1.0,
):
    """Score model with hierarchical prior, lin or log scaled weigths
    and using a linear or quadratic score model.
    """
    n_users = play_counts.shape[0]
    d = X.shape[1]

    if model_type == "linear": p = d
    elif model_type == "quadratic": p = d + (d**2+d)//2
    else: raise ValueError("Unknown model_type setting...")

    if weights_scale == "log":
        weights = jnp.log1p(play_counts)
    elif weights_scale == "lin":
        weights = play_counts
    else:
        raise ValueError("Unknown weigths_scale setting...")

    scale = np.sqrt(p) if scale_by_sqrt_p else 1.0
    if prior_type == "hierarchical":
        mu = numpyro.sample("mu", dist.Normal(mu0, smu / scale).expand([p]).to_event(1))
        tau = numpyro.sample("tau", dist.HalfNormal(stau / scale).expand([p]).to_event(1))

    # simple independent version were all params share the same
    # more advanced would be to fit the mu and tau for all params (maybe later)
    elif prior_type == "independent":
        mu, tau = 0.0, s_ind / scale
    else:
        raise ValueError(f"Unknown prior_type: {prior_type!r}")

    z = numpyro.sample(
        "z", dist.Normal(0.0, 1.0).expand([n_users, p]).to_event(2)
    )

    theta = numpyro.deterministic("theta", mu+tau * z)

    if model_type == "linear":
        beta = theta[:, :d]
        scores = linear_scores(X, beta)

    elif model_type == "quadratic":
        beta, Q = split_theta_quadratic(theta, d)
        scores = quadratic_scores(X, beta, Q)

    # likelihood
    log_probs = log_softmax(scores, axis=-1)
    numpyro.factor("plays", jnp.sum(weights * log_probs))


########## validation ##############

def validatio_nlpd(X, counts, theta_draws, model='linear', *, progress_bar=False):
    u, d = counts.shape
    f = X.shape[1]
    # stack chains
    theta_draws = theta_draws.reshape(-1, *theta_draws.shape[-2:])

    # compute probabilites for each user and song
    log_sum_probs = np.full(counts.shape, -np.inf)

    if model == 'linear':
        def scores(X, theta):
            beta = theta[:, :f] # one param for each user :d
            return linear_scores(X, beta)

    elif model == 'quadratic':
        def scores(X, theta):
            beta, Q = split_theta_quadratic(theta, f)
            return quadratic_scores(X, beta, Q)

    for theta in tqdm(
        theta_draws, desc="Scoring validation draws", unit="draw", disable=not progress_bar
    ):
        s = scores(X, theta)                                    # (n_users, n_songs)
        log_probs = song_log_probs(s)                    # (n_users, n_songs)
        log_sum_probs = np.logaddexp(log_sum_probs, log_probs)  # (n_users, n_songs)

    log_predictive = log_sum_probs - np.log(len(theta_draws))   # (n_users, n_songs)

  # compute NLPD per user and for all
    played = counts > 0

    loss = np.zeros_like(log_predictive)
    loss[played] = -counts[played] * log_predictive[played]
    loss_per_user = loss.sum(axis=1)
    plays_per_user = counts.sum(axis=1)
    active = plays_per_user > 0

    nlpd_per_user = (loss_per_user[active] / plays_per_user[active])

    nlpd_per_event = loss_per_user.sum() / plays_per_user.sum()

    return nlpd_per_user, nlpd_per_event

from jax.scipy.special import logsumexp as jax_logsumexp

@jax.jit
def played_log_probs(beta, catalog, users, songs):
    scores = beta @ catalog.T
    log_normalizer = jax_logsumexp(scores, axis=1)
    return scores[users, songs] - log_normalizer[users]

def fast_nlpd(X, counts, theta_draws, model="linear"):
    catalog = jnp.asarray(X)
    if model == "quadratic":
        rows, cols = jnp.triu_indices(catalog.shape[1])
        products = catalog[:, rows] * catalog[:, cols]
        catalog = jnp.concatenate((catalog, products), axis=1)
    elif model != "linear":
        raise ValueError(f"Unknown model: {model!r}")

    draws = jnp.asarray(theta_draws)
    draws = draws.reshape(-1, *draws.shape[-2:])
    if draws.shape[-1] != catalog.shape[1]:
        raise ValueError(
            f"{model} expects {catalog.shape[1]} coefficients per listener, "
            f"got {draws.shape[-1]}"
        )

    users, songs = np.nonzero(counts)
    play_counts = counts[users, songs]
    indices = (jnp.asarray(users), jnp.asarray(songs))
    log_total = np.full(len(users), -np.inf)

    for theta in tqdm(draws, desc="Scoring validation draws", unit="draw"):
        selected = played_log_probs(theta, catalog, *indices)
        np.logaddexp(log_total, np.asarray(selected), out=log_total)

    log_predictive = log_total - np.log(len(draws))
    plays = np.bincount(users, weights=play_counts, minlength=counts.shape[0])
    losses = np.bincount(
        users, weights=-play_counts * log_predictive, minlength=counts.shape[0]
    )
    active = plays > 0
    return losses[active] / plays[active], losses.sum() / plays.sum()



def uniform_baseline(X):
    return np.log(X.shape[0])


########## models helpers #########

def unpack_symmetric(q, d):
    rows, cols = jnp.triu_indices(d)
    Q = jnp.zeros((q.shape[0], d, d), dtype=q.dtype)
    Q = Q.at[:, rows, cols].add(q / 2)
    Q = Q.at[:, cols, rows].add(q / 2)
    return Q

def split_theta_quadratic(theta, d):
    beta = theta[:, :d]
    q = theta[:, d:]
    Q = unpack_symmetric(q, d)
    return beta, Q
