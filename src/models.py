# src/models.py

import numpy as np
from scipy.special import logsumexp
import jax.numpy as jnp
from jax.nn import log_softmax
import numpyro
import numpyro.distributions as dist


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
        tau0=1, 
        weights_scale="lin", 
        model_type="linear"
):
    """Score model with hierachical prior, lin or log scaled weigths 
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

    mu = numpyro.sample(
        "mu", dist.Normal(mu0, smu).expand([p]).to_event(1)
    )

    tau = numpyro.sample(
        "tau", dist.HalfNormal(tau0).expand([p]).to_event(1)
    )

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
