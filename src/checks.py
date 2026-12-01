import numpy as np
from scipy.special import softmax
from src.test_statistics import m_u, concentration, BUS, WUS, CTP, shift


def build_catalogue(X,model_type):
    """
    Feature matrix that the weights multiply, so that the scores are theta @ catalogue.T
    for both models.

    Linear:    the features themselves, one column per weight.
    Quadratic: the d features, followed by one column per product x_r x_c with r <= c,
               in np.triu_indices(d) order. This is the order in which split_theta_quadratic
               reads theta[:, d:], so column j of the catalogue belongs to weight j of theta.

    X:          (n_tracks, d) features (PCs)
    model_type: 'linear' or 'quadratic', as in config['model']['model_type']

    Returns: (n_tracks, p) with p = d (linear) or d + d(d+1)/2 (quadratic)
    """
    if model_type == 'linear':
        return X
    elif model_type == 'quadratic':
        d = X.shape[1]
        rows, cols = np.triu_indices(d)
        products = X[:, cols] * X[:, rows]               # (n_tracks, d(d+1)/2)
        return np.concatenate((X, products), axis=1)     # (n_tracks, p)
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")

def simulate_counts(theta, catalogue, n_u, rng):
    """
    Simulate play counts from the model's likelihood (softmax + multinomial) for one draw of the weights.
    Needed because hierarchical_score_model writes its likelihood with numpyro.factor, so Predictive
    returns theta but no counts. Plays are drawn by inverse CDF: NumPyro's Multinomial sampler would
    build an array of size max(n_u) x n_users x n_tracks (about 21 billion entries for 100 users).

    theta:      (n_users, p) one draw of the weights (NumPy or JAX)
    catalogue:  (n_tracks, p) from build_catalogue, matching the model type of theta
    n_u:        (n_users,) integer plays per user, e.g. counts_train.sum(axis=1).astype(int)
    rng:        NumPy generator, e.g. np.random.default_rng(seed)

    Returns: (n_users, n_tracks) simulated counts, row u sums to n_u[u]
    """
    theta=np.asarray(theta,dtype=float) #if JAX is given
    scores=theta@catalogue.T
    probs = softmax(scores, axis=-1)   # (n_users, n_tracks)
    counts = np.zeros(probs.shape)
    for u in range(len(n_u)):
        cdf = np.cumsum(probs[u])                                    # right ends of the tracks' segments
        tracks = np.searchsorted(cdf, rng.random(n_u[u]) * cdf[-1])  # one track index per play
        counts[u] = np.bincount(tracks, minlength=probs.shape[1])
    return counts

def predictive_check(theta_draws, catalogue, X, counts_obs, n_u, rng, n_draws, top_share=0.01):
    """
    Predictive check: simulate replicated play counts from draws of the weights and compare
    the test statistics of the replicates with those of the observed counts.
    Posterior check with theta from the fit, prior check with theta drawn from the prior;
    the function is the same, only the source of theta_draws differs.

    theta_draws: (..., n_users, p) draws of the weights, e.g. posterior['theta'];
                 leading axes (chains, samples) are flattened into one axis of draws
    catalogue:   (n_tracks, p) from build_catalogue, matching the model type of theta
    X:           (n_tracks, d) the PCs; the test statistics are computed on these, not on the
                 catalogue, so that they mean the same for the linear and the quadratic model
    counts_obs:  (n_users, n_tracks) observed counts (training counts)
    n_u:         (n_users,) integer plays per user, the row sums of counts_obs
    rng:         NumPy generator for the simulated plays
    n_draws:     number of draws kept after thinning (one replicated dataset per draw)

    Returns: dict with, per test statistic, the replicated values (n_kept,), the observed
             value and the predictive p-value (share of replicates >= observed)
    """
    theta_draws = np.asarray(theta_draws)
    theta_draws = theta_draws.reshape(-1, *theta_draws.shape[-2:])        # flatten (chains, samples) into one axis of draws
    step= max(1, theta_draws.shape[0] // n_draws)      # thinning step
    thinned_theta=theta_draws[::step]           # (n_kept, n_users, p)
    con=np.empty(shape=(thinned_theta.shape[0]))
    bus=np.empty(shape=(thinned_theta.shape[0]))
    wus=np.empty(shape=(thinned_theta.shape[0]))
    ctp=np.empty(shape=(thinned_theta.shape[0]))
    Shift=np.empty(shape=(thinned_theta.shape[0]))
    for i,theta in enumerate(thinned_theta):        # one replicated dataset per kept draw
        counts=simulate_counts(theta,catalogue,n_u,rng)   # (n_users, n_tracks), statistics computed and counts discarded
        con[i]=np.median(concentration(counts))
        bus[i]=BUS(counts,X)
        wus[i]=np.median(WUS(counts,X))
        ctp[i]=CTP(counts,top_share)
        Shift[i]=shift(counts,X)
    T_obs = {
        "concentration": np.median(concentration(counts_obs)),
        "BUS":           BUS(counts_obs, X),
        "WUS":           np.median(WUS(counts_obs, X)),
        "CTP":           CTP(counts_obs, top_share),
        "shift":         shift(counts_obs, X),
    }
    T_rep = {"concentration": con, "BUS": bus, "WUS": wus, "CTP": ctp, "shift": Shift}

    result = {}
    for name in T_obs:
        result[f"{name}_rep"] = T_rep[name]                           # (n_kept,) replicated values
        result[f"{name}_obs"] = T_obs[name]                           # observed value
        result[f"{name}_pB"]  = np.mean(T_rep[name] >= T_obs[name])   # share of replicates at or above the observed value
    return result