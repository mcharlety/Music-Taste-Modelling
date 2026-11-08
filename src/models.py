# src/models.py

import numpy as np
from scipy.special import logsumexp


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