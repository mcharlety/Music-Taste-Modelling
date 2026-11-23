# src/models.py

import numpy as np
from scipy.special import logsumexp, softmax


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
    """
    Compute probabilities for all songs for each user (softmax of the scores)

    Softmax: exponentiate every score, then divide by the sum over all songs,
        pi_ut = exp(s_ut) / sum_t' exp(s_ut')
    so every probability is positive and each user's row sums to 1.
    A higher score gives a higher probability: if two songs' scores differ
    by 1, the better one is e ≈ 2.7 times as likely.
    (scipy first subtracts each row's largest score, which avoids overflow
    in exp and does not change the result, since it cancels in the ratio.)

    scores: (n_users, n_songs)

    Returns: (n_users, n_songs)
    """
    return softmax(scores, axis=1)



def weighted_log_likelihood(log_probs, weights):
    """
    log_probs:  (n_users, n_songs)
    weights: (n_users, n_songs)
    Returns: (1,)
    """

    return np.sum(weights * log_probs)