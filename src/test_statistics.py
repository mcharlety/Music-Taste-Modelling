import numpy as np

def m_u(n_plays_per_user_per_song,features):
    """
    Play-averaged feature vector m_u of every user:
    m_u = sum_t n_ut x_t / n_u

    n_plays_per_user_per_song:  (..., n_users, n_songs), or (n_songs,) for one user
                                leading axes (e.g. S simulated datasets) are kept
    features:                   (n_songs, d)

    Returns: (..., n_users, d), or (d,) for one user
    """
    return (n_plays_per_user_per_song @ features)/np.sum(n_plays_per_user_per_song,axis=-1,keepdims=True)

def concentration(n_plays_per_user_per_song):
    """
    Share of each user's plays that go to their most played song,
    as an indicator for how spread out a user's listened songs are.
    The test statistic is the median over users.

    n_plays_per_user_per_song:  (..., n_users, n_songs), or (n_songs,) for one user

    Returns: (..., n_users), or scalar for one user
    """
    return np.max(n_plays_per_user_per_song,axis=-1)/np.sum(n_plays_per_user_per_song,axis=-1)

def BUS(n_plays_per_user_per_song,features):
    """
    Between-user spread: standard deviation across users of the
    play-averaged feature vectors m_u, averaged over the d features

    n_plays_per_user_per_song:  (..., n_users, n_songs)
    features:                   (n_songs, d)

    Returns: (...), i.e. scalar for one dataset, (S,) for a stack of S datasets
    """
    m=m_u(n_plays_per_user_per_song,features)   # (..., n_users, d)
    return np.mean(np.std(m, axis=-2), axis=-1) # sd across users (..., d), then mean over features

def WUS(n_plays_per_user_per_song, features):
    """
    Within-user spread: play-weighted standard deviation of the features
    of each user's played songs around m_u, averaged over the d features.
    The test statistic is the median over users.

    n_plays_per_user_per_song:  (..., n_users, n_songs)
    features:                   (n_songs, d)

    Returns: (..., n_users)
    """
    m=m_u(n_plays_per_user_per_song,features)                                                        # (..., n_users, d)
    second=(n_plays_per_user_per_song @ features**2)/np.sum(n_plays_per_user_per_song,axis=-1,keepdims=True)  # play-weighted mean of x², (..., n_users, d)
    return np.mean(np.sqrt(np.maximum(second - m**2, 0)), axis=-1)                                   # sd per feature, then mean over features

def CTP(n_plays_per_user_per_song,top_share):
    """
    Concentration of track popularity: share of all plays (summed over users)
    that go to the top_share most played tracks

    n_plays_per_user_per_song:  (..., n_users, n_songs)
    top_share:                  float, share of tracks counted as top (0.01 on real data, 0.05 on the toy)

    Returns: (...), i.e. scalar for one dataset, (S,) for a stack of S datasets
    """
    N_t=np.sum(n_plays_per_user_per_song,axis=-2) # (..., n_songs) plays per track over all users
    k=max(1,int(round(top_share*N_t.shape[-1])))         # number of top tracks
    top=np.sort(N_t,axis=-1)[...,-k:]                    # the k largest totals
    return np.sum(top,axis=-1)/np.sum(N_t,axis=-1)       # (...,)

def shift(n_plays_per_user_per_song, features):
    """
    Population shift: length of the users' average play-averaged feature vector,
    i.e. how far the population as a whole leans away from the catalogue average.
    Sign-free (a PCA sign flip doesn't change it), so it pins s_mu, not mu_0.

    n_plays_per_user_per_song:  (..., n_users, n_songs)
    features:                   (n_songs, d)

    Returns: (...), i.e. scalar for one dataset, (S,) for a stack of S datasets
    """
    m = m_u(n_plays_per_user_per_song, features)          # (..., n_users, d)
    return np.linalg.norm(np.mean(m, axis=-2), axis=-1)   # mean over users, then length over features