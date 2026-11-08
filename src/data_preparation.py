import numpy as np
import pandas as pd


def filter_df(df, organic_only=True, played_ratio_cutoff=50, min_events_per_user=200):
    """Filter listens dataset by event type,  playtime and min events per user
    Parameters:
        df (pandas df): dataset
        organic_only (bool): whether to filter for organic events only
        played_ratio_cutoff (int): minimum played ratio percentage to keep an event
        min_events_per_user (int): minimum number of events per user to keep a user
    """
    events_original = len(df.index)
    users_original = df['uid'].nunique()
    events_before = events_original
    print(f"Starting with {events_original:,} events and {users_original:,} users")

    if organic_only:
        df = df[df["is_organic"] == 1]
        print(f"Organic filter: dropped {events_before - len(df):,} events ({(events_before - len(df))/events_before:.1%})"
              f" | {len(df):,} remaining")
        events_before = len(df)

    if played_ratio_cutoff > 0:
        df = df[df["played_ratio_pct"] >= played_ratio_cutoff]
        print(f"Playtime filter: dropped {events_before - len(df):,} events ({(events_before - len(df))/events_before:.1%} )"
              f" | {len(df):,} remaining")
        events_before = len(df)

    if min_events_per_user > 0:
        events_per_user = df["uid"].value_counts()
        eligible_users = events_per_user[
        events_per_user >= min_events_per_user
        ].index
        df = df[df["uid"].isin(eligible_users)]
        print(f"Events per user filter: dropped {events_before - len(df):,} events ({(events_before - len(df))/events_before:.1%})"
              f" | {len(df):,} remaining")
        events_before = len(df)

    print()
    print(f"Total remaining: {len(df):,} events ({len(df) / events_original:.1%})"
          f" | {df['uid'].nunique():,} users ({df['uid'].nunique()/users_original:.1%})")
    print(f"Indiviual Tracks: {df["item_id"].nunique():,}")
    return df
