# src/data_preparation.py

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from pathlib import Path


def filter_df(
        df, 
        organic_only=True, 
        played_ratio_cutoff=50, 
        min_events_per_user=200,
):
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

    print(f"Total remaining: {len(df):,} events ({len(df) / events_original:.1%})"
          f" | {df['uid'].nunique():,} users ({df['uid'].nunique()/users_original:.1%})")
    print(f"Indiviual Tracks: {df['item_id'].nunique():,}")
    print()
    return df



def downsample_users_df(df, n_users=100, seed=0):
    """Randomly sample the whole histroy of n users for more efficient experimentation.
    Parameters:
        df (pandas df): dataset
        n_users (int): number of final users
    """

    if n_users is None or n_users >= df["uid"].nunique():
        print(f"Not downsampling, using all {df['uid'].nunique():,} users...")
        return df
    print(f"Downsampling to {n_users} users...")
    uids = df["uid"].unique()
    rng = np.random.default_rng(seed)
    sampled_uids = rng.choice(uids, n_users, replace=False, )
    df_sampled = df[df["uid"].isin(sampled_uids)]
    print(f"Downsampled to {len(df_sampled):,} events ({len(df_sampled)/len(df):.1%})"
          f" | {df_sampled['uid'].nunique():,} users ({df_sampled['uid'].nunique()/df['uid'].nunique():.1%})"
          f" | {df_sampled['item_id'].nunique():,} indiviual tracks ({df_sampled['item_id'].nunique()/df['item_id'].nunique():.1%})")
    print()
    return df_sampled


def load_track_embeddings(
    embeddings_parquet_path,
    item_ids,
    batch_size=100000,
    embedding_col="normalized_embed",
):
    """Load the necessary track embeddings in batches from the embedding parquet.
    Parameters:
        embeddings_parquet_path (string): Save path of the embedding parquet.
        item_ids (array): Array of song (item_ids) to be loaded from the embedding parquet.
        batch_size (int): Number of rows loaded per batch.
        embedding_col (string): The name of the column containing the embeddings.
    Returns:
        df_total_found_embeddings (pandas df): Dataframe of found embeddings.
        missing_item_ids (array): Array of item_ids that were not found in the parquet.
    """
    missing_item_ids = item_ids
    print(f"Looking for {len(missing_item_ids)} track embeddings...")

    with pq.ParquetFile(embeddings_parquet_path) as parquet_file:
        total_rows = parquet_file.metadata.num_rows
        print(f"Total rows in parquet file: {total_rows:,}")
        df_total_found_embeddings_list = []

        for i, batch in enumerate(parquet_file.iter_batches(
            batch_size=batch_size,
            columns=["item_id", embedding_col])
        ):
            df_batch = batch.to_pandas()

            #copying only matching track features
            df_batch_found_tracks = df_batch[df_batch["item_id"].isin(missing_item_ids)].copy()
            df_batch_found_tracks[embedding_col] = (df_batch_found_tracks[embedding_col].map(np.copy))

            found_ids = df_batch_found_tracks["item_id"].unique()
            # logging progress
            rows_read = min((i + 1) * batch_size, total_rows)

            if i % 10 == 0 or rows_read == total_rows:
                print(
                    f"Rows read: {rows_read:>10,} / {total_rows:,} "
                    f"({rows_read / total_rows:5.1%})"
                    f" | Found in batch: {len(found_ids):,} tracks"
                )
            df_total_found_embeddings_list.append(df_batch_found_tracks)

            missing_item_ids = np.setdiff1d(missing_item_ids, found_ids)
            
        print(f"Missing embeddings for {len(missing_item_ids)} tracks.")
        print()
    df_total_found_embeddings = pd.concat(df_total_found_embeddings_list)

    return df_total_found_embeddings, missing_item_ids


def df_drop_item_ids(df, item_ids_drop):
    return df[~df["item_id"].isin(item_ids_drop)]


def split_train_validation_per_user(df, train_frac=0.8, seed=0):
    """Splitting filtered and sampled df into Training and Validation sets grouped per user

    """
    train = df.groupby("uid").sample(frac=train_frac, random_state=seed)
    validation = df.drop(train.index)
    return train, validation


def count_events_per_user_song(df):
    """Compute total counts per song for each user
    """
    track_counts = (df.groupby(["uid", "item_id"]).size().reset_index(name="count"))
    return track_counts


def transform_data_to_arrays(df_counts_list, df_embeddings, uids_sampled, embedding_col="normalized_embed"):
    if isinstance(df_counts_list, pd.DataFrame):
        df_counts_list = [df_counts_list]

    track_ids = df_embeddings["item_id"].to_numpy()
    user_ids = np.asarray(uids_sampled)
    # embedding array
    embedding_arr = np.stack(df_embeddings[embedding_col].to_numpy())   # shape (n_tracks, n_features)

    # counts array
    counts_arr_list = []
    for df in df_counts_list:
        counts_array = (
            df
            .pivot(index="uid", columns="item_id", values="count")
            .reindex(index=user_ids, columns=track_ids)
            .fillna(0)
            .to_numpy()
        )                                                               # shape (n_users, n_tracks)
        counts_arr_list.append(counts_array)

        #tests
        assert counts_array.sum() == df["count"].sum()
        assert counts_array.shape[0] == user_ids.shape[0]
        assert counts_array.shape[1] == track_ids.shape[0]
        assert embedding_arr.shape[0] == track_ids.shape[0]
    
    
    return counts_arr_list, embedding_arr, user_ids, track_ids


############ wrapper function for data preparation of yambda data ############
def preprocess_yambda_data(
        listens_data_dir,
        embedding_parquet_dir,
        organic_only=True,
        played_ratio_cutoff=50,
        min_events_per_user=100,
        n_users=1000,
        sample_seed=0,
        split_seed=0,
        train_split_frac=0.8,
        batch_size=100_000,
        embedding_col="normalized_embed",

):
    """
    Prepare the data for training.

    Args:
        listens_data_dir (str): The directory containing the listens data.
        embedding_parquet_dir (str): The directory containing the embedding data.
        organic_only (bool): Whether to only include organic listens.
        played_ratio_cutoff (int): The minimum played ratio to include a listen.
        min_events_per_user (int): The minimum number of events to include a user.
        n_users (int): The number of users to downsample to.
        sample_seed (int): The seed for the random number generator used in sampling the data.
        split_seed (int): The seed for the random number generator used in splitting the data.
        train_split_frac (float): The fraction of the data to use for training.
        batch_size (int): Number of rows loaded per batch.
        embedding_col (string): The name of the column containing the embeddings.

    Returns:
        dict: A dictionary containing the prepared data.
    """

    df_listens = pd.read_parquet(listens_data_dir)

    # sanity checks
    assert df_listens.shape[0] > 0, "listens data is empty"
    required_columns = [
        "uid", "timestamp", "item_id", "is_organic",
        "played_ratio_pct", "track_length_seconds",
    ]
    assert set(required_columns).issubset(df_listens.columns), (
        "listens data is missing required columns"
    )

    # filtering for organic, played ratio, and minimum events per user
    df_listens_filtered = filter_df(
        df_listens,
        organic_only=organic_only,
        played_ratio_cutoff=played_ratio_cutoff,
        min_events_per_user=min_events_per_user,
    )

    # downsampling users for more efficient experimentation
    df_listens_filtered_downsampled = downsample_users_df(
        df_listens_filtered,
        n_users=n_users,
        seed=sample_seed
    )

    # free up memory by deleting original dfs
    del df_listens
    del df_listens_filtered

    # log ids of users and items in the filtered dataset
    unique_user_ids = df_listens_filtered_downsampled["uid"].unique()
    unique_item_ids = df_listens_filtered_downsampled["item_id"].unique()

    # sanity checks
    assert df_listens_filtered_downsampled.shape[0] > 0, "filtered listens data is empty"

    # load embeddings
    df_filtered_embeddings, missing_item_ids = load_track_embeddings(
        embedding_parquet_dir,
        unique_item_ids, 
        batch_size=batch_size, 
        embedding_col=embedding_col
    )

    # drop rows with missing embeddings
    print(f"Dropping {df_listens_filtered_downsampled['item_id'].isin(missing_item_ids).sum()} events with missing embeddings...")
    print()
    df_processed = df_drop_item_ids(
        df_listens_filtered_downsampled, 
        missing_item_ids
    )
    

    # check again for min events per user after dropping missing embeddings
    print(f"Filtering again for min events per user ({min_events_per_user}) after dropping missing embeddings...")
    df_processed = filter_df(
        df_processed,
        organic_only=False,
        played_ratio_cutoff=0,
        min_events_per_user=min_events_per_user,
    )
    print()
    assert df_processed.shape[0] > 0, "processed listens data is empty"

    processed_user_ids = df_processed["uid"].unique()
    processed_item_ids = df_processed["item_id"].unique()
    print(f"Processed data contains {len(processed_user_ids):,} users and {len(processed_item_ids):,} tracks and {len(df_processed):,} events.")
    print()

    # update embeddings df if dropping of users leads to tracks beaing dropped
    df_filtered_embeddings = df_filtered_embeddings[
    df_filtered_embeddings["item_id"].isin(processed_item_ids)
    ].copy()

    # split into training and validation sets
    print(f"Splitting data into training and validation sets ({train_split_frac:.0%}/{1 - train_split_frac:.0%})...")
    df_train, df_validation = split_train_validation_per_user(
        df_processed, 
        train_frac=train_split_frac, 
        seed=split_seed
    )
    print(f"Training set contains {len(df_train):,} events ({len(df_train)/len(df_processed):.1%})")
    print(f"Validation set contains {len(df_validation):,} events ({len(df_validation)/len(df_processed):.1%})")
    print()

    # count the number of events in each set
    print("Counting events per user-song pair in training and validation sets...")
    df_train_count = count_events_per_user_song(df_train)
    df_validation_count = count_events_per_user_song(df_validation)
    assert (
        df_train_count["count"].sum()
        + df_validation_count["count"].sum()
        == len(df_processed)
    ), "Counts do not match the number of events in the processed data"
    print()

    # transform the data into a dictionary of arrays for training and validation
    print("Transforming data into arrays for training and validation...")
    counts_arr_list, embedding_arr, user_ids, track_ids = transform_data_to_arrays(
        [df_train_count, df_validation_count],
        df_filtered_embeddings,
        processed_user_ids,
        embedding_col=embedding_col,
    )
    counts_train_arr, counts_validation_arr = counts_arr_list
    print(f"Counts train array shape: {counts_train_arr.shape}")
    print(f"Counts validation array shape: {counts_validation_arr.shape}")
    print(f"Embedding array shape: {embedding_arr.shape}")
    print()

    return {
        "df_processed": df_processed,
        "counts_train_arr": counts_train_arr,
        "counts_validation_arr": counts_validation_arr,
        "embedding_arr": embedding_arr,
        "user_ids": user_ids,
        "track_ids": track_ids,
    }


def preprocess_music4all_data(
        data_dir,
        min_events_per_user=100,
        n_users=100,
        sample_seed=0,
        split_seed=0,
        train_split_frac=0.8,
        m4a_feature_list = ["popularity", "danceability", "energy", "key", "mode", "valence", "tempo"],
        standardize_music4all=True,
        print_available_features=False,

):
    available_features = ["popularity", "danceability", "energy", "key", "mode", "valence", "tempo"]
    if print_available_features:
        print(available_features)

    listens_path = (data_dir / "listening_history.csv")
    features_path = (data_dir / "id_metadata.csv")
    titles_path = (data_dir / "id_information.csv")
    genres_path = (data_dir / "id_genres.csv")

    listens_df = pd.read_csv(
        listens_path, sep="\t", dtype={"user": str, "song": str}
    ).rename(columns={"user": "uid", "song": "item_id"})

    features_df = pd.read_csv(
        features_path, sep="\t", dtype={"id": str}
    ).rename(columns={"id": "item_id"})

    titles_df = pd.read_csv(
        titles_path, sep="\t", dtype={"id": str}
    ).rename(columns={"id": "item_id", "song": "track_title"})

    id_genres_df = pd.read_csv(
        genres_path, sep="\t", dtype={"id": str}
    ).rename(columns={"id": "item_id"})

    # downsample users
    listens_downsampled_df = downsample_users_df(listens_df, n_users=n_users, seed=sample_seed)

    user_ids = listens_downsampled_df["uid"].unique()
    track_ids = listens_downsampled_df["item_id"].unique()
    track_metadata = (
        titles_df[titles_df["item_id"].isin(track_ids)]
        .merge(
            id_genres_df[["item_id", "genres"]],
            on="item_id",
            how="left",
        )
        .set_index("item_id")
    )

    train_df, val_df = split_train_validation_per_user(listens_downsampled_df,  train_frac=train_split_frac, seed=split_seed)
    train_counts_df, val_counts_df = count_events_per_user_song(train_df), count_events_per_user_song(val_df)
    df_counts_list = [train_counts_df, val_counts_df]

    # finalizing features / embedding array
    features_arr = (
        features_df.set_index("item_id")
        .loc[track_ids, list(m4a_feature_list)]
        .to_numpy(dtype=float)
    )
    track_metadata = track_metadata.reindex(track_ids)
    # counts array
    counts_arr_list = []
    for df in df_counts_list:
        counts_array = (
            df
            .pivot(index="uid", columns="item_id", values="count")
            .reindex(index=user_ids, columns=track_ids)
            .fillna(0)
            .to_numpy()
        )                                 # shape (n_users, n_tracks)
        counts_arr_list.append(counts_array)

    counts_train_arr, counts_validation_arr = counts_arr_list


    # normalize features based on training data
    if standardize_music4all:
        train_track_mask = counts_train_arr.sum(axis=0) > 0
        continuous_features = ['danceability', 'energy', 'valence', 'tempo', 'popularity']

        for col, feature in enumerate(m4a_feature_list):
            if feature in continuous_features:
                train_values = features_arr[train_track_mask, col]
                mean = train_values.mean()
                std = train_values.std()

                if std == 0:
                    std = 1.0

                features_arr[:, col] = (features_arr[:, col] - mean) / std

    #tests
    assert counts_array.sum() == df["count"].sum() 
    assert counts_array.shape[0] == user_ids.shape[0]
    assert counts_array.shape[1] == track_ids.shape[0]
    assert features_arr.shape[0] == track_ids.shape[0]

    d = {
        "counts_train_arr": counts_train_arr,
        "counts_validation_arr": counts_validation_arr,
        "embedding_arr": features_arr,
        "features": np.asarray(m4a_feature_list, dtype=str),
        "user_ids": np.asarray(user_ids, dtype=str),
        "track_ids": np.asarray(track_ids, dtype=str),
        "track_metadata": track_metadata,

    }
    print(
    f"Prepared {len(user_ids):,} users and {len(track_ids):,} tracks. "
    f"Train: {counts_train_arr.sum():,.0f} plays, "
    f"validation: {counts_validation_arr.sum():,.0f} plays."
)
    return d



############ PCA ###############

def pca_on_preped_data(prepared_data, min_var_ratio=.8, pca=None, whiten=False):
    """Fit and apply PCA on the prepared datasets features. 
        Fits only on songs occuring in training split and then transforms both train and val arrays.
        If pca is not None, just transforms train and val arrays with the given transformation.
    
    Parameters: 
        prepared_data (dict): dict returned by func data_preparation.prepare_data 
        min_var_ratio (float): min total varation to be retained by the PCs
        pca (class): already fittet transformation
    """

    X = prepared_data["embedding_arr"]

    train_mask = prepared_data["counts_train_arr"].sum(axis=0) > 0

    if pca is None:
        print(f"Fitting PCA on songs in training data...")
        pca = PCA(n_components=min_var_ratio, svd_solver="full", whiten=whiten)

        pca.fit(X[train_mask])
        print(f"{pca.n_components_} PCs, explaining {pca.explained_variance_ratio_.sum():.1%} of the variance.")
        
    print(f"Applying transformation on all songs...")
    embed_arr = pca.transform(X)
    print("done")
    print()
    return embed_arr, pca



###### loading dataset #######

def check_split_counts(counts_train, counts_val):
    if counts_train.sum() == 0:
        raise ValueError("Training split contains no plays.")
    if counts_val.sum() == 0:
        raise ValueError("Validation split contains no plays.")

def load_dataset(
        dataset, 
        n_users, 
        preloaded=True, 
        pcs=3, 
        m4a_feature_list=["danceability", "energy", "valence"], 
        standardize_music4all=True,
        train_split_frac=0.8, 
        sampling_seed=0, 
        split_seed=0,
        data_dir=Path.home() / "data_bs",
        preloaded_data_dir="data/downsampled_10user_dataset.npz",
        whiten=False,
        
):
    if dataset == 'yambda':
        if preloaded:
            data = np.load(preloaded_data_dir)
            counts_train = data["counts_train_arr"]
            counts_val = data["counts_validation_arr"]
            actual_users = counts_train.shape[0]
            if n_users is not None and actual_users != n_users:
                raise ValueError(f"Config requests {n_users} users, but the file contains {actual_users}.")
        else:
            y_listens_data_dir = data_dir / "flat/50m/listens.parquet"
            y_embed_data_dir = data_dir / "embeddings.parquet"
            data = preprocess_yambda_data(
                y_listens_data_dir,
                y_embed_data_dir,
                played_ratio_cutoff=50,
                min_events_per_user=1,
                n_users=n_users,
                sample_seed=sampling_seed,
                split_seed=split_seed,
                train_split_frac=train_split_frac,
                batch_size=100_000,
                embedding_col="normalized_embed",
            )
            counts_train = data["counts_train_arr"]
            counts_val = data["counts_validation_arr"]

        check_split_counts(counts_train, counts_val)
        if pcs is not None:
            transformed_embeddings, pca = pca_on_preped_data(data, min_var_ratio=pcs, whiten=whiten)

            assert pcs <= transformed_embeddings.shape[1], f"Requested {pcs} PCs, but only {transformed_embeddings.shape[1]} available."
            assert pcs > 0, f"Requested {pcs} PCs, but must be > 0."

            X = transformed_embeddings[:, :pcs]
            print(f"Using {pcs} PCs, explaining {pca.explained_variance_ratio_[:pcs].sum():.1%} of the variance.")
        else: 
            X = data["embedding_arr"]
            print(f"Using all {X.shape[1]} features.")
            
        return X, counts_train, counts_val, data
    
    elif dataset == 'music4all':
        m4a_data_dir =  data_dir / "music4all"
        data = preprocess_music4all_data(
            data_dir=m4a_data_dir, 
            n_users=n_users, 
            m4a_feature_list=m4a_feature_list, 
            train_split_frac=train_split_frac, 
            split_seed=split_seed, 
            sample_seed=sampling_seed,
            standardize_music4all=standardize_music4all,
        )
        X = data["embedding_arr"]
        counts_train = data["counts_train_arr"]
        counts_val = data["counts_validation_arr"]
        check_split_counts(counts_train, counts_val)
        return X, counts_train, counts_val, data

    else:
        raise ValueError("Unknown dataset...")


def save_preprocessed_data(data, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    arrays = {
        'counts_train_arr': data['counts_train_arr'],
        'counts_validation_arr': data['counts_validation_arr'],
        'embedding_arr': data['embedding_arr'],
        'user_ids': data['user_ids'],
        'track_ids': data['track_ids'],
    }

    # Music4All specific
    if 'features' in data:
        arrays['features'] = data['features']

    np.savez_compressed(save_path, **arrays)
    print(f"Preprocessed data saved to {save_path}")