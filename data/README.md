# Data

The npz file is a small prepared dataset with 10 users. It contains:

Here `U` is the number of users, `T` the number of tracks and `F` the embedding size.

| Key | Shape | Current file | Content |
| --- | --- | --- | --- |
| `counts_train_arr` | `(U, T)` | `(10, 4765)` | Training play counts, users as rows and tracks as columns |
| `counts_validation_arr` | `(U, T)` | `(10, 4765)` | Same layout for validation |
| `embedding_arr` | `(T, F)` | `(4765, 128)` | One normalized embedding per track, no PCA yet |
| `user_ids` | `(U,)` | `(10,)` | User ids in row order |
| `track_ids` | `(T,)` | `(4765,)` | Track ids in count-column and embedding-row order |

The track columns in the counts match the rows in the embeddings. So column 0
of the counts and row 0 of the embeddings both refer to `track_ids[0]`.
Keep that order when using the arrays.

These are just the event counts, including repeated plays. Log weights haven't
been applied yet. A zero means no events for that user and track in that split.

To load it from the repo root:

```python
import numpy as np

data = np.load("data/downsampled_10user_dataset.npz")
counts_train = data["counts_train_arr"]
counts_val = data["counts_validation_arr"]
embeddings = data["embedding_arr"]
user_ids = data["user_ids"]
track_ids = data["track_ids"]
data.close()
```

The shapes will change when preparing a different subset.
