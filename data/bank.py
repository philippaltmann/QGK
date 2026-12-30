import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

pd.set_option("future.no_silent_downcasting", True)


def make_bank(n_samples=2000, path="data/bank-full.csv", drop_duration=False):
    """Balanced subset of the UCI Bank Marketing dataset (https://doi.org/10.24432/C5K306).

    Rows are drawn per class without replacement and shuffled, after removing exact duplicates of the raw file,
    so that no sample appears in both the training and the test split.

    Args:
      n_samples (int): total number of samples (n/2 per class).
      path (str): `bank.csv` (4,521 rows, 521 positives) or `bank-full.csv` (45,211 rows, 5,289 positives).
      drop_duration (bool): drop the `duration` feature, which is only known after the call and
        is a known label leak of this dataset (kept by default).
    Returns: X (n, 16 or 15) in [0,1], y (n,) in {0,1}
    """
    n_classes = 2
    n = int(n_samples / n_classes)

    try: data = pd.read_csv(path, sep=";")
    except FileNotFoundError:
        print("bank-full.csv is missing: run `uv run python run/all.py --get-bank` or place it in data/ (https://doi.org/10.24432/C5K306).")
        sys.exit(1)
    data = data.drop_duplicates().reset_index(drop=True)
    if drop_duration and "duration" in data.columns: data = data.drop(columns=["duration"])

    # Encode categorical entries by their index of first appearance
    for column in data.columns:
        for index, entry in enumerate(data[column].unique()):
            if str(entry).lstrip('-').isnumeric() == False:
                data[column] = data[column].replace(to_replace=entry, value=float(index))
    data = data.astype(float)

    # Normalize data to [0,1]
    data = pd.DataFrame(data=MinMaxScaler().fit_transform(data), columns=data.columns)
    X = data.iloc[:, :-1].to_numpy()
    Y = data.iloc[:, -1].to_numpy()

    # Balance data: sample n rows per class without replacement
    X0, X1 = X[Y == 0], X[Y == 1]
    assert n <= min(len(X0), len(X1)), \
        f"Requested {n} samples per class, but only {min(len(X0), len(X1))} rows are available in the minority class of {path}."
    X = np.vstack([X0[np.random.choice(len(X0), n, replace=False)],
                   X1[np.random.choice(len(X1), n, replace=False)]])
    y = np.hstack((np.zeros(n), np.ones(n)))
    idx = np.random.permutation(n_samples)
    return X[idx], y[idx]
