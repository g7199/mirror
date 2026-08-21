"""ML-1M loading and per-user temporal split (leakage-free).

Split protocol: for each user, ratings are sorted by timestamp (stable sort,
ties broken by original file order). The temporally LAST rating is the test
point, the second-to-last is the validation point, and everything earlier is
training data. Attack profiles are injected into the TRAIN set only; the
val/test sets contain genuine interactions exclusively.
"""

import hashlib
import os

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RATINGS_PATH = os.path.join(DATA_DIR, "ml-1m", "ratings.dat")
CACHE_PATH = os.path.join(DATA_DIR, "ml1m_split.npz")

ML1M_ZIP_MD5 = "c4d9eecfca2ab87c1945afe126590906"
N_RATINGS_EXPECTED = 1_000_209
N_USERS_EXPECTED = 6040
N_ITEMS_EXPECTED = 3706  # distinct movies actually rated


def _verify_zip():
    zip_path = os.path.join(DATA_DIR, "ml-1m.zip")
    if os.path.exists(zip_path):
        md5 = hashlib.md5(open(zip_path, "rb").read()).hexdigest()
        assert md5 == ML1M_ZIP_MD5, f"ml-1m.zip md5 mismatch: {md5}"


def load_ml1m_split():
    """Returns dict with contiguous ids and temporal train/val/test arrays."""
    if os.path.exists(CACHE_PATH):
        z = np.load(CACHE_PATH)
        return {k: z[k] for k in z.files}

    _verify_zip()
    users_raw, items_raw, ratings, ts = _parse_dat()
    assert len(ratings) == N_RATINGS_EXPECTED

    # contiguous remap
    uniq_u, u = np.unique(users_raw, return_inverse=True)
    uniq_i, i = np.unique(items_raw, return_inverse=True)
    n_users, n_items = len(uniq_u), len(uniq_i)
    assert n_users == N_USERS_EXPECTED and n_items == N_ITEMS_EXPECTED, (n_users, n_items)

    # per-user temporal ordering: stable sort by (user, timestamp); ties keep file order
    order = np.lexsort((np.arange(len(u)), ts, u))  # last key primary
    u_s, i_s, r_s, ts_s = u[order], i[order], ratings[order], ts[order]

    # position of each rating within its user's chronological sequence, from the end
    counts = np.bincount(u_s, minlength=n_users)
    assert counts.min() >= 20, "ML-1M guarantees >=20 ratings/user"
    ends = np.cumsum(counts)                     # one past last index per user
    idx = np.arange(len(u_s))
    pos_from_end = ends[u_s] - 1 - idx           # 0 = temporally last

    test_mask = pos_from_end == 0
    val_mask = pos_from_end == 1
    train_mask = pos_from_end >= 2

    out = {
        "n_users": np.int64(n_users), "n_items": np.int64(n_items),
        "train_u": u_s[train_mask], "train_i": i_s[train_mask], "train_r": r_s[train_mask].astype(np.float64),
        "val_u": u_s[val_mask], "val_i": i_s[val_mask], "val_r": r_s[val_mask].astype(np.float64),
        "test_u": u_s[test_mask], "test_i": i_s[test_mask], "test_r": r_s[test_mask].astype(np.float64),
    }
    # integrity checks
    assert len(out["test_u"]) == n_users and len(out["val_u"]) == n_users
    assert len(out["train_u"]) + 2 * n_users == N_RATINGS_EXPECTED
    np.savez_compressed(CACHE_PATH, **out)
    return out


def _parse_dat():
    users, items, ratings, ts = [], [], [], []
    with open(RATINGS_PATH, encoding="latin-1") as f:
        for line in f:
            a, b, c, d = line.rstrip("\n").split("::")
            users.append(int(a)); items.append(int(b)); ratings.append(int(c)); ts.append(int(d))
    return (np.asarray(users, dtype=np.int64), np.asarray(items, dtype=np.int64),
            np.asarray(ratings, dtype=np.int64), np.asarray(ts, dtype=np.int64))


# ---------------------------------------------------------------------------
# Generalized loader (multiple datasets, same leakage-free temporal split)
# ---------------------------------------------------------------------------
def _split_from_arrays(users_raw, items_raw, ratings, ts, min_ratings):
    uniq_u, u = np.unique(users_raw, return_inverse=True)
    uniq_i, i = np.unique(items_raw, return_inverse=True)
    n_users, n_items = len(uniq_u), len(uniq_i)
    order = np.lexsort((np.arange(len(u)), ts, u))
    u_s, i_s, r_s = u[order], i[order], ratings[order]
    counts = np.bincount(u_s, minlength=n_users)
    assert counts.min() >= min_ratings, f"min ratings/user {counts.min()} < {min_ratings}"
    ends = np.cumsum(counts)
    pos_from_end = ends[u_s] - 1 - np.arange(len(u_s))
    test_mask, val_mask, train_mask = pos_from_end == 0, pos_from_end == 1, pos_from_end >= 2
    out = {
        "n_users": np.int64(n_users), "n_items": np.int64(n_items),
        "train_u": u_s[train_mask], "train_i": i_s[train_mask], "train_r": r_s[train_mask].astype(np.float64),
        "val_u": u_s[val_mask], "val_i": i_s[val_mask], "val_r": r_s[val_mask].astype(np.float64),
        "test_u": u_s[test_mask], "test_i": i_s[test_mask], "test_r": r_s[test_mask].astype(np.float64),
    }
    assert len(out["test_u"]) == n_users and len(out["val_u"]) == n_users
    assert len(out["train_u"]) + 2 * n_users == len(ratings)
    return out


def _parse_ml100k():
    path = os.path.join(DATA_DIR, "ml-100k", "u.data")
    arr = np.loadtxt(path, dtype=np.int64)  # user item rating timestamp (tab-separated)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def _parse_amazon(gz_name):
    """Parse an Amazon Reviews 2018 5-core .json.gz -> (user, item, rating, ts)."""
    import gzip, json
    path = os.path.join(DATA_DIR, gz_name)
    us, it, rt, ts = [], [], [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if "overall" not in d or "reviewerID" not in d or "asin" not in d:
                continue
            us.append(d["reviewerID"]); it.append(d["asin"])
            rt.append(float(d["overall"])); ts.append(int(d.get("unixReviewTime", 0)))
    # string ids -> ints
    _, u = np.unique(np.array(us), return_inverse=True)
    _, i = np.unique(np.array(it), return_inverse=True)
    return u.astype(np.int64), i.astype(np.int64), np.array(rt), np.array(ts, dtype=np.int64)


def _parse_amazon2023(csv_name):
    """Parse an Amazon Reviews 2023 5-core benchmark CSV (user_id,parent_asin,rating,
    timestamp) -> (user, item, rating, ts). parent_asin is the item id."""
    import pandas as pd
    path = os.path.join(DATA_DIR, "benchmark", "5core", "rating_only", csv_name)
    df = pd.read_csv(path)
    u = np.unique(df["user_id"].to_numpy(), return_inverse=True)[1]
    i = np.unique(df["parent_asin"].to_numpy(), return_inverse=True)[1]
    return (u.astype(np.int64), i.astype(np.int64),
            df["rating"].to_numpy(np.float64), df["timestamp"].to_numpy(np.int64))


# Amazon 2023 5-core benchmark category datasets (name -> csv file)
AMAZON2023 = {
    "amazon_instr": "Musical_Instruments.csv",
    "amazon_office": "Office_Products.csv",
    "amazon_grocery": "Grocery_and_Gourmet_Food.csv",
    "amazon_toys": "Toys_and_Games.csv",
    "amazon_vg23": "Video_Games.csv",
}


def _parse_ml20m():
    """Parse ML-20M ratings.csv -> (user, item, rating, ts). ~20M ratings, 138K users."""
    import pandas as pd
    path = os.path.join(DATA_DIR, "ml-20m", "ratings.csv")
    df = pd.read_csv(path, dtype={"userId": np.int64, "movieId": np.int64,
                                  "rating": np.float64, "timestamp": np.int64})
    u = np.unique(df["userId"].to_numpy(), return_inverse=True)[1]
    i = np.unique(df["movieId"].to_numpy(), return_inverse=True)[1]
    return u.astype(np.int64), i.astype(np.int64), df["rating"].to_numpy(), df["timestamp"].to_numpy()


def _parse_ciao():
    """CiaoDVD movie-ratings.txt: userId,movieId,genreId,reviewId,rating,date
    -> (user, item, rating, ts). A different family (DVD e-commerce, 1-5)."""
    import datetime
    path = os.path.join(DATA_DIR, "ciao", "movie-ratings.txt")
    us, it, rt, ts = [], [], [], []
    with open(path) as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 6:
                continue
            us.append(int(p[0])); it.append(int(p[1])); rt.append(float(p[4]))
            try:
                ts.append(int(datetime.datetime.strptime(p[5], "%Y-%m-%d").timestamp()))
            except Exception:
                ts.append(0)
    u = np.unique(np.array(us), return_inverse=True)[1]
    i = np.unique(np.array(it), return_inverse=True)[1]
    return u.astype(np.int64), i.astype(np.int64), np.array(rt), np.array(ts, dtype=np.int64)


def _parse_epinions():
    """Konect epinions-rating out.* : 'user item rating ts' (1-5, unix ts).
    A distinct family (consumer-review platform). 13.7M raw ratings."""
    path = os.path.join(DATA_DIR, "epinions-rating", "out.epinions-rating")
    import pandas as pd
    df = pd.read_csv(path, sep=r"\s+", comment="%", header=None,
                     names=["u", "i", "r", "t"],
                     dtype={"u": np.int64, "i": np.int64, "r": np.float64, "t": np.int64})
    u = np.unique(df["u"].to_numpy(), return_inverse=True)[1]
    i = np.unique(df["i"].to_numpy(), return_inverse=True)[1]
    return u.astype(np.int64), i.astype(np.int64), df["r"].to_numpy(), df["t"].to_numpy()


def _parse_movietweetings():
    """MovieTweetings latest/ratings.dat: user::imdbid::rating(0-10)::ts.
    Ratings halved to the 0-5 scale (attack code assumes r_max=5).
    A distinct family: voluntary Twitter movie ratings."""
    path = os.path.join(DATA_DIR, "movietweetings.dat")
    us, it, rt, ts = [], [], [], []
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("::")
            if len(p) != 4:
                continue
            us.append(int(p[0])); it.append(int(p[1]))
            rt.append(float(p[2]) / 2.0); ts.append(int(p[3]))
    u = np.unique(np.array(us), return_inverse=True)[1]
    i = np.unique(np.array(it), return_inverse=True)[1]
    return u.astype(np.int64), i.astype(np.int64), np.array(rt), np.array(ts, dtype=np.int64)


def _parse_bx():
    """BookCrossing BX-Book-Ratings.csv: "User-ID";"ISBN";"Book-Rating" (0-10).
    0 = implicit -> dropped; explicit 1-10 halved to 0.5-5 (attack code assumes
    r_max=5, same treatment as MovieTweetings). BX has NO timestamps: ties are
    broken by a fixed-seed random order (disclosed in the paper), which makes the
    leave-last-2-out split a leave-random-2-out split. A distinct family: book
    ratings from the BookCrossing community."""
    import csv
    path = os.path.join(DATA_DIR, "bx_ratings.csv")
    us, it, rt = [], [], []
    with open(path, encoding="latin-1") as f:
        rd = csv.reader(f, delimiter=";")
        next(rd)                                    # header
        for p in rd:
            if len(p) != 3:
                continue
            r = int(p[2])
            if r == 0:                              # implicit interaction
                continue
            us.append(p[0]); it.append(p[1]); rt.append(r / 2.0)
    u = np.unique(np.array(us), return_inverse=True)[1]
    i = np.unique(np.array(it), return_inverse=True)[1]
    ts = np.random.default_rng(0).permutation(len(u)).astype(np.int64)  # fixed-seed pseudo-time
    return u.astype(np.int64), i.astype(np.int64), np.array(rt), ts


def _parse_yelp_phoenix():
    """Yelp Phoenix academic subset review JSON lines: user_id, business_id,
    stars (1-5), date (YYYY-MM-DD). A distinct family: local-business reviews."""
    import json, datetime
    path = os.path.join(DATA_DIR, "yelp_phoenix_academic_dataset",
                        "yelp_academic_dataset_review.json")
    us, it, rt, ts = [], [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            us.append(d["user_id"]); it.append(d["business_id"])
            rt.append(float(d["stars"]))
            try:
                ts.append(int(datetime.datetime.strptime(d["date"], "%Y-%m-%d").timestamp()))
            except Exception:
                ts.append(0)
    u = np.unique(np.array(us), return_inverse=True)[1]
    i = np.unique(np.array(it), return_inverse=True)[1]
    return u.astype(np.int64), i.astype(np.int64), np.array(rt), np.array(ts, dtype=np.int64)


def _parse_goodreads_comics():
    """UCSD Book Graph comics reviews JSON lines: user_id, book_id, rating (0-5,
    0 = unrated -> dropped), date_added. A distinct family: Goodreads book ratings."""
    import gzip, json, datetime
    path = os.path.join(DATA_DIR, "goodreads_comics.json.gz")
    us, it, rt, ts = [], [], [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            r = int(d.get("rating", 0))
            if r == 0:
                continue
            us.append(d["user_id"]); it.append(d["book_id"]); rt.append(float(r))
            try:
                ts.append(int(datetime.datetime.strptime(
                    d["date_added"], "%a %b %d %H:%M:%S %z %Y").timestamp()))
            except Exception:
                ts.append(0)
    u = np.unique(np.array(us), return_inverse=True)[1]
    i = np.unique(np.array(it), return_inverse=True)[1]
    return u.astype(np.int64), i.astype(np.int64), np.array(rt), np.array(ts, dtype=np.int64)


def _kcore(u, i, r, t, min_u=20, min_i=10):
    """Iterative k-core: keep users with >=min_u ratings and items with >=min_i ratings."""
    while True:
        n0 = len(u)
        uc = np.bincount(u); keep = uc[u] >= min_u
        u, i, r, t = u[keep], i[keep], r[keep], t[keep]
        ic = np.bincount(i); keep = ic[i] >= min_i
        u, i, r, t = u[keep], i[keep], r[keep], t[keep]
        if len(u) == n0:
            break
    return u, i, r, t


def load_split(name="ml1m"):
    """Unified entry: name in {'ml1m','ml100k'}. Cached per dataset."""
    if name == "ml1m":
        return load_ml1m_split()
    cache = os.path.join(DATA_DIR, f"{name}_split.npz")
    if os.path.exists(cache):
        z = np.load(cache); return {k: z[k] for k in z.files}
    if name == "ml100k":
        u, i, r, t = _parse_ml100k(); min_r = 20  # ML-100K keeps users with >=20 ratings
    elif name == "amazon_vg":
        u, i, r, t = _parse_amazon("Video_Games_5.json.gz")
        u, i, r, t = _kcore(u, i, r, t, min_u=10, min_i=10)  # 20-core cascades to empty
        u = np.unique(u, return_inverse=True)[1]; i = np.unique(i, return_inverse=True)[1]
        min_r = 10
    elif name == "ciao":
        u, i, r, t = _parse_ciao()
        u, i, r, t = _kcore(u, i, r, t, min_u=8, min_i=8)
        u = np.unique(u, return_inverse=True)[1]; i = np.unique(i, return_inverse=True)[1]
        min_r = 8
    elif name == "movietweetings":
        u, i, r, t = _parse_movietweetings()
        u, i, r, t = _kcore(u, i, r, t, min_u=10, min_i=10)
        u = np.unique(u, return_inverse=True)[1]; i = np.unique(i, return_inverse=True)[1]
        min_r = 10
    elif name == "epinions":
        u, i, r, t = _parse_epinions()
        u, i, r, t = _kcore(u, i, r, t, min_u=20, min_i=60)
        u = np.unique(u, return_inverse=True)[1]; i = np.unique(i, return_inverse=True)[1]
        min_r = 20
    elif name == "bookcrossing":
        u, i, r, t = _parse_bx()
        u, i, r, t = _kcore(u, i, r, t, min_u=10, min_i=10)
        u = np.unique(u, return_inverse=True)[1]; i = np.unique(i, return_inverse=True)[1]
        min_r = 10
    elif name == "yelp_phoenix":
        u, i, r, t = _parse_yelp_phoenix()
        u, i, r, t = _kcore(u, i, r, t, min_u=10, min_i=10)
        u = np.unique(u, return_inverse=True)[1]; i = np.unique(i, return_inverse=True)[1]
        min_r = 10
    elif name == "goodreads_comics":
        u, i, r, t = _parse_goodreads_comics()
        u, i, r, t = _kcore(u, i, r, t, min_u=10, min_i=10)
        u = np.unique(u, return_inverse=True)[1]; i = np.unique(i, return_inverse=True)[1]
        min_r = 10
    elif name == "ml20m":
        u, i, r, t = _parse_ml20m(); min_r = 20  # ML-20M guarantees >=20 ratings/user
    elif name in AMAZON2023:
        u, i, r, t = _parse_amazon2023(AMAZON2023[name])
        u, i, r, t = _kcore(u, i, r, t, min_u=10, min_i=10)  # densify 5-core -> 10-core
        u = np.unique(u, return_inverse=True)[1]; i = np.unique(i, return_inverse=True)[1]
        min_r = 10
    else:
        raise ValueError(name)
    out = _split_from_arrays(u, i, r, t, min_r)
    np.savez_compressed(cache, **out)
    return out
