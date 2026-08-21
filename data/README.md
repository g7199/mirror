# Datasets

The datasets are **not** included in this repository. Each model run expects one
pre-built split per dataset at:

    data/<name>_split.npz

holding the arrays `n_users`, `n_items`, and per-interaction `train_u/train_i/train_r`,
`val_u/val_i/val_r`, `test_u/test_i/test_r` (a leakage-free per-user temporal split:
each user's last interaction is test, second-last is validation).

`data.py` builds these caches from the public benchmarks below; drop the raw files in
`data/` and the first `load_split(name)` call will parse and cache them, or supply your
own `<name>_split.npz` in the format above.

| name (`<name>`)      | source |
|----------------------|--------|
| `ml100k`, `ml1m`     | MovieLens (GroupLens) |
| `ciao`               | CiaoDVD |
| `yelp_phoenix`       | Yelp Open Dataset (Phoenix) |
| `goodreads_comics`   | Goodreads Comics (UCSD) |
| `amazon_vg23`, `amazon_instr`, `amazon_office` | Amazon Reviews 2023 (McAuley Lab): Video Games / Musical Instruments / Office Products, 10-core |
