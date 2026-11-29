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

| name (`<name>`)      | source | used for |
|----------------------|--------|----------|
| `ml100k`, `ml1m`     | MovieLens (GroupLens) | Tables 2-4, Figures 2-3 |
| `ciao`               | CiaoDVD | Tables 2-4, Figures 2-3 |
| `yelp_phoenix`       | Yelp Open Dataset (Phoenix) | Tables 2-4, Figures 2-3 |
| `goodreads_comics`   | Goodreads Comics (UCSD) | Tables 2-4, Figures 2-3 |
| `amazon_vg23`, `amazon_instr`, `amazon_office` | Amazon Reviews 2023 (McAuley Lab): Video Games / Musical Instruments / Office Products, 10-core | Tables 2-4, Figures 2-3 |
| `epinions`           | Epinions ratings (KONECT `epinions-rating`) | held-out MF evaluation |
| `movietweetings`     | MovieTweetings | held-out MF evaluation |
| `bookcrossing`       | Book-Crossing | confirmation suite (MF) |
| `ml20m`              | MovieLens-20M | scale check (MF) |
