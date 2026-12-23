# Ranked Retrieval over IranDoc (HW2)

A ranked retrieval system over the `IranDoc_Data.json` dataset using `tf-idf` (`V1` and `V2` variants) and `BM25` scoring models.

## Installation

```bash
pip install hazm
```

## Running a Single Query

```bash
python search.py "یادگیری AND \"شبکه عصبی\"" --k=10 --scorer=bm25
```

Allowed values for `--scorer` are `v1`, `v2`, and `bm25`. The default value for `--k` is `10`.

## Reproducing All Report Tables

```bash
python run_all.py
```

Running this command generates the following files inside the `results/` directory:
- `task6_preprocessing.csv`
- `task7_matrix.csv`
- `per_query_metrics.csv`
- `appendix_top5.csv`
- `task2_disagreements.csv`