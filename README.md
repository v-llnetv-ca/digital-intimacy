# Digital Intimacy

Computational analysis of Google Play Store reviews for Tinder, Bumble and Hinge,
testing whether the "meaningful connection" brand pivots show up in how users
actually talk about these apps or only in the marketing.

```
DigitalIntimacySentiment/
├── data/                 Raw review CSVs (Kaggle). Git-ignored (large).
├── .venv/                Python environment. Git-ignored.
├── requirements.txt      Packages for the .venv.
│
└── v2/
    ├── rebuild.py        Pipeline: filter → VADER → MiniLM embeddings →
    │                     per-app BERTopic (Tinder retuned) → 2D UMAP
    ├── themes.py         Manual topic→theme mapping → aggregates
    ├── export_web.py     Packs the results for the portfolio case study
    ├── rebuild_out/      Intermediate + heavy outputs (topic info, logs).
    │                     Embeddings and per-review CSVs are git-ignored.
    ├── site_data/        Clean results the case study is built on
    │   ├── FINDINGS.md         Human-readable summary
    │   ├── app_summary.json
    │   ├── theme_aggregates.json
    │   ├── theme_map.csv       Every topic and the theme it was mapped to
    │   ├── monthly_volume.json
    │   ├── star_distribution.json
    │   └── slices.json         Named findings + example quotes
    └── web_export/        di_data.json, di_map.json, di_slices.json
```

## Running it

`cd v2 && ../.venv/bin/python rebuild.py` then `../.venv/bin/python themes.py`.
`rebuild.py` is resumable: cached embeddings and per-app CSVs are reused.

## History

An earlier version of this analysis lived in a Jupyter notebook (`EDA.ipynb`).
Its saved state was internally inconsistent, run across several kernel sessions,
and its Tinder topic model had collapsed with one cluster holding ~98% of Tinder
reviews, so several figures in the original deck could not be reproduced from it.

The `v2` pipeline here rebuilds the whole thing once, cleanly, from the raw CSVs,
with the Tinder model fixed and an English-only filter added. The original
notebook and its chart exports are still in this repo's git history, at commit
`274c2d0` and earlier. See `../portfolio/docs/digital-intimacy-findings.md` for
how the v2 numbers compare to the deck.
