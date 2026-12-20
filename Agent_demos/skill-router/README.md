# Skill Router

A small, local demonstration of skill routing with a synthetic dataset. The sample conversations are fictional; no real user traces are included. The registry snapshot retains skill names and descriptions while omitting internal source metadata.

Product names in the catalog and examples are fictional. Skill names, workflow descriptions, and tool identifiers are retained.

The demo has no external service calls or third-party dependencies. Its baseline ranks labeled examples using lexical similarity; the prompt builder shows how a few-shot prompt can be assembled without sending it to a model.

## Run

From this directory, use Python 3.10 or later:

```bash
python skill_router.py
python skill_router.py --show-prompt
python -m unittest discover -s tests
```

The first command evaluates the local baseline against the synthetic test split. The second prints a prompt built from the synthetic examples and public skill descriptions. The notebooks in `notebooks/` walk through data preparation, prompt construction, and evaluation.

## Data

The CSV files demonstrate the routing schema with invented session IDs and conversations. They are examples only and are not representative performance results. `experiments/df_experiments.csv` is an empty template for recording results from future runs.
