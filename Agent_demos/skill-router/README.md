# Skill Router

A small, local demonstration of skill routing with a synthetic dataset. The sample conversations are fictional; no real user traces are included. The registry snapshot retains skill names and descriptions while omitting internal source metadata.

Product names in the catalog and examples are fictional. Skill names, workflow descriptions, and tool identifiers are retained.

The local baseline ranks labeled examples using lexical similarity and needs no third-party dependencies. The prediction notebook optionally calls the public OpenAI API with synthetic conversations and the fictionalized skill catalog; these requests may incur charges.

## Run

From this directory, use Python 3.10 or later:

```bash
python skill_router.py
python skill_router.py --show-prompt
python -m unittest discover -s tests
```

The first command evaluates the local baseline against the synthetic test split. The second prints a prompt built from the synthetic examples and public skill descriptions. The notebooks in `notebooks/` walk through data preparation, prompt construction, and evaluation.

## LLM prediction notebook

Install the optional client with `python -m pip install -r requirements.txt` in the same environment as your Jupyter kernel. Jupyter itself must also be available in that environment. Set `OPENAI_API_KEY` in your environment before starting Jupyter, and optionally set `OPENAI_MODEL` (defaults to `gpt-4o-mini`). Do not put keys in the notebook.

Run `notebooks/3-routing-judge-prediction.ipynb` in order. It sends a fictional smoke-test conversation and each synthetic test row, validates the returned skill against the catalog, compares the predictions with the local baseline, and plots a confusion matrix. It uses the SDK's public default endpoint and makes one API request per conversation. Run only with data you are permitted to send to the provider.

## Data

The CSV files demonstrate the routing schema with invented session IDs and conversations. They are examples only and are not representative performance results. `experiments/df_experiments.csv` is an empty template for recording results from future runs.
