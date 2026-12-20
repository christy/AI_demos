# Skill Router

Based on millions of real user conversations, correct skill routing prior to an Agent final reply is a strong predictor of satisfactory agent output.

This demo evaluates a lightweight skill router built with an older, low-cost commercial LLM and a few-shot prompt. The prompt uses balanced sampling of real user conversations across 63 skills in a registry.

## Evaluation Methodology

Once the user and agent complete the turns needed to determine intent, two approaches are compared against human-labeled ground truth:

- Baseline: The actual skill selected by the production agent using newer, more expensive LLMs.
- Experiment: The skill selected by this demo's few-shot prompt + cheap, older LLM.

Product names in the catalog and user chats are fictional.

## Results

- Baseline (live agent, newer/more expensive LLMs): **68%** accuracy
- Experiment (few-shot router, older/lower-cost LLM): **79%** accuracy

That was a **+16.2% relative improvement** in skill-routing accuracy just by adding a few examples into the prompt.

## Implications

- Agent output quality might be improved up to 16% by adding a few-shot prompt technique - without upgrading to newer or more expensive LLMs.
- Offloading intent/skill routing to a smaller, cheaper model could reduce both inference costs and response time before the final agent reply.
- A self-improving feedback loop: Continuously sampling recent production conversations might keep the skill router aligned with shifting user behavior and newly added skills.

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
