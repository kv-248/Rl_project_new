# Search regression tests

Run from `RL_Project_new/LLM_Tree_Search`:

```sh
python -m pytest tests/test_search_reuse.py -q
```

These CPU tests need `pytest`, `numpy`, `torch`, `transformers`, `tqdm`, and
`jsonlines` (the last three are imported by the search/environment package).
They use the real `MCTS` class with a deterministic toy environment and value
function. No model checkpoint, tokenizer download, dataset, or GPU is needed.

The cases cover fresh and repeated answer/beam searches, positive and negative
terminal rewards, exploration noise on/off, saving the current tree, and beam
search over a partially expanded MCTS tree. They check returned answers, retained
node identity and visits, critic calls, and an unchanged input environment.
Sampled answer searches restore root priors after success, exhaustion, or an
environment/critic failure. Deterministic noise checks cover repeated sampled
calls followed by an unsampled call, without changing unsampled prior behavior.

Scope: reuse of an **in-memory tree for the same problem and value function**.
This suite does not test loading tree JSON, token-budget accounting, or full
language-model evaluation. For an environment with unrelated pytest plugins,
set `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` before the command.
