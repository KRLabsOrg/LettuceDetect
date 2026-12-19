# AGENTS.md

Read this first if you are a coding agent or new to the code. It is the short version of
[CONTRIBUTING.md](CONTRIBUTING.md); releases are in [RELEASING.md](RELEASING.md).

## Setup and checks

```bash
pip install -e ".[dev]"   # Python 3.11+
ruff format --check lettucedetect/ lettucedetect_api/ tests/
ruff check lettucedetect/ lettucedetect_api/ tests/ --extend-exclude lettucedetect/integrations/
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest
```

The unit suite is the merge gate, and CI runs it offline. Test files are named
`test_*_pytest.py`. Tests that download a real model are marked `model_download` and are skipped
unless you run `pytest -m model_download`.

## Repository map

- `lettucedetect/detectors/`: the detectors (`encoder.py`, `llm_judge.py`, `generative.py`,
  `vela.py`, `rag_fact_checker.py`), request and result types (`types.py`), errors (`errors.py`),
  caches, and `registry.py` with `load_detector`
- `lettucedetect/models/`: inference facade, training and evaluation
- `lettucedetect/datasets/`, `lettucedetect/preprocess/`: dataset classes, RAGTruth and RAGBench
  preprocessing
- `lettucedetect/generation/`: the dataset generation pipeline
- `lettucedetect/prompts/`: prompt templates per language
- `lettucedetect/integrations/`: LangChain, Elysia and Claude Code (not linted in CI)
- `lettucedetect_api/`: FastAPI server and client
- `tests/`, `scripts/`, `demo/`, `docs/` (MkDocs)

## Rules to keep

- Published model ids are spelled `lettucedect-`, without the "t" (for example
  `KRLabsOrg/lettucedect-base-modernbert-en-v1`), next to the `tinylettuce-` models. Don't
  correct the spelling.
- No network in unit tests: use fake models and clients.
- transformers: the core needs `>=4.48.3`, the EuroBERT models need `<5` (#33), and the `vela`
  extra needs `>=5.17`.
- Library code in `lettucedetect/` raises the typed errors and never prints. See "Errors and
  logging" in CONTRIBUTING.md.
- A new detector runs the contract suite in `tests/detector_contract.py`. A new KR Labs model id
  goes in `registry.py` and `tests/test_registry_pytest.py`.
- Deprecations use `LettuceDetectDeprecationWarning` and are listed in
  `tests/test_deprecation_pytest.py`.
- Commit messages look like `fix(registry): ...`, `feat: ...` or `docs: ...`.
- A PR needs the ticked rights checkbox from the PR template; CI checks it.
