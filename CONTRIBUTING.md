# Contributing

Thanks for your interest in improving this project!

## Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## Style

This project uses [ruff](https://docs.astral.sh/ruff/) for linting.

```bash
ruff check .
```

Keep the codebase lint-clean before opening a pull request.

## Running experiments

For a quick end-to-end check, use the moderate showcase configuration:

```bash
python run_experiments.py --config configs/moderate.yaml
```

See `README.md` for dataset setup and the full configuration.

## Pull request expectations

- All tests pass (`pytest -q`) and linting is clean (`ruff check .`).
- One logical change per pull request.
- Describe what changed and how it was tested.
