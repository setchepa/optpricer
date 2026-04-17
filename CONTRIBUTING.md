# Contributing

Thanks for your interest in contributing to **optpricer**. This project is a
small, focused codebase and welcomes pull requests for bug fixes, new pricing
models, improved numerical methods, documentation, and tests.

## Development setup

```bash
git clone https://github.com/<your-username>/optpricer.git
cd optpricer
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data]"
```

## Running the test suite

```bash
pytest tests/ -v
pytest tests/ --cov=engine --cov=api --cov-report=term-missing
```

All pull requests must keep the full suite green. Please add tests for new
behavior.

## Running the API locally

```bash
uvicorn api.main:app --reload
# → http://127.0.0.1:8000/docs
```

## Pull request checklist

- [ ] Tests added or updated and passing locally
- [ ] Public API changes reflected in `docs/USAGE.md`
- [ ] Architectural changes reflected in `docs/ARCHITECTURE.md`
- [ ] `README.md` examples still run
- [ ] No commented-out code, print statements, or stray debug logs

## Coding conventions

- Python 3.11+ syntax
- Prefer clear function names over inline comments
- Pricing models live under `engine/models/`; all public routing goes through
  `engine/dispatcher.py`
- Don't import models directly in the `api/` layer — route through the
  dispatcher
- For new pricing models, add both `_price()` (raw formula) and `_price_safe()`
  (with guards for `T → 0`, `σ → 0`, no-arb-bound violations)

## Reporting issues

Please open a GitHub issue with:

- A minimal, runnable code snippet reproducing the problem
- Expected vs. actual output
- Python version, platform, and `pip freeze` output if relevant

## License

By contributing you agree that your contributions will be licensed under the
[MIT License](./LICENSE).
