# Contributing

Thank you for contributing to Community Fire-Risk Early Warning System.

## Development setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

## Guidelines

- Keep processing local-first.
- Prefer transparent and explainable signals.
- Do not add external APIs without documenting privacy and dependency implications.
- Keep dashboard text readable and accessible.
- Add documentation when behavior changes.
- Never commit secrets or private datasets.

## Pull requests

Please include:
1. What changed
2. Why it changed
3. How it was tested
4. New dependencies, if any
5. Screenshots for substantial UI changes
