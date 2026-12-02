# Contributing to NeuralForge

NeuralForge is currently an internal preview. Authorized collaborators are welcome to submit reproducible feedback; public contribution access and licensing are pending.

## Getting started
Follow the [README](README.md#quick-start) and [project instructions](AGENTS.md). Use the locked dependencies and CPU baseline.

```bash
uv sync --locked
uv run --locked pytest -m 'not cuda'
npm --prefix studio ci
npm --prefix studio test
npm --prefix studio run build
```

Use a focused branch and pull request. Explain the problem, the design decision, test evidence, and known limitations. Add regression tests for behavior changes and update affected examples and documentation. Do not claim CUDA support without actual device verification.

Never commit credentials, personal datasets, private runtime artifacts or unredacted logs. For security findings, follow [SECURITY.md](SECURITY.md). Do not submit third-party material without permission. The project's contribution licensing terms are not yet finalized.
