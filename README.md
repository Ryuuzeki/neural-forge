<div align="center">

# NEURALFORGE

**Design neural networks visually. Validate before training. Export to PyTorch.**

A local-first neural network architecture studio for developers, researchers, and students.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![React](https://img.shields.io/badge/React-Studio-149ECA?logo=react)
![Status](https://img.shields.io/badge/Status-Internal%20preview-orange)
![Runtime](https://img.shields.io/badge/Runtime-Local%20CPU-555555)

[Quick start](#quick-start) · [Features](#features) · [Examples](examples/) · [Documentation](#documentation) · [Bahasa Indonesia](README.id.md)

</div>

![NeuralForge Visual Architecture Studio](evidence/studio/studio.png)

## Why NeuralForge?

Building neural networks should not require guessing tensor shapes or debugging incompatible layers after training begins. NeuralForge combines a visual graph editor with a Python engine and a declarative architecture format, allowing you to inspect and validate models before running experiments.

## Features

| Capability | What you can do |
| --- | --- |
| Visual architecture studio | Assemble layers on a canvas and inspect port shapes. |
| Graph validation | Identify incompatible connections before training. |
| Local CPU training | Import tabular CSV data, split datasets, fit preprocessing on training data and run experiments locally. |
| PyTorch export | Export architecture definitions and metadata as a ZIP archive. |
| Versionable architectures | Store graphs as declarative NFIR JSON files and review changes in Git. |
| CLI and Python API | Reuse the same engine in scripts and reproducible workflows. |
| Local-first operation | Run Studio on loopback with local data and opt-in diagnostic export. |

Exported architecture ZIPs do not automatically contain trained weights or preprocessing statistics; those require separate artifacts.

## Quick start

**Requirements:** Git, uv 0.10 or newer, and Node.js 20.19+ within the 20.x series or 22.12+. The locked CPU environment targets Windows x64 and Linux x86-64; uv can provision Python 3.11. Initial dependency downloads require internet access.

```bash
git clone https://github.com/Ryuuzeki/neural-forge.git
cd neural-forge
uv sync --locked
npm --prefix studio ci
npm --prefix studio run build
uv run --locked nf studio
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765), choose **Workspace → XOR classifier**, wait for **Validated**, then open **Training** to run your first CPU experiment.

Repository access is required while the project remains private.

## Try the CLI

```bash
uv run --locked nf doctor --json
uv run --locked nf validate examples/mlp.nfir.json --json
uv run --locked nf inspect examples/residual.nfir.json --json
uv run --locked nf compile examples/mlp.nfir.json --device cpu --seed 42
```

Explore the [example architectures](examples/) for minimal graphs, MLPs, CNNs, residual networks, XOR classification and regression.

## How it works

```mermaid
flowchart LR
    A[Visual Studio] --> B[NFIR JSON]
    B --> C[Graph validation]
    C --> D[PyTorch compiler]
    D --> E[Local CPU training]
    D --> F[Architecture export]
    G[CLI / Python API] --> B
```

NFIR (Neural Forge Intermediate Representation) describes architectures in a declarative JSON format that can be inspected, validated and compiled into a PyTorch module.

## Engineering evidence

The recorded Phase 05 Windows x64 validation reports **432 passing Python CPU tests and 21 passing frontend tests**, a successful Studio build, and an offline browser smoke test with no external connection attempts recorded by its guards. These are documented historical test results, not a live CI status or an independent audit.

[Inspect the test evidence and reproduction instructions](evidence/release-foundation/README.md).

## Documentation

| Resource | Description |
| --- | --- |
| [User guide](docs/panduan/penggunaan.md) | Setup, Studio, CLI, Python integration and troubleshooting (Indonesian). |
| [Module reference](docs/panduan/modul.md) | Component responsibilities and architecture (Indonesian). |
| [Case studies](docs/panduan/studi-kasus.md) | Reproducible experiments and limitations (Indonesian). |
| [NFIR schema](src/neural_forge/graph/nfir.schema.json) | Architecture format specification. |
| [Architecture decisions](docs/decisions.md) | Design evolution. |
| [Phase 05 status](docs/phase-05/README.md) | Release readiness and outstanding gates. |

## Release roadmap

- [x] Visual graph design and validation
- [x] Local CPU training and architecture export
- [x] Internal offline runtime and smoke-test evidence
- [ ] Complete security review and external testing
- [ ] Confirm application licensing and third-party redistribution rights
- [ ] Validate supported hardware and Studio CUDA workflows
- [ ] Produce signed Windows installer and verified update mechanism
- [ ] Public release and download channel

NeuralForge is intended to be free to use, without paid tiers or account activation. It is currently an internal Phase 05 candidate, not a generally available release. Public installer downloads are not yet available.

## Launch preparation

[Launch workspace](docs/launch/README.md) · [Contributing](CONTRIBUTING.md) · [Security policy](SECURITY.md)

## Feedback

Authorized repository users can report reproducible bugs, request architecture examples, or suggest usability improvements through [GitHub Issues](https://github.com/Ryuuzeki/neural-forge/issues). Include the environment, expected behavior and a minimal example where possible. Do not attach sensitive datasets or credentials.

## License and distribution

Application licensing and third-party redistribution rights remain under review. See the [license inventory](docs/phase-05/LICENSE_INVENTORY.md). Free-to-use intent is not an open-source license or permission to redistribute.

---

<div align="center">

**Build. Validate. Train. Understand.**

NEURALFORGE · Local-first neural network engineering

</div>
