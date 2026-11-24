# OSU-Mem: Overlapping Semantic Unit Memory

## Installation

### Requirements

- Python ≥ 3.9
- [NumPy](https://numpy.org/) ≥ 1.20 (required)
- [Matplotlib](https://matplotlib.org/) ≥ 3.5 (optional, for plot generation)

### Option 1: pip (recommended)

```bash
git clone <repository-url>
cd OSU-Mem

# Core dependencies only
pip install -e .

# With plot generation support
pip install -e ".[plots]"
```

### Option 2: conda

```bash
conda create -n osumem python=3.10 numpy matplotlib -y
conda activate osumem
pip install -e .
```

### Option 3: minimal install

```bash
pip install numpy>=1.20
# optionally: pip install matplotlib>=3.5
```

No GPU, external API keys, or pre-downloaded datasets are required. The synthetic benchmark is generated on the fly.

---

## Quick Start

Run the full experiment pipeline (benchmark generation → invariant tests → evaluation → tables → significance tests → plots):

```bash
python OSU-Mem.py
```

### Command-line options

| Flag | Default | Description |
|------|---------|-------------|
| `--seed` | `42` | Random seed for benchmark generation and NumPy |
| `--num-episodes` | `200` | Number of synthetic episodes to generate |
| `--output` | `osu_results.json` | Path for serialized results JSON |

Example with custom settings:

```bash
python OSU-Mem.py --seed 123 --num-episodes 100 --output my_results.json
```

A full run with default settings takes a few minutes on a modern CPU.

---

## Project structure

```
OSU-Mem/
├── OSU-Mem.py   # Full pipeline: benchmark, methods, evaluation, plots
├── pyproject.toml         # Package metadata and dependencies
└── README.md              # This file
```

---

## License

See repository license file for terms of use.
