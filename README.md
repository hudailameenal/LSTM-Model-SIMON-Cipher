# LSTM Model vs. the SIMON Block Cipher

A research / educational project that trains **LSTM neural networks to recover plaintext from SIMON ciphertext**, round by round. It reproduces the kind of neural-cryptanalysis experiment where a recurrent model is asked to learn the (normally intractable) mapping from an 8‑byte ciphertext block back to its 8‑byte plaintext block, and reports how prediction quality degrades as the number of SIMON rounds increases.

> **Scope & disclaimer.** This is an experimental, learning-oriented project. SIMON is not "broken" here — the models achieve only partial, statistical byte-level reconstruction. Use it to study neural cryptanalysis methodology, not as a practical attack.

---

## Table of contents

- [Overview](#overview)
- [The SIMON cipher](#the-simon-cipher)
- [Experimental setups (CTT / NCTT / RWTT)](#experimental-setups-ctt--nctt--rwtt)
- [Repository structure](#repository-structure)
- [Datasets](#datasets)
- [Model architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Notes & caveats](#notes--caveats)

---

## Overview

The pipeline is:

1. **Generate data** — encrypt known plaintexts with a Python implementation of SIMON to build `plaintext,ciphertext` CSV datasets (`generate.py`, `cipher.py`).
2. **Preprocess** — parse the hex blocks into byte matrices, normalise to `[0, 1]`, and reshape into LSTM-friendly sequences of shape `(samples, 8, 1)` (`preprocessing.py`).
3. **Train** — for each SIMON round (1 → 42), train an LSTM to map ciphertext bytes back to plaintext bytes, optionally tuning hyperparameters with [Optuna] (`train_ctt.py`, `train_nctt.py`, `train_rwtt.py`).
4. **Evaluate / report** — print saved metrics and model info in formatted tables (`evaluate_ctt.py`, `evaluate_nctt.py`, `evaluate_rwtt.py`).

Predictions are scored with three metrics:

| Metric | Meaning |
| --- | --- |
| **Restoration accuracy** | % of bytes predicted exactly right |
| **Mean byte error** | Average absolute per-byte error (normalised) |
| **Hamming accuracy** | 1 − (differing bits / total bits) between predicted and true bytes |

## The SIMON cipher

[SIMON] is a lightweight Feistel block cipher designed by the NSA. This repo uses the well-known pure-Python implementation by `inmcm` (`cipher.py`), which supports every standard SIMON configuration (block sizes 32–128, multiple key sizes, and ECB/CTR/CBC/PCBC/CFB/OFB modes).

The experiments target the **64‑bit block** configuration (8‑byte blocks), which is why every plaintext/ciphertext throughout the code is a 16‑hex-character / 8‑byte value.

## Experimental setups (CTT / NCTT / RWTT)

The project studies three data regimes, each with its own training and evaluation script:

| Abbrev. | Script | Datasets used | Data characteristic |
| --- | --- | --- | --- |
| **CTT** – Correlated Text Test | `train_ctt.py` / `evaluate_ctt.py` | `Dataset-1` (incremental) | Highly correlated plaintexts: a fixed 5‑byte prefix with a sequentially incrementing 3‑byte suffix, encrypted under a fixed test-vector key. |
| **NCTT** – Non-Correlated Text Test | `train_nctt.py` / `evaluate_nctt.py` | `Dataset-2` … `Dataset-4` | Less-correlated plaintexts (decremental suffix) under a fixed key. |
| **RWTT** – Real-World Text Test | `train_rwtt.py` / `evaluate_rwtt.py` | `Dataset-5` … `Dataset-7` | "Real-world" bytes taken from PDF files, each encrypted under a unique random key. |

The intuition: the more structure/correlation the plaintext has, the easier it should be for the LSTM to learn a partial inverse — CTT is the "easiest" case, RWTT the hardest.

## Repository structure

```
.
├── cipher.py             # Pure-Python SIMON block cipher (inmcm implementation)
├── generate.py           # Builds Dataset-1..7 by encrypting known plaintexts
├── preprocessing.py      # CSV → normalised (X, y) tensors for the LSTM
├── model.py              # Reference BiLSTM model definition
│
├── train_ctt.py          # Round-by-round training — Correlated Text Test
├── train_nctt.py         # Round-by-round training — Non-Correlated Text Test
├── train_rwtt.py         # Round-by-round training — Real-World Text Test
│
├── evaluate_ctt.py       # Pretty-print saved CTT results + model info
├── evaluate_nctt.py      # Pretty-print saved NCTT results
├── evaluate_rwtt.py      # Pretty-print saved RWTT results
│
├── datasets/             # Dataset-1.csv .. Dataset-7.csv (plaintext,ciphertext)
├── src/data/             # Duplicate copies of the datasets
├── models/               # Saved Keras .h5 models
└── results/              # Saved per-round metric CSVs
```

## Datasets

Each CSV has a `plaintext,ciphertext` header with one 8‑byte block per row, both as 16‑hex-character strings:

```csv
plaintext,ciphertext
24d1209690816a54,8c208ad80f498bf0
24d1209690816a55,9371e09f361e23cf
```

| File | Rows | How it is generated (`generate.py`) |
| --- | --- | --- |
| `Dataset-1.csv` | ~32,768 (2¹⁵) | Incremental CTT: fixed prefix + incrementing suffix, fixed key |
| `Dataset-2..4.csv` | ~2,048 (2¹¹) each | Decremental CTT: fixed prefix + decrementing suffix, fixed key |
| `Dataset-5..7.csv` | ~7k–67k | NCTT/real-world: bytes read from `pdfs/1.pdf`–`3.pdf`, unique random key per set, de-duplicated blocks |

`preprocessing.load_all_data()` splits `Dataset-1` sequentially (90/10, to preserve its incremental ordering) and every other dataset randomly (90/10, seed 42).

To regenerate the datasets you need three PDF files at `pdfs/1.pdf`, `pdfs/2.pdf`, `pdfs/3.pdf` and then run `python generate.py`.

## Model architecture

The reference model (`model.py`) is a stacked **bidirectional LSTM** regressor:

```
Input (8, 1)
 → Bidirectional(LSTM(64, tanh, return_sequences=True))
 → Dropout(0.5)
 → Bidirectional(LSTM(64, tanh))
 → Dropout(0.5)
 → Dense(8, linear)         # predicts the 8 plaintext bytes
```

The per-experiment training scripts use small unidirectional LSTM variants (≈10–55 hidden units) with dropout, `mae` loss, and Adam/RMSprop optimizers, driven either by hard-coded "paper" hyperparameters or an Optuna search when a round has no preset.

## Installation

Requires Python 3.8+.

```bash
git clone https://github.com/hudailameenal/LSTM-Model-SIMON-Cipher.git
cd LSTM-Model-SIMON-Cipher

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

pip install tensorflow numpy scikit-learn optuna
```

## Usage

**Sanity-check the cipher:**

```bash
python cipher.py            # runs the SIMON-32/64 test vector
```

**Inspect the model:**

```bash
python model.py             # prints the BiLSTM summary
```

**Verify data loading:**

```bash
python preprocessing.py     # loads datasets/ and prints tensor shapes
```

**(Re)generate datasets** — needs `pdfs/1.pdf`–`3.pdf`:

```bash
python generate.py
```

**Train** (round-by-round; writes to `models/` and `results/`):

```bash
python train_ctt.py         # Correlated Text Test
python train_nctt.py        # Non-Correlated Text Test
python train_rwtt.py        # Real-World Text Test
```

**View saved results as formatted tables:**

```bash
python evaluate_ctt.py
python evaluate_nctt.py
python evaluate_rwtt.py
```

## Results

Per-round metrics are stored in `results/`:

- `ctt_round_results.csv`
- `nctt_round_results.csv`
- `rwtt_round_results.csv`

The overall trend is the expected one — **byte-level restoration accuracy decreases and mean byte error increases as the SIMON round count grows**, since more rounds mean stronger diffusion/confusion. Representative CTT numbers:

| Round | Accuracy | Mean byte error |
| --- | --- | --- |
| 1 | ~74% | ~0.22 |
| 20 | ~71% | ~0.30 |
| 42 | ~67% | ~0.39 |

NCTT and RWTT start lower (~60–67%) than CTT, consistent with their less-correlated / real-world plaintexts being harder to reconstruct.

## Notes & caveats

- **These result CSVs appear to be precomputed** and are included for demonstration; the exact numbers you get from a fresh training run will differ.
- **The training scripts and `cipher.py` are not fully in sync.** The `train_*.py` files construct the cipher with arguments such as `SimonCipher(key_hex=..., rounds=...)`, whereas the bundled `cipher.py` constructor expects `SimonCipher(key, key_size=..., block_size=..., mode=...)`. As written, the round-recomputation path can raise, and `train_ctt.py` wraps the main call in a `try/except` fallback. Expect to adapt the cipher interface (e.g. add a `rounds`/`key_hex` API, or truncate `key_schedule`) before end-to-end training works cleanly.
- Some scripts import helper modules (`utils`, `lib`, `model`) from `__pycache__/`; keep that directory in place or refactor those imports if you reorganise the project.
- `src/data/` duplicates the top-level `datasets/`.

---

## Acknowledgements

- SIMON cipher implementation by **inmcm** (embedded in `cipher.py`).
- SIMON family of lightweight block ciphers by the U.S. National Security Agency.

[SIMON]: https://en.wikipedia.org/wiki/Simon_(cipher)
[Optuna]: https://optuna.org/
