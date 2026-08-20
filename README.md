# GradWire

GradWire is a fairness-aware graph adaptation framework that learns adaptive edge weights during GNN training.

The repository contains two independent implementations:

- `GradWire_soft` — continuous edge-weight adaptation
- `GradWire_hard` — discrete graph rewiring variant

Experiments use GCN, GraphSAGE, and APPNP on three benchmark fairness datasets.

## Requirements

Python dependencies are listed in `requirements.txt`.

## Installation

Create a Python virtual environment and install the required packages:

```bash
pip install -r requirements.txt## Running

Experiments can be run using:

```bash
cd GradWire_soft
python main.py --dataset bail --model appnp --algo soft --loss DFL --lr_ce 0.01 --gamma_ce 0.99 --lr_fair 1e-05 --gamma_fair 0.96 --hidden 64 --dropout 0.25 --lambda_fair 3.0 --n2p 2 --epochs 500 --K 1 --alpha 0.7 --runs 5
```

For the hard version, enter the GradWire_hard directory and use its main.py with the appropriate experiment parameters.