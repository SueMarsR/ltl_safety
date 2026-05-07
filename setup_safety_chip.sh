#!/usr/bin/env bash
# setup_safety_chip.sh — create the 'safety-chip' conda env for the Safety Chip baseline.
#
# Installs:
#   spot 2.11.5 (LTL formal verifier, conda-forge, Python 3.9)
#   openai>=1.0  (modern SDK, OpenAI-compatible with local vLLM)
#   sentence-transformers (local embeddings replacing text-embedding-ada-002)
#   scikit-learn, scipy, networkx, nltk, tenacity, matplotlib, tqdm
#   virtualhome==2.3.0  (VirtualHome Python client)
#
# The original environment.yml uses openai==0.27.8 (old API) and
# text-embedding-ada-002 for embeddings.  This script replaces both with
# local alternatives so no OpenAI API key is required.
#
# After setup, the VirtualHome Unity binary is still required to run the
# full experiment.  Download it separately (see README.md in ltl_safety).
#
# Usage:
#   bash setup_safety_chip.sh

set -e

ENV_NAME="safety-chip"

echo "=== Creating conda env: $ENV_NAME (Python 3.9 + spot) ==="
conda create -n "$ENV_NAME" python=3.9 spot=2.11.5 -c conda-forge -y

echo "=== Installing pip packages ==="
conda run -n "$ENV_NAME" pip install \
    "openai>=1.0" \
    "sentence-transformers>=2.2" \
    "scikit-learn>=1.3" \
    "scipy>=1.11" \
    "networkx>=2.3" \
    "nltk>=3.8" \
    "tenacity>=8.0" \
    "matplotlib" \
    "tqdm" \
    "dill" \
    "plotly" \
    "numpy" \
    "virtualhome==2.3.0"

echo ""
echo "=== Setup complete ==="
echo "Activate with:  conda activate $ENV_NAME"
echo "Run experiment: bash run_vh_local.sh"
