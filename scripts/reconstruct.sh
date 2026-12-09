#!/bin/bash
# 3D structure from a SMILES with the final model. Usage: scripts/reconstruct.sh "<SMILES>" out.xyz [--planarity]
uv run python -m src.reconstruction.pipeline --smiles "$1" --out "$2" \
    --checkpoint runs/graphchem3d/checkpoints/best_model.pt "${@:3}"
