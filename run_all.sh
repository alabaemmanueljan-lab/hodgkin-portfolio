#!/usr/bin/env bash
# Reproduce every figure and the numbers quoted in the README.
set -e
python -m pytest -q
for s in scripts/0*.py; do echo "== $s"; python "$s"; done
