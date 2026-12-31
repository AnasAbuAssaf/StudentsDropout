#!/bin/bash
set -e

echo "=== Step 1: Validate data ==="
python3 src/validate.py

echo "=== Step 2: Split data ==="
python3 src/split.py

echo "=== Step 3: Build point-in-time features ==="
python3 src/features.py

echo "=== Step 4: Audit labels ==="
python3 src/label_audit.py

echo "=== Step 5: Optimize hyperparameters ==="
python3 src/tune.py

echo "=== Step 6: Train optimized model ==="
python3 src/train.py

echo "=== Step 7: Evaluate model ==="
python3 src/evaluate.py

echo "=== Pipeline completed successfully ==="
