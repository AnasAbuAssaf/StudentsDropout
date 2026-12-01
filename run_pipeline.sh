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

echo "=== Step 5: Train model ==="
python3 src/train.py

echo "=== Pipeline completed successfully ==="
