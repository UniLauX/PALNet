#!/usr/bin/env bash
# Evaluate the released weights on the NYUCAD test set and compare with the paper.
# DATA_DIR: folder filled by docker/fetch_data.py; OUT_DIR: predictions and log.
# DEVICE:   auto (default), cpu or gpu, see docker/device.py.
# EVERY:    27 takes only every 27th image (25 of 654); default 1, all images.
set -euo pipefail
cd "$(dirname "$0")/.."
data="${DATA_DIR:-/data}"
out="${OUT_DIR:-$(mktemp -d)}"
every="${EVERY:-1}"
export EVERY="$every"
mkdir -p "$out/predictions"
if [ -n "$(ls -A "$out/predictions")" ]; then
  echo "[demo] $out/predictions is not empty"; exit 1
fi
test_dir="$data/NYUCADtest"
if [ "$every" -gt 1 ]; then
  test_dir="$(mktemp -d)"
  number=0
  for file in "$data"/NYUCADtest/*.bin; do
    if [ $((number % every)) -eq 0 ]; then
      ln -s "${file%.bin}".{bin,png,npz} "$test_dir/"
    fi
    number=$((number + 1))
  done
fi
python docker/run_and_save.py "$out/predictions" \
  --data_test="$test_dir" --batch_size=1 --workers="${WORKERS:-4}" \
  --resume="$data/PALNet_weights.pth.tar" 2>&1 | tee "$out/test_output.txt"
python docker/evaluate.py "$test_dir" "$out/predictions" "$out/test_output.txt"
