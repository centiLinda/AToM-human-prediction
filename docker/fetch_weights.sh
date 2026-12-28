#!/bin/bash
# Public pretrained weights of the two neural baselines (43 MB), for inference only.
#   docker/fetch_weights.sh <folder>
set -euo pipefail
out=${1:?usage: fetch_weights.sh <folder>}
mkdir -p "$out"
# Trajectron++ (branch eccv2020), ETH model with dynamics; its config equals the config.json bundled by the AToM authors
# apart from the batch size.
curl -fL -C - -o "$out/model_registrar-100.pt" \
  https://raw.githubusercontent.com/StanfordASL/Trajectron-plus-plus/eccv2020/experiments/pedestrians/models/eth_attention_radius_3/model_registrar-100.pt
# MemoNet, training/training_trajectory/model_encdec_trajectory from the Google Drive folder linked in its README.
curl -fL -o "$out/model_encdec_trajectory" \
  "https://drive.usercontent.google.com/download?id=1hMjxFVZ63JHcPKkavvHJB45pU2DrYF9E&export=download&confirm=t"
(cd "$out" && sha256sum -c - <<'SUMS'
157f56c98e721e888bdbee82000e93ed536af3820193d9c7b5b3ca669938d9e9  model_registrar-100.pt
372c5838495362bd73edc8da16e597750383d3d95428107e3c4a565eed499d42  model_encdec_trajectory
SUMS
)
