#!/bin/zsh
# Import the reused inputs (trained detectors, pilot fine-tuned models, dense-expert ablation runs, fitted twin)
# from the earlier working repository into results/, link its data/ folder, and record every model file's
# SHA-256 in results/INPUTS_SHA256.txt. Safe to re-run: files are copied again and the record rewritten.
#
#   zsh scripts/import_inputs.sh <path to the earlier repository that contains results_rerun/ and data/>
set -euo pipefail
OLD=${1:?usage: zsh scripts/import_inputs.sh <earlier repository>}
NEW=${0:A:h:h}
SRC=$OLD/results_rerun
if [[ ! -d "$SRC/main" ]]; then
  echo "[IMPORT_INPUTS] $SRC/main not found: the trained models can't be imported. Pass the folder that" \
       "contains results_rerun/ (the earlier working repository on this machine)." >&2
  exit 1
fi
mkdir -p "$NEW"/results/{main,robustness_pilot,ablation,twin}

copy() {   # copy(dest, sources...) skipping empty globs
  local dest="$1"; shift
  if (( $# )); then cp -Rp "$@" "$dest/"; fi
  echo "[IMPORT_INPUTS] $(( $# )) item(s) -> ${dest#$NEW/}"
}
copy "$NEW/results/main" "$SRC"/main/{trace_moe,bilstm_dnn,transformer,tfsage_lite}_official_T16_seed4[2-6]{,__v*}(N)
copy "$NEW/results/robustness_pilot" "$SRC"/robustness/{trace_moe,bilstm_dnn,transformer,tfsage_lite}_official_T16_seed4[2-6]{,__v*}(N)
copy "$NEW/results/ablation" "$SRC"/ablation/trace_moe_official_T16_{full,dense_expert}_seed4[2-6]{,__v*}(N)
copy "$NEW/results/twin" "$SRC"/twin/twin_model.pkl(N)
# per-device detector without twin input, renamed to this repository's tag "device"
for d in "$SRC"/twin/trace_moe_official_T16_V0_seed4[2-6](N); do
  dest="$NEW/results/twin/${${d:t}/_V0_/_device_}"
  rm -rf "$dest" && cp -Rp "$d" "$dest"
  echo "[IMPORT_INPUTS] ${d:t} -> results/twin/${dest:t}"
done

if [[ ! -e "$NEW/data" ]]; then
  ln -s "$OLD/data" "$NEW/data"
  echo "[IMPORT_INPUTS] data -> $OLD/data"
fi
if [[ ! -f "$NEW/data/processed/ciciomt2024.parquet" ]]; then
  echo "[IMPORT_INPUTS] $NEW/data/processed/ciciomt2024.parquet not found: data/ exists but is not the earlier" \
       "repository's data, so every step would fail to load the dataset. Fix: move data/ aside and re-run this" \
       "script, which links data -> $OLD/data." >&2
  exit 1
fi
cd "$NEW"
find results/main results/robustness_pilot results/ablation results/twin -type f \( -name '*.pt' -o -name '*.pkl' \) \
  | sort | while read -r f; do shasum -a 256 "$f"; done > results/INPUTS_SHA256.txt
echo "[IMPORT_INPUTS] $(wc -l < results/INPUTS_SHA256.txt | tr -d ' ') model files recorded in results/INPUTS_SHA256.txt"
