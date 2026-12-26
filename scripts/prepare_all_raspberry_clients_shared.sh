#!/usr/bin/env bash
# Prepare edge client bundles for client_2, client_4 and client_6 in shared client holdout.
# Usage:
#   ./scripts/prepare_all_raspberry_clients_shared.sh [--seed 42] [--records 128]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    if [[ -d "${ROOT}/venv" ]]; then
        PYTHON="${ROOT}/venv/bin/python"
    elif [[ -d "/home/rvrenata/repo/federatedLearning/venv" ]]; then
        PYTHON="/home/rvrenata/repo/federatedLearning/venv/bin/python"
    else
        PYTHON="$(which python3)"
    fi
else
    PYTHON="${VIRTUAL_ENV}/bin/python"
fi

SEED=42
RECORDS=128
while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed)    SEED="$2";    shift 2 ;;
        --records) RECORDS="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

CLIENTS=("client_2" "client_4" "client_6")
SCENARIOS=("quantity_skew" "iid")
DATA_CONFIG="configs/data_sensors_client_holdout_shared.yaml"

for SCENARIO in "${SCENARIOS[@]}"; do
    for CLIENT in "${CLIENTS[@]}"; do
        OUTPUT_DIR="results/raspberry_flower_client_shared/${SCENARIO}/${CLIENT}"
        echo "[prepare] shared scenario=${SCENARIO} client=${CLIENT} seed=${SEED} records=${RECORDS}"
        "${PYTHON}" scripts/prepare_flower_raspberry_client.py \
            --scenario "${SCENARIO}" \
            --client "${CLIENT}" \
            --seed "${SEED}" \
            --records "${RECORDS}" \
            --data-config "${DATA_CONFIG}" \
            --output-dir "${OUTPUT_DIR}"
        echo "[done] ${OUTPUT_DIR}"
    done
done

echo ""
echo "=== All shared client holdout bundles are ready ==="
echo "Bundles located at: results/raspberry_flower_client_shared/<scenario>/<client>/"
echo ""
echo "To copy to Raspberry Pi (example for client_2 on quantity_skew):"
echo "  scp -r results/raspberry_flower_client_shared/quantity_skew/client_2 pi@<pi-ip>:~/fl_bundle/"
