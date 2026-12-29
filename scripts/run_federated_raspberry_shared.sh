#!/usr/bin/env bash
# Run Flower SuperLink and 5 local simulated clients for shared client holdout,
# waiting for the physical Raspberry Pi edge client to connect.
#
# Usage:
#   SUPERLINK_HOST=<host-lan-ip> EDGE_CLIENT_ID=client_2 ./scripts/run_federated_raspberry_shared.sh [scenario] [method] [mu] [seed]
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
export PATH="$(dirname "${PYTHON}"):${PATH}"

for command in flower-superlink flower-supernode flwr; do
    if ! command -v "${command}" >/dev/null 2>&1; then
        echo "Required Flower command '${command}' is not available in ${PYTHON}'s environment." >&2
        exit 2
    fi
done

SCENARIO="${1:-quantity_skew}"
METHOD="${2:-fedavg}"
MU="${3:-0.0}"
SEED="${4:-42}"
EDGE_CLIENT_ID="${EDGE_CLIENT_ID:-${CLIENT_ID:-client_2}}"
SUPERLINK_HOST="${SUPERLINK_HOST:?Set SUPERLINK_HOST to this machine private LAN IPv4 address (e.g. 192.168.1.X).}"
FLEET_PORT="${FLOWER_FLEET_PORT:-8000}"
MAX_ROUNDS="${MAX_ROUNDS:-200}"
MODEL_CONFIG="${MODEL_CONFIG:-configs/model.yaml}"
DATA_CONFIG="configs/data_sensors_client_holdout_shared.yaml"
EXPERIMENTS_CONFIG="configs/experiments_sensors_client_holdout_shared.yaml"

case "${METHOD}" in
    fedavg)
        MU="0.0"
        METHOD_DIR="fedavg_normal_only"
        ;;
    fedprox)
        MU="${MU:-0.01}"
        METHOD_DIR="fedprox_mu_${MU}_normal_only"
        ;;
    *)
        echo "Unknown method '${METHOD}'. Must be fedavg or fedprox." >&2
        exit 2
        ;;
esac

RUN_DIR="results/runs/sensors_only_client_holdout_shared_raspberry_${EDGE_CLIENT_ID}/${SCENARIO}/${METHOD_DIR}/seed_${SEED}"
CLIENT_BUNDLE="results/raspberry_flower_client_shared/${SCENARIO}/${EDGE_CLIENT_ID}"

if [[ ! -f "${CLIENT_BUNDLE}/edge_client_data.npz" ]]; then
    echo "Missing client bundle: ${CLIENT_BUNDLE}/edge_client_data.npz" >&2
    echo "Run: ./scripts/prepare_all_raspberry_clients_shared.sh" >&2
    exit 1
fi

if [[ -f "${RUN_DIR}/summary.json" ]]; then
    echo "Run output already exists: ${RUN_DIR}" >&2
    echo "Archive or remove it before running again." >&2
    exit 1
fi

mkdir -p "${RUN_DIR}"
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export FLWR_HOME="${ROOT}/.flwr_raspberry_shared_${SCENARIO}"
LOG_DIR="${ROOT}/results/logs/raspberry_shared_${SCENARIO}"
mkdir -p "${FLWR_HOME}" "${LOG_DIR}"

cat > "${FLWR_HOME}/config.toml" <<EOF
[superlink]
default = "local-deployment"

[superlink.local-deployment]
address = "${SUPERLINK_HOST}:${FLEET_PORT}"
insecure = true
EOF

LOG_FILE="${LOG_DIR}/${EDGE_CLIENT_ID}_${METHOD_DIR}_seed_${SEED}_$(date +%Y%m%d_%H%M%S).log"
PIDS=()
cleanup() {
    local exit_status=$?
    trap - EXIT
    for pid in "${PIDS[@]}"; do
        kill "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    return "${exit_status}"
}
trap cleanup EXIT

echo "Starting Flower SuperLink on ${SUPERLINK_HOST}:${FLEET_PORT}..."
flower-superlink \
    --insecure \
    --disable-runtime-dependency-installation \
    --host "0.0.0.0" \
    --port "${FLEET_PORT}" \
    > "${LOG_FILE}.superlink" 2>&1 &
PIDS+=($!)
sleep 2
if ! kill -0 "${PIDS[0]}" 2>/dev/null; then
    echo "Flower SuperLink failed to start; inspect ${LOG_FILE}.superlink" >&2
    exit 1
fi

LOCAL_CLIENTS=(client_1 client_2 client_3 client_4 client_5 client_6)
PORT=9101
for client_id in "${LOCAL_CLIENTS[@]}"; do
    if [[ "${client_id}" == "${EDGE_CLIENT_ID}" ]]; then
        echo "Skipping ${client_id} locally (assigned to physical Raspberry Pi)."
        continue
    fi
    echo "Starting local SuperNode for ${client_id} on port ${PORT}..."
    flower-supernode --insecure \
        --superlink "127.0.0.1:${FLEET_PORT}" \
        --host "127.0.0.1" \
        --port "${PORT}" \
        --node-config "client-id='${client_id}' project-root='${ROOT}'" \
        > "${LOG_FILE}.${client_id}" 2>&1 &
    PIDS+=($!)
    PORT=$((PORT + 1))
done

sleep 3
for pid in "${PIDS[@]}"; do
    if ! kill -0 "${pid}" 2>/dev/null; then
        echo "A Flower process failed to start; inspect ${LOG_FILE}.*" >&2
        exit 1
    fi
done
echo "SuperLink is listening on ${SUPERLINK_HOST}:${FLEET_PORT}."
echo "5 simulated clients running on host. Connect the Raspberry Pi with:"
echo "  CLIENT_ID=${EDGE_CLIENT_ID} ./run_raspberry_flower_client.sh ${SUPERLINK_HOST} ~/fl_bundle/${EDGE_CLIENT_ID}"
echo ""

run_config_parts=(
    "project-root='${ROOT}'"
    "scenario='${SCENARIO}'"
    "method='${METHOD}'"
    "proximal-mu=${MU}"
    "seed=${SEED}"
    "normal-only-real=true"
    "edge-client-id='${EDGE_CLIENT_ID}'"
    "max-rounds=${MAX_ROUNDS}"
    "model-config='${MODEL_CONFIG}'"
    "data-config='${DATA_CONFIG}'"
    "experiments-config='${EXPERIMENTS_CONFIG}'"
    "runs-dir='results/runs/sensors_only_client_holdout_shared_raspberry_${EDGE_CLIENT_ID}'"
)
printf -v run_config '%s ' "${run_config_parts[@]}"
flwr run . local-deployment --stream --run-config "${run_config}" 2>&1 | tee "${LOG_FILE}"

if [[ ! -f "${RUN_DIR}/summary.json" ]]; then
    echo "Flower exited without a completed run summary. Inspect ${LOG_FILE} and ${LOG_FILE}.*." >&2
    exit 1
fi
echo "Run finished: ${RUN_DIR}"
