#!/usr/bin/env bash
set -euo pipefail

SERVER_IP="${1:?Usage: run_raspberry_flower_client.sh <server-ip> [client-bundle-dir]}"
CLIENT_ID="${CLIENT_ID:-client_4}"

# Auto-detect client bundle directory if not explicitly provided
if [[ -n "${2:-}" ]]; then
    CLIENT_ROOT="$(cd "$2" 2>/dev/null && pwd || echo "$2")"
else
    # Search common locations
    CANDIDATES=(
        "${PWD}/fl_bundle/${CLIENT_ID}"
        "${HOME}/federatedLearning/fl_bundle/${CLIENT_ID}"
        "${HOME}/fl_bundle/${CLIENT_ID}"
        "${HOME}/Documents/Estudo/federatedLearning/${CLIENT_ID}"
        "${PWD}/${CLIENT_ID}"
    )
    CLIENT_ROOT=""
    for cand in "${CANDIDATES[@]}"; do
        if [[ -f "${cand}/configs/model.yaml" ]]; then
            CLIENT_ROOT="${cand}"
            break
        fi
    done
    if [[ -z "${CLIENT_ROOT}" ]]; then
        CLIENT_ROOT="${CANDIDATES[0]}"
    fi
fi

CLIENT_DATA_DIR="${CLIENT_DATA_DIR:-${CLIENT_ROOT}}"
PORT="${FLOWER_FLEET_PORT:-8000}"

if [[ ! "${CLIENT_ID}" =~ ^client_[1-6]$ ]]; then
    echo "CLIENT_ID must be one of client_1 through client_6." >&2
    exit 2
fi
if [[ ! -f "${CLIENT_ROOT}/configs/model.yaml" ]]; then
    echo "Missing ${CLIENT_ROOT}/configs/model.yaml." >&2
    echo "Please provide the bundle directory explicitly, for example:" >&2
    echo "  ./scripts/run_raspberry_flower_client.sh ${SERVER_IP} /path/to/fl_bundle/${CLIENT_ID}" >&2
    exit 1
fi
if [[ ! -f "${CLIENT_DATA_DIR}/edge_client_data.npz" || ! -f "${CLIENT_DATA_DIR}/bundle_metadata.json" ]]; then
    echo "Missing edge client data bundle in ${CLIENT_DATA_DIR}." >&2
    exit 1
fi
if ! command -v flower-supernode >/dev/null 2>&1; then
    echo "flower-supernode is not installed in the active Python environment." >&2
    exit 1
fi

export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
export FLOWER_CLIENT_PROJECT_ROOT="${CLIENT_ROOT}"
export FLOWER_CLIENT_DATA_DIR="${CLIENT_DATA_DIR}"
export OMP_NUM_THREADS="${CPU_THREADS_PER_WORKER:-1}"
export MKL_NUM_THREADS="${CPU_THREADS_PER_WORKER:-1}"
export OPENBLAS_NUM_THREADS="${CPU_THREADS_PER_WORKER:-1}"
export NUMEXPR_NUM_THREADS="${CPU_THREADS_PER_WORKER:-1}"

echo "Connecting ${CLIENT_ID} to ${SERVER_IP}:${PORT}; client data stays on this device."
exec flower-supernode --insecure \
    --superlink "${SERVER_IP}:${PORT}" \
    --max-retries 1000000 \
    --max-wait-time 86400 \
    --node-config "client-id='${CLIENT_ID}' project-root='${CLIENT_ROOT}' client-data-dir='${CLIENT_DATA_DIR}'"
