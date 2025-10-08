#!/bin/bash

set -euo pipefail

# -----------------------------------------------------------------------------
# Minimal deploy: provision Lambda GPU → run eval → fetch results → terminate
# Requirements: ssh, rsync, curl, jq
# Usage:
#   export LAMBDA_API_KEY=...
#   ./deploy_lambda.sh -- --n-samples 100 --temperature 0.0
# -----------------------------------------------------------------------------

INFO='\033[0;32m'
WARN='\033[1;33m'
NC='\033[0m'
info() { echo -e "${INFO}[INFO]${NC} $1"; }
warn() { echo -e "${WARN}[WARN]${NC} $1"; }

# Defaults
LAMBDA_API_KEY="${LAMBDA_API_KEY:-}"
LAMBDA_GPU_TYPE="${LAMBDA_GPU_TYPE:-h100_80gb}"
LAMBDA_REGION="${LAMBDA_REGION:-us-west-2}"
LAMBDA_DISK_SIZE="${LAMBDA_DISK_SIZE:-100}"
LAMBDA_USER="${LAMBDA_USER:-ubuntu}"
LAMBDA_PORT="${LAMBDA_PORT:-22}"
REMOTE_DIR="${REMOTE_DIR:-~/cat-experiments/cat-experiments}"
TIMEOUT="${PROVISION_TIMEOUT_SECONDS:-900}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"

usage() {
  cat <<EOF
Usage: $0 [--gpu TYPE] [--region REGION] [--disk GB] [--remote-dir DIR] [--provision-timeout SEC] [--] <run-args>

Examples:
  export LAMBDA_API_KEY=...
  $0 -- --n-samples 100 --temperature 0.0
EOF
}

# Parse flags until -- then pass the rest to RUN_ARGS
RUN_ARGS=()
PARSE=true
while (($#)); do
  if $PARSE; then
    case "$1" in
      --gpu) LAMBDA_GPU_TYPE="$2"; shift 2;;
      --region) LAMBDA_REGION="$2"; shift 2;;
      --disk) LAMBDA_DISK_SIZE="$2"; shift 2;;
      --remote-dir) REMOTE_DIR="$2"; shift 2;;
      --provision-timeout) TIMEOUT="$2"; shift 2;;
      --help|-h) usage; exit 0;;
      --) PARSE=false; shift;;
      *) break;;
    esac
  else
    RUN_ARGS+=("$1"); shift
  fi
done

if [[ -z "$LAMBDA_API_KEY" ]]; then
  warn "LAMBDA_API_KEY is required"
  usage
  exit 1
fi

need_tools() {
  for t in ssh rsync curl jq; do
    command -v "$t" >/dev/null 2>&1 || { warn "Missing: $t"; exit 1; }
  done
}

api() {
  local method="$1"; shift
  local path="$1"; shift
  local data="${1:-}"
  local url="https://cloud.lambdalabs.com/api/v1${path}"
  if [[ -n "$data" ]]; then
    curl -sS -X "$method" "$url" -H "Authorization: Bearer ${LAMBDA_API_KEY}" -H "Content-Type: application/json" -d "$data"
  else
    curl -sS -X "$method" "$url" -H "Authorization: Bearer ${LAMBDA_API_KEY}"
  fi
}

gen_key() {
  KEY_DIR=$(mktemp -d)
  KEY_PATH="$KEY_DIR/id_ed25519"
  ssh-keygen -t ed25519 -N "" -f "$KEY_PATH" >/dev/null 2>&1
  KEY_NAME="cat-math500-$(date +%Y%m%d-%H%M%S)"
  PUB=$(cat "$KEY_PATH.pub")
  api POST "/ssh_keys" "$(jq -n --arg name "$KEY_NAME" --arg key "$PUB" '{name:$name, public_key:$key}')" >/dev/null
}

cleanup_key() {
  local id
  id=$(api GET "/ssh_keys" | jq -r --arg n "$KEY_NAME" '.data[] | select(.name==$n) | .id' | head -n1)
  [[ -n "$id" && "$id" != "null" ]] && api DELETE "/ssh_keys/${id}" >/dev/null || true
  rm -rf "$KEY_DIR" || true
}

create_instance() {
  local payload
  payload=$(jq -n --arg name "math500-$(date +%s)" --arg region "$LAMBDA_REGION" --arg type "$LAMBDA_GPU_TYPE" --arg key "$KEY_NAME" --argjson disk "$LAMBDA_DISK_SIZE" '{instance_name:$name, region:$region, instance_type:$type, ssh_key_names:[$key], disk_size_gb:$disk}')
  local resp
  resp=$(api POST "/instances" "$payload")
  echo "$resp" | jq -r '.data.instance_id'
}

instance_ip() { api GET "/instances/$1" | jq -r '.data.ip'; }
instance_state() { api GET "/instances/$1" | jq -r '.data.state'; }
delete_instance() { api DELETE "/instances/$1" >/dev/null || true; }

wait_ready() {
  local id="$1"; local deadline=$(( $(date +%s) + TIMEOUT ))
  local ip=""
  info "Waiting for instance..."
  while (( $(date +%s) < deadline )); do
    [[ "$(instance_state "$id")" == "running" ]] || { sleep 5; continue; }
    ip="$(instance_ip "$id")"; [[ -n "$ip" && "$ip" != "null" ]] && break
    sleep 5
  done
  [[ -n "$ip" && "$ip" != "null" ]] || { warn "Timeout waiting for IP"; exit 1; }
  info "Waiting for SSH on $ip..."
  while (( $(date +%s) < deadline )); do
    if ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=5 -i "$KEY_PATH" -p "$LAMBDA_PORT" "$LAMBDA_USER@$ip" 'echo ok' 2>/dev/null; then
      echo "$ip"; return 0
    fi
    sleep 5
  done
  warn "Timeout waiting for SSH"; exit 1
}

sync_project() {
  rsync -az --delete --info=progress2 \
    -e "ssh -p ${LAMBDA_PORT} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -i ${KEY_PATH}" \
    --exclude '.git/' --exclude '__pycache__/' --exclude '.DS_Store' --exclude 'models/' \
    "${PROJECT_DIR}/" "${LAMBDA_USER}@${HOST}:${REMOTE_DIR}/"
}

remote() {
  ssh -p "$LAMBDA_PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -i "$KEY_PATH" "$LAMBDA_USER@$HOST" "bash -lc 'mkdir -p ${REMOTE_DIR} && cd ${REMOTE_DIR} && $*'"
}

fetch_results() {
  mkdir -p "${PROJECT_DIR}/results"
  rsync -az --info=progress2 -e "ssh -p ${LAMBDA_PORT} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -i ${KEY_PATH}" \
    "${LAMBDA_USER}@${HOST}:${REMOTE_DIR}/results/" "${PROJECT_DIR}/results/" || true
}

main() {
  need_tools
  gen_key
  instance_id="$(create_instance)"
  trap 'delete_instance "$instance_id"; cleanup_key' EXIT
  HOST="$(wait_ready "$instance_id")"
  info "Host ready: $HOST"
  sync_project
  remote "chmod +x setup_math500.sh && ./setup_math500.sh install"
  if ((${#RUN_ARGS[@]})); then
    remote "./setup_math500.sh run ${RUN_ARGS[*]}"
  else
    remote "./setup_math500.sh run"
  fi
  fetch_results
  info "Done."
}

main "$@"


