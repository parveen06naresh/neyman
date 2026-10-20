#!/usr/bin/env bash
# Download the public labeled datasets used by the benchmark (about 60 MB, into data/raw).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
cd data/raw
clone() {  # repo commit
  local name=${1##*/}
  if [ ! -d "$name" ]; then
    git clone -q --depth 50 "https://github.com/$1" "$name"
  fi
  (cd "$name" && git checkout -q "$2" 2>/dev/null || true)
  echo "$1 @ $(cd "$name" && git rev-parse --short HEAD)"
}
clone Astarojth/AgentAuditor-ASSEBench "${ASSEBENCH_REV:-HEAD}"
clone Lordog/R-Judge "${RJUDGE_REV:-HEAD}"
