#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python paper_sharing/export_results.py
