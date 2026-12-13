#!/bin/bash
set -e
cd "$(dirname "$0")"
cd ..
exec node_b/.venv/bin/python -u -m node_b.main "$@"
