#!/usr/bin/env bash
# Linux counterpart of run.cmd: the embed server on http://localhost:8100.
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "Virtual environment not found. Run setup first:"
  echo "  python -m venv .venv"
  echo "  .venv/bin/pip install -e ."
  exit 1
fi

echo "Starting embed server on http://localhost:8100"
exec .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8100
