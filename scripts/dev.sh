#!/usr/bin/env bash
# Local development: Postgres in Docker, API and web on the host with hot reload.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ -f .env ] || cp .env.example .env
docker compose up -d db
( cd backend && alembic upgrade head && uvicorn app.main:app --reload --port 8000 ) &
( cd frontend && npm install && npm run dev ) &
wait
