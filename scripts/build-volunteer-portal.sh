#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORTAL="$ROOT/web/volunteer-portal"
if [[ ! -d "$PORTAL/node_modules" ]]; then (cd "$PORTAL" && npm ci); fi
(cd "$PORTAL" && VITE_MOCK_MODE=false npm run build)
mkdir -p "$ROOT/static/volunteer"
rsync -a --delete "$PORTAL/dist/" "$ROOT/static/volunteer/"
test -s "$ROOT/static/volunteer/index.html"
echo "Volunteer portal built into $ROOT/static/volunteer"
