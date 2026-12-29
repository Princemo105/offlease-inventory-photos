#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
HOOK_PATH="$REPO_ROOT/.git/hooks/pre-push"

cat > "$HOOK_PATH" << 'HOOK'
#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
PY_BIN="/workspace/photo-standard/.venv/bin/python"
if [ ! -x "$PY_BIN" ]; then
  PY_BIN="$(command -v python3)"
fi

CHANGED=$(git diff --name-only --diff-filter=ACM origin/main..HEAD -- 'heroes/*.jpg' 'galleries/*/*.jpg' 2>/dev/null || true)
if [ -z "$CHANGED" ]; then
  exit 0
fi

echo "[hero-guard] Checking changed vehicle images before push..."
echo "$CHANGED" | xargs -r "$PY_BIN" "$REPO_ROOT/tools/hero_guard.py" \
  --mode auto --studio-only --workers 4 \
  --fail-on-flag --fail-on-wheel-only
echo "[hero-guard] All changed composites passed wheel/mask-overlap check."
HOOK

chmod +x "$HOOK_PATH"
echo "Installed pre-push hook at $HOOK_PATH"
