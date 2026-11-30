#!/usr/bin/env bash
# Write the docker build context of the hosted image (deploy/robocoliseum-hosted/README.md).
#
# usage: deploy/robocoliseum-hosted/prepare_context.sh --out DIR --genie GENIE_CHECKOUT --official SCRIPTS_DIR \
#          --python AURIGA_ENV/bin/python [--rev REV]
#
# DIR must be missing or empty. It receives the episode tree export of REV (default HEAD) and the policy-host
# native root (scripts/rc2_submission_tree.py), the official challenge-route-inference scripts (*.py and
# requirements.txt only), the dependencies of the Auriga environment whose interpreter is --python (its
# site-packages, checked against requirements.lock.txt), the Dockerfile and the entry point. Nothing else of this checkout,
# of the Genie checkout or of any run directory is copied.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT= GENIE= OFFICIAL= REV=HEAD PY="${AURIGA_PYTHON:-python}"
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2;;
    --genie) GENIE="$2"; shift 2;;
    --official) OFFICIAL="$2"; shift 2;;
    --rev) REV="$2"; shift 2;;
    --python) PY="$2"; shift 2;;
    *) echo "unknown argument: $1" >&2; exit 64;;
  esac
done
for name in OUT GENIE OFFICIAL; do
  [ -n "${!name}" ] || { echo "missing --$(echo "$name" | tr 'A-Z' 'a-z')" >&2; exit 64; }
done
[ -f "$OFFICIAL/tunnel_client.py" ] || { echo "not the official scripts directory: $OFFICIAL" >&2; exit 64; }
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT")" ]; then echo "$OUT is not empty" >&2; exit 64; fi
mkdir -p "$OUT/official-scripts"
"$PY" "$REPO/scripts/rc2_submission_tree.py" --rev "$REV" --out "$OUT/auriga-sub" \
  --native-root "$GENIE" --native-out "$OUT/genie-policy-root" > "$OUT/export.json"
install -m 644 "$OFFICIAL"/*.py "$OFFICIAL/requirements.txt" "$OUT/official-scripts/"
# Dependencies: the interpreter's site-packages (the pinned Auriga environment, cp312), without the editable Auriga
# install, pip/wheel and bytecode; every lock-file pin must match what is copied.
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
"$PY" - "$SITE" "$OUT/auriga-sub/requirements.lock.txt" <<'PYEOF'
import sys
from importlib import metadata
from pathlib import Path
site, lock = Path(sys.argv[1]), sys.argv[2]
have = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in metadata.distributions(path=[str(site)])}
want = dict(line.strip().lower().split("==") for line in open(lock) if "==" in line)
want.update({"websockets": "15.0.1", "ik-solver": "0.4.3"})
bad = {k: (v, have.get(k.replace("_", "-"))) for k, v in want.items() if have.get(k.replace("_", "-")) != v}
if bad:
    sys.exit(f"site-packages differ from the pins: {bad}")
PYEOF
tar -C "$SITE" --exclude='__pycache__' --exclude='*.pyc' --exclude='__editable__*' --exclude='auriga_harness-*' \
  --exclude='./pip' --exclude='./pip-*' --exclude='./wheel' --exclude='./wheel-*' -cf - . | \
  (mkdir -p "$OUT/site-packages" && tar -C "$OUT/site-packages" -xf -)
install -m 644 "$HERE/Dockerfile" "$OUT/Dockerfile"
install -m 755 "$HERE/entrypoint.sh" "$OUT/entrypoint.sh"
(cd "$OUT/official-scripts" && sha256sum ./*.py) > "$OUT/official-scripts.sha256"
echo "context: $OUT (revision $(git -C "$REPO" rev-parse --short "$REV"))"
echo "build:   docker build --network host --build-arg AURIGA_REV=$(git -C "$REPO" rev-parse "$REV") -t auriga-rc-hosted:$(git -C "$REPO" rev-parse --short "$REV") $OUT"
