#!/bin/bash
# Usage: bash submit_fpt.sh runs/fpt_v5_01 /absolute/pilot /absolute/completion
set -euo pipefail
PACKAGE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$PACKAGE_DIR"
source "$PACKAGE_DIR/select_python.sh"
[[ $# -ge 2 ]] || { echo 'Usage: submit_fpt.sh OUT PAPER_ROOT [PAPER_ROOT ...]' >&2; exit 2; }
OUT=$1
shift
mkdir -p "$OUT"
"$PYTHON_BIN" - "$OUT" "$@" <<'PY'
import sys,json
from pathlib import Path
from paper_figures import load,TAUS
roots=[str(Path(r).resolve()) for r in sys.argv[2:]]
base,data=load(roots)
seeds=sorted({k[3] for k in data if k[:3]==(.01,'ou',0)})
required=[(.01,'ou',t,s) for t in TAUS for s in seeds]+[(b,'ou',t,s) for b in [.005,.02] for t in [0,.2,1] for s in seeds]+[(.01,'md',t,s) for t in [.2,1] for s in seeds]
if not seeds or any(k not in data for k in required):raise SystemExit('Paper grid incomplete. Supply both pilot and completion roots.')
p=Path(sys.argv[1])/'paper_roots.json'
if p.exists() and json.loads(p.read_text())!=roots:raise SystemExit('Paper roots changed; use a new output directory.')
p.write_text(json.dumps(roots,indent=2))
PY
bash "$PACKAGE_DIR/submit_revision.sh" fpt "$OUT"
