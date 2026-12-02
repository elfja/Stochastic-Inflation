import sys,json,subprocess
from pathlib import Path
root=Path(sys.argv[1]);args=[sys.executable,'analyze_revision.py',str(root),'--out',str(root/'revision_report')]
p=root/'paper_roots.json'
if p.exists():args+=['--paper-roots']+json.loads(p.read_text())
subprocess.run(args,check=True)
