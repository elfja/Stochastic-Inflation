"""Validate saved campaign inputs before any figure is written."""
import difflib
import json
from pathlib import Path


def load_manifest(root, expected):
    root = Path(root).expanduser().resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        message = "No manifest.json at %s." % manifest_path
        if root.parent.is_dir():
            candidates = [p.name for p in root.parent.iterdir()
                          if p.is_dir() and (p / "manifest.json").is_file()]
            close = difflib.get_close_matches(root.name, candidates, n=3, cutoff=0.25)
            if close:
                message += " Nearby run names: %s." % ", ".join(close)
        if expected == "fixed":
            message += (" Figures 2--4/6--7 need the original fixed-N v5 runs; "
                        "when running from stoch_revision_v6, these may be under "
                        "../stoch_revision_v5/runs/. For v6 A/B runs use "
                        "tools/analyze_memory_publication.py instead.")
        raise ValueError(message)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, list) or not manifest or not all(isinstance(c, dict) for c in manifest):
        raise ValueError("%s must contain a nonempty list of job configurations" % manifest_path)
    is_memory = all({"suite", "target_tau", "control", "mode"}.issubset(c) for c in manifest)
    is_fixed = all({"group", "mode", "model"}.issubset(c) and "suite" not in c for c in manifest)
    if expected == "fixed" and not is_fixed:
        if is_memory:
            raise ValueError("%s is a v6 memory/FPT run. Use "
                             "python tools/analyze_memory_publication.py %s." % (root, root))
        raise ValueError("%s is not a supported fixed-N v5 manifest" % manifest_path)
    if expected == "memory" and not is_memory:
        raise ValueError("%s is not a v6 memory/FPT run (suite/control/target_tau required). "
                         "Use tools/replot_fixed.py for the older v5 campaigns." % root)
    return root, manifest


def check_memory_files(root, manifest, allow_incomplete=False):
    missing_jobs = [i for i in range(len(manifest))
                    if not (root / ("job_%04d" % i) / "complete.json").is_file()]
    if missing_jobs and not allow_incomplete:
        raise ValueError("%s: %d unfinished jobs; no complete analysis can be made. "
                         "Missing indices: %s" % (root, len(missing_jobs), missing_jobs[:20]))
    missing_files = []
    for i, c in enumerate(manifest):
        if i in missing_jobs:
            continue
        job = root / ("job_%04d" % i)
        required = ["config.json", "history.csv"]
        if c["mode"] == "fpt":
            required.append("first_passage.npz")
            if c["control"] == "colored" and c["seed"] == manifest[0]["seed"]:
                required.append("result.pkl")
        missing_files.extend(str(job / name) for name in required if not (job / name).is_file())
    if not (root / "background_reference.json").is_file():
        missing_files.append(str(root / "background_reference.json"))
    if missing_files:
        raise ValueError("Missing saved v6 files:\n  " + "\n  ".join(missing_files[:20]))
    return missing_jobs
