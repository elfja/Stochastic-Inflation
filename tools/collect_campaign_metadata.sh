#!/usr/bin/env bash
# Collect saved metadata from all discovered stochastic-inflation campaigns.
# Read-only with respect to campaigns; never submits jobs or opens raw arrays.
set -euo pipefail
if [[ -n "${PYTHON_BIN:-}" ]]; then
    py_exec="$PYTHON_BIN"
elif command -v python3 >/dev/null 2>&1; then
    py_exec="$(command -v python3)"
else
    echo "Python 3 is required; activate stoch-v4 or set PYTHON_BIN." >&2
    exit 1
fi
if ! command -v "$py_exec" >/dev/null 2>&1; then
    echo "PYTHON_BIN does not resolve to an executable: $py_exec" >&2
    exit 1
fi
"$py_exec" - "$0" "$@" <<'PY'
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import zipfile

VERSION = '2.0'
SCRIPT = Path(sys.argv[1]).resolve()
p = argparse.ArgumentParser(prog=SCRIPT.name, description=(
    'Discover all saved v4/v5, v6 memory/FPT and tail campaigns below the '
    'specified directories. Collect metadata only; no simulations or submissions.'))
p.add_argument('--search-root', action='append', type=Path, default=[],
               help='Recursively search this directory; repeat for several locations.')
# Keep the previous interface, but search every campaign under each project.
p.add_argument('--v5-root', type=Path)
p.add_argument('--v6-root', type=Path)
p.add_argument('--tail-root', type=Path)
p.add_argument('--output', type=Path, default=Path('campaign_metadata_all.zip'))
p.add_argument('--list-only', action='store_true', help='List discovered campaigns; write nothing.')
p.add_argument('--max-file-mib', type=float, default=10., help='Maximum size per metadata file (default 10 MiB).')
p.add_argument('--include-histories', action='store_true', help='Also include history.csv, subject to the size limit.')
p.add_argument('--include-code', action='store_true', help='Also archive frozen source files; their hashes are always recorded.')
a = p.parse_args(sys.argv[2:])
if not 0 < a.max_file_mib < float('inf'):
    p.error('--max-file-mib must be finite and positive')
LIMIT = int(a.max_file_mib * 1024 * 1024)
search = a.search_root + [r for r in [a.v5_root, a.v6_root, a.tail_root] if r is not None]
if not search:
    search = [Path('../stoch_revision_v5'), Path('.'), Path('../stoch_tail_campaign')]
SKIP_DIRS = {'.git', '.venv', 'venv', '__pycache__', 'node_modules',
             'reference_figures_v4', 'reference_figures_v5', 'publication_figures_update'}
TEXT_SUFFIXES = {'.json', '.yaml', '.yml', '.toml', '.ini', '.cfg'}
CODE_SUFFIXES = {'.py', '.sh', '.c', '.cpp', '.h', '.hpp'}
PARAMETERS = ['group', 'suite', 'profile', 'mode', 'model', 'control', 'kernel',
              'target_tau', 'tau', 'B0', 'source_B0', 'initial', 'dt', 'samples',
              'batch_size', 'seed', 'master_seed', 'Nmax', 'times', 'V0', 'beta',
              'phi0', 'lam', 'vac', 'end']
report = dict(collector_version=VERSION, started_utc=datetime.now(timezone.utc).isoformat(),
              simulations_run=False, jobs_submitted=False, search_roots=[], campaigns=[],
              files=[], warnings=[], skipped=[], source_code_hashes=[],
              scientific_cases_deduplicated=False, physical_roots_deduplicated=True,
              stage_targets_are_cumulative=True, max_file_mib=a.max_file_mib)
warnings_seen = set()
json_cache = {}
json_bytes = {}
file_stats = {}
excluded = Counter()


def note(path, reason, category='warnings'):
    key = (category, str(path), reason)
    if key not in warnings_seen:
        warnings_seen.add(key)
        report[category].append(dict(path=str(path), reason=reason))


def small_bytes(path):
    if path.is_symlink():
        note(path, 'Symlinked file not followed', 'skipped')
        return None
    try:
        before = path.stat()
        if before.st_size > LIMIT:
            note(path, 'File larger than --max-file-mib', 'skipped')
            return None
        with path.open('rb') as stream:
            data = stream.read(LIMIT + 1)
        if len(data) > LIMIT:
            note(path, 'File grew beyond --max-file-mib while reading', 'skipped')
            return None
        after = path.stat()
        file_stats[path] = dict(source_mtime_ns=before.st_mtime_ns,
                               captured_utc=datetime.now(timezone.utc).isoformat())
        if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
            note(path, 'File changed during collection; this is a live metadata snapshot')
        return data
    except OSError as exc:
        note(path, str(exc), 'skipped')
        return None


def read_json(path):
    if path in json_cache:
        return json_cache[path]
    if not path.is_file():
        note(path, 'Expected metadata file is absent')
        return None
    data = small_bytes(path)
    value = None
    if data is not None:
        # Use these same bytes for both derived tables and the archive.
        json_bytes[path] = data
        try:
            value = json.loads(data.decode('utf-8-sig'))
        except (ValueError, UnicodeError) as exc:
            note(path, 'Invalid JSON: ' + str(exc))
    json_cache[path] = value
    return value


def walk(root, discovery=False):
    for dirname, dirs, files in os.walk(str(root), followlinks=False,
                                      onerror=lambda e: note(e.filename, str(e))):
        base = Path(dirname)
        kept = []
        for name in sorted(dirs):
            if name in SKIP_DIRS or (discovery and name == 'code'):
                continue
            child = base / name
            if child.is_symlink():
                note(child, 'Symlinked directory not followed; pass its real path as --search-root if needed', 'skipped')
            else:
                kept.append(name)
        dirs[:] = kept
        yield base, dirs, sorted(files)


campaigns = {}
visited = set()
for supplied in search:
    root = supplied.expanduser().resolve()
    report['search_roots'].append(dict(supplied=str(supplied), resolved=str(root), exists=root.is_dir()))
    if not root.is_dir():
        note(root, 'Search directory absent')
        continue
    for base, dirs, names in walk(root, discovery=True):
        if base in visited:
            dirs[:] = []
            continue
        visited.add(base)
        kind, payload = None, None
        if 'campaign.json' in names:
            c = read_json(base / 'campaign.json')
            if isinstance(c, dict) and {'batch_size', 'calibration_batches', 'campaign_id'}.issubset(c):
                kind, payload = 'tails', c
        if kind is None and 'manifest.json' in names:
            m = read_json(base / 'manifest.json')
            if isinstance(m, list) and m and all(isinstance(c, dict) for c in m):
                if all({'suite', 'target_tau', 'control', 'mode'}.issubset(c) for c in m):
                    kind, payload = 'v6_memory', m
                elif all({'mode', 'model'}.issubset(c) for c in m):
                    kind, payload = 'v4_v5', m
            if kind is None and any(name.startswith('job_') for name in dirs):
                kind, payload = 'unknown_manifest', m
                note(base, 'Unrecognized manifest schema; saved job configs are still collected')
        if kind is None and 'config.json' in names:
            m = read_json(base / 'config.json')
            c = m.get('config') if isinstance(m, dict) else None
            if isinstance(c, dict) and {'mode', 'model'}.issubset(c):
                kind, payload = 'standalone_job', c
        if kind:
            label = re.sub(r'[^A-Za-z0-9._-]+', '_', base.name) or 'campaign'
            label += '--' + hashlib.sha256(str(base).encode()).hexdigest()[:12]
            campaigns[base] = dict(campaign=label, root=str(base), kind=kind, payload=payload)
            dirs[:] = []  # Jobs and stages belong to this campaign, not new campaigns.

if not campaigns:
    for warning in report['warnings']:
        print(warning['path'] + ': ' + warning['reason'], file=sys.stderr)
    p.error('No recognized campaigns found. Specify --search-root with the project/runs directory.')
for root, entry in sorted(campaigns.items()):
    print('{:<18} {}'.format(entry['kind'], root))
print('Discovered campaigns:', len(campaigns))
if a.list_only:
    for item in report['warnings'] + report['skipped']:
        print('NOTE: ' + item['path'] + ': ' + item['reason'])
    print('List only: no files written. Warnings:', len(report['warnings']),
          'skipped items:', len(report['skipped']))
    sys.exit(0)
output = a.output.expanduser().resolve()
if output.exists():
    p.error('Output already exists; choose a different --output filename.')
if not output.parent.is_dir():
    p.error('Output parent directory does not exist: ' + str(output.parent))

cases, stages, summaries = [], [], []


def as_dict(value):
    return value if isinstance(value, dict) else {}


def linked(path):
    # Expected job paths can pass through symlinked parents even if os.walk
    # skipped those directories. Do not follow them through summary reads.
    try:
        value = path.is_symlink() or path.resolve() != path
    except (OSError, RuntimeError):
        value = True
    if value:
        note(path, 'Symlinked job/batch path not followed', 'skipped')
    return value


def case_row(entry, job, config):
    marker = job / 'complete.json'
    skipped_link = linked(job)
    present = not skipped_link and marker.is_file()
    completion = as_dict(read_json(marker)) if present else {}
    row = dict(campaign=entry['campaign'], campaign_root=entry['root'],
               campaign_kind=entry['kind'], job_path=str(job), directory_present=job.is_dir(),
               completion_marker_present=present,
               status=('symlink_skipped' if skipped_link else 'complete_marker' if present else
                       'incomplete_or_prepared' if job.is_dir() else 'not_created'),
               config_json=config, completion_json=completion)
    for name in PARAMETERS:
        row[name] = config.get(name)
    row['saved_payloads_present'] = ([] if skipped_link else
                                    [name for name in ['result.pkl', 'first_passage.npz', 'observations.npz', 'history.csv']
                                     if (job / name).is_file()])
    return row


def manifest_cases(root, entry):
    payload = entry['payload']
    manifest = payload if isinstance(payload, list) else []
    jobs = {root / ('job_%04d' % i): (i, c) for i, c in enumerate(manifest) if isinstance(c, dict)}
    if entry['kind'] == 'standalone_job':
        jobs = {root: (None, payload)}
    else:
        for job in sorted(root.glob('job_*')):
            if job.is_dir() and not job.is_symlink() and job not in jobs:
                jobs[job] = (None, None)
                note(job, 'Job directory not listed in a recognized manifest; retained separately')
    rows = []
    for job, (index, expected) in sorted(jobs.items()):
        meta = as_dict(read_json(job / 'config.json')) if not linked(job) and (job / 'config.json').is_file() else {}
        saved = meta.get('config')
        c = expected if isinstance(expected, dict) else saved if isinstance(saved, dict) else {}
        row = case_row(entry, job, c)
        row.update(job_index=index, listed_in_manifest=index is not None,
                   config_matches_manifest=(saved == expected if isinstance(saved, dict) and expected is not None else None),
                   runtime_metadata_json={k: v for k, v in meta.items() if k != 'config'})
        if row['config_matches_manifest'] is False:
            note(job, 'Saved config differs from manifest; manifest and original config both retained')
        if row['completion_marker_present'] and not (job / 'config.json').is_file():
            note(job, 'Completion marker exists but config.json is missing')
        rows.append(row)
    return rows


def tail_cases(root, entry):
    cfg = entry['payload']
    taus = [0., .05, .1, .2, .5, 1.]  # Frozen stoch_tail_campaign case convention.
    jobs = {}
    for kind in ['calibration', 'production']:
        for job in sorted((root / 'data' / kind).glob('tau_*/batch_*')):
            if job.is_dir() and not job.is_symlink():
                jobs[job] = (kind, None, None, False)
    for stage in sorted((root / 'stages').glob('*')):
        if not stage.is_dir() or stage.is_symlink():
            continue
        targets = read_json(stage / 'targets.json')
        valid = isinstance(targets, dict) and set(targets) == set(map(str, range(6)))
        valid = valid and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in targets.values())
        if not valid:
            note(stage, 'Invalid or missing tail targets; this stage is not summarized')
            continue
        wanted = []
        for kind, case, n in [('calibration', 0, cfg['calibration_batches'])] + [('production', i, targets[str(i)]) for i in range(6)]:
            for batch in range(n):
                job = root / 'data' / kind / ('tau_%g' % taus[case]) / ('batch_%05d' % batch)
                wanted.append(job)
                jobs[job] = (kind, case, batch, True)
        analysis = root / 'analysis' / stage.name
        status = as_dict(read_json(analysis / 'status.json')) if (analysis / 'status.json').is_file() else {}
        plan = as_dict(read_json(analysis / 'extension_plan.json')) if (analysis / 'extension_plan.json').is_file() else {}
        found = sum(not linked(job) and (job / 'complete.json').is_file() for job in wanted)
        stages.append(dict(campaign=entry['campaign'], stage=stage.name, dt=cfg.get('dt'),
                           targets_json=targets, expected_batches_including_calibration=len(wanted),
                           completion_markers_found=found, missing_completion_markers=len(wanted)-found,
                           saved_analysis_complete=status.get('complete'), tail_ratios_csv_present=(analysis / 'tail_ratios.csv').is_file(),
                           extension_requested=plan.get('extend'), cap_reached=plan.get('cap_reached'),
                           remaining_precision_reasons=plan.get('reasons')))
    rows = []
    for job, (kind, case, batch, declared) in sorted(jobs.items()):
        row = case_row(entry, job, cfg)
        completion = row['completion_json']
        identity = as_dict(completion.get('identity'))
        try:
            tau = float(job.parent.name[4:])
            batch = int(job.name[6:]) if batch is None else batch
        except ValueError:
            tau = None
        if case is None:
            case = identity.get('case')
        row.update(batch_kind=kind, case_index=case, batch_index=batch, tau=tau,
                   listed_in_stage_targets=declared, seed_entropy=completion.get('seed_entropy'),
                   saved_counts_by_N={N: d.get('n') for N, d in as_dict(completion.get('moments')).items() if isinstance(d, dict)})
        if identity:
            row['identity_matches_campaign'] = all(identity.get(k) == cfg.get(k) for k in ['campaign_id', 'engine_hash'])
            if not row['identity_matches_campaign']:
                note(job, 'Batch identity differs from campaign identity')
        rows.append(row)
    return rows


def cell(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return value


def csv_bytes(rows, first=()):
    fields = list(first)
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows({k: cell(v) for k, v in row.items()} for row in rows)
    return stream.getvalue().encode('utf-8')


def values(rows, key):
    unique = {json.dumps(row[key], sort_keys=True): row[key] for row in rows if row.get(key) is not None}
    return [unique[key] for key in sorted(unique)]


with zipfile.ZipFile(str(output), 'x', compression=zipfile.ZIP_DEFLATED) as z:
    for root, entry in sorted(campaigns.items()):
        rows = tail_cases(root, entry) if entry['kind'] == 'tails' else manifest_cases(root, entry)
        cases.extend(rows)
        record = {k: v for k, v in entry.items() if k != 'payload'}
        record.update(cases_or_batches=len(rows), completion_markers=sum(r['completion_marker_present'] for r in rows),
                      missing_completion_markers=sum(not r['completion_marker_present'] for r in rows),
                      missing_directories=sum(not r['directory_present'] for r in rows),
                      dt_values=values(rows, 'dt'), tau_values=values(rows, 'tau'),
                      seed_values=values(rows, 'seed'), samples_values=values(rows, 'samples'),
                      groups=values(rows, 'group'), modes=values(rows, 'mode'))
        if entry['kind'] == 'tails':
            record.update(campaign_id=entry['payload'].get('campaign_id'),
                          batch_size=entry['payload'].get('batch_size'), master_seed=entry['payload'].get('master_seed'))
        summaries.append(record)
        report['campaigns'].append(record)
        for base, dirs, names in walk(root):
            for name in names:
                path = base / name
                relative = path.relative_to(root)
                is_source = path.suffix.lower() in CODE_SUFFIXES and (relative.parts[0] == 'code' or base == root)
                is_history = name == 'history.csv'
                selected = (path.suffix.lower() in TEXT_SUFFIXES or path.suffix.lower() == '.csv' or
                            name.startswith('README') or name.startswith('SHA256SUMS') or name == 'requirements.txt')
                if is_history and not a.include_histories:
                    selected = False
                if not selected and not is_source:
                    excluded[path.suffix.lower() or '(no extension)'] += 1
                    continue
                data = json_bytes.get(path)
                if data is None:
                    data = small_bytes(path)
                if data is None:
                    continue
                sha = hashlib.sha256(data).hexdigest()
                if is_source:
                    report['source_code_hashes'].append(dict(campaign=entry['campaign'], source=str(path),
                                                           relative_path=relative.as_posix(), bytes=len(data), sha256=sha))
                if not selected and not (is_source and a.include_code):
                    continue
                arc = 'campaigns/' + entry['campaign'] + '/' + relative.as_posix()
                z.writestr(arc, data)
                report['files'].append(dict(archive_path=arc, source=str(path), bytes=len(data), sha256=sha,
                                            **file_stats.get(path, {})))
    # Distinct filesystem copies are kept, but shared campaign identities are visible.
    identities = {}
    for row in summaries:
        if row.get('campaign_id'):
            identities.setdefault(row['campaign_id'], []).append(row['root'])
    report['repeated_tail_campaign_ids'] = {key: roots for key, roots in identities.items() if len(roots) > 1}
    report['excluded_file_counts_by_suffix'] = dict(excluded)
    report['finished_utc'] = datetime.now(timezone.utc).isoformat()
    z.writestr('campaign_summary.csv', csv_bytes(summaries))
    z.writestr('all_cases.csv', csv_bytes(cases, ['campaign', 'campaign_root', 'campaign_kind', 'job_path']))
    z.writestr('tail_stages.csv', csv_bytes(stages, ['campaign', 'stage', 'dt']))
    z.writestr('source_code_sha256.csv', csv_bytes(report['source_code_hashes'], ['campaign', 'source', 'sha256']))
    z.writestr('metadata_collection_report.json', json.dumps(report, indent=2, ensure_ascii=False))
    z.writestr('README.txt', '''All discovered stochastic-inflation campaigns: metadata snapshot

campaign_summary.csv: one row per physical campaign directory.
all_cases.csv: every manifest job, orphan job and tail batch, including incomplete
and not-yet-created jobs. Configuration values are not measured sample totals.
tail_stages.csv: cumulative stage targets and available completion markers.
campaigns/: original small metadata and analysis CSV files, with source paths and
SHA-256 hashes in metadata_collection_report.json.
source_code_sha256.csv: hashes of frozen code (contents included with --include-code).

No simulations, Slurm submissions, pooling or scientific filtering were performed.
No raw .pkl/.npz/.npy/.h5 arrays were opened. history.csv is opt-in.
Completion markers are recorded, not a validation of all numerical result files.
Stages reuse earlier batches; NEVER sum sample sizes across cumulative stages.
Different campaigns can reuse seeds or contain copies of the same experiment;
there is deliberately no grand total of independent trajectories.
This replaces selected_fixed_cases.csv: all_cases.csv retains every configuration
and makes no claim to reproduce one particular plotting script's selection.
Live runs may change after collection; inspect timestamps, warnings and skipped files.
Symlinked subdirectories are not followed. Add real targets with --search-root.
Only recognized saved campaign formats are discovered; standalone old scripts
without saved manifest/configuration metadata cannot be reconstructed here.
''')
    source = SCRIPT.read_bytes()
    z.writestr('collector/collect_campaign_metadata.sh', source)

print('Created:', output)
print('Campaigns:', len(summaries), 'cases/batches:', len(cases), 'metadata files:', len(report['files']))
print('Warnings:', len(report['warnings']), 'skipped metadata:', len(report['skipped']))
print('See campaign_summary.csv and metadata_collection_report.json inside the archive.')
PY
