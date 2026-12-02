#!/usr/bin/env python3
"""Prepare and run archived paper configurations. No automatic Slurm submission."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REGISTRY = json.loads((REPO / 'configs/paper/index.json').read_text())


def hashes(directory):
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob('*')) if p.is_file() and p.suffix in ['.py', '.sh']}


def prepare(name, out):
    spec = REGISTRY[name]
    code = REPO / spec['engine']
    cfg = REPO / spec['config_directory']
    marker = dict(campaign=name, engine_sha256=hashes(code),
                  config_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(cfg.glob('*.json'))})
    if out.exists():
        verify(name, out)
        print('Already prepared:', out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='prepare-' + name + '-', dir=str(out.parent)))
    try:
        shutil.copytree(code, work / 'code', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for path in cfg.glob('*.json'):
            shutil.copyfile(path, work / path.name)
        if spec['kind'] == 'tails':
            c = json.loads((work / 'campaign.json').read_text())
            targets = json.loads((work / 'targets.json').read_text())
            tasks = [[['calibration', 0, i]] for i in range(c['calibration_batches'])]
            tasks += [[['production', case, i] for case in range(6) if i < targets[str(case)]]
                      for i in range(max(targets.values()))]
            stage = work / 'stages' / spec['stage']
            stage.mkdir(parents=True)
            shutil.copyfile(work / 'targets.json', stage / 'targets.json')
            (stage / 'tasks.json').write_text(json.dumps(tasks, indent=2) + '\n')
        (work / 'release_preparation.json').write_text(json.dumps(marker, indent=2) + '\n')
        work.rename(out)
    except Exception:
        shutil.rmtree(work)
        raise
    print('Prepared:', out)
    print('Jobs/tasks:', spec.get('jobs', spec.get('tasks')))
    print('No simulations have been started.')


def verify(name, out):
    path = out / 'release_preparation.json'
    if not path.is_file():
        raise ValueError('Prepare a NEW run directory first with: python tools/reproduce.py prepare ' + name)
    marker = json.loads(path.read_text())
    if marker['campaign'] != name or marker['engine_sha256'] != hashes(out / 'code'):
        raise ValueError('Prepared campaign name/code mismatch; use the unchanged frozen code.')
    for fn, sha in marker['config_sha256'].items():
        if hashlib.sha256((out / fn).read_bytes()).hexdigest() != sha:
            raise ValueError('Prepared configuration changed: ' + fn)
    if REGISTRY[name]['kind'] == 'tails':
        spec = REGISTRY[name]
        cfg = json.loads((out / 'campaign.json').read_text())
        targets = json.loads((out / 'targets.json').read_text())
        stage = out / 'stages' / spec['stage']
        if json.loads((stage / 'targets.json').read_text()) != targets:
            raise ValueError('Tail stage targets changed')
        expected = [[['calibration', 0, i]] for i in range(cfg['calibration_batches'])]
        expected += [[['production', c, i] for c in range(6) if i < targets[str(c)]]
                     for i in range(max(targets.values()))]
        if json.loads((stage / 'tasks.json').read_text()) != expected:
            raise ValueError('Tail task list changed')


def execute(script, args, cwd=None):
    subprocess.run([sys.executable, str(REPO / 'tools/execute.py'), str(script)] + list(map(str, args)),
                   check=True, cwd=cwd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['list', 'prepare', 'run', 'analyze'])
    p.add_argument('campaign', nargs='?', choices=sorted(REGISTRY))
    p.add_argument('--out', type=Path)
    pick = p.add_mutually_exclusive_group()
    pick.add_argument('--index', type=int, help='Run one manifest job or grouped tail task')
    pick.add_argument('--all', action='store_true', help='Run the entire campaign serially; potentially very expensive')
    p.add_argument('--bootstrap', type=int, default=1000)
    a = p.parse_args()
    if a.action == 'list':
        for name, spec in REGISTRY.items():
            print('{:<28} {:<8} {:>4} jobs/tasks'.format(name, spec['kind'], spec.get('jobs', spec.get('tasks'))))
        return
    if not a.campaign:
        p.error('Choose a campaign; use list to see the archived configurations')
    name = a.campaign
    spec = REGISTRY[name]
    out = (a.out or REPO / 'runs' / name).expanduser().resolve()
    if a.action == 'prepare':
        prepare(name, out)
        return
    verify(name, out)
    if a.action == 'run':
        count = spec.get('jobs', spec.get('tasks'))
        if a.index is None and not a.all:
            p.error('Choose --index N or explicitly request --all')
        if a.index is not None and not 0 <= a.index < count:
            p.error('Index must be in 0..' + str(count - 1))
        for i in range(count) if a.all else [a.index]:
            if spec['kind'] == 'tails':
                execute(out / 'code/tail_run.py', [out, spec['stage'], i])
            else:
                runner = 'run_memory.py' if spec['kind'] == 'memory' else 'run.py'
                execute(out / 'code' / runner, ['--manifest', out / 'manifest.json', '--index', i, '--out', out])
    elif spec['kind'] == 'tails':
        execute(out / 'code/tail_analyze.py', [out, spec['stage'], '--bootstrap', a.bootstrap])
        analysis = out / 'analysis' / spec['stage']
        execute(REPO / 'tools/replot_paper_statistics.py',
                ['--pooled-tail-csv', analysis / 'tail_ratios.csv', '--out', analysis / 'publication'])
    elif spec['kind'] == 'memory':
        execute(REPO / 'tools/analyze_memory_publication.py', [out])
    else:
        execute(out / 'code/analyze.py', [out])


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc))
