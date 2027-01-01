"""Check the saved tool calls or path and three small shifts. Run from the repository root."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

from engine import DIAG
from engine.limits import SOLVE_WARNINGS
from play.solution import Solution
from tools.run import Replay, arm_demo, judge, patient, play
from tools.tasks import usable

ROOT = Path(__file__).resolve().parents[1]
QUICK = (
    'apple_out', 'microscope_carousel', 'black_tap_shut', 'ladder_on_cloud',
    'crane_boom', 'packet_in_cart_pocket', 'speedboat_deck',
    'spanner_in_foam', 'green_tipper_bed', 'noise_diode',
)


# Accept seconds, clock times, and video fragments such as #t=12,16.
NUMBER = r'\d+(?:\.\d+)?'
CLOCK = rf'(?:\d+:){{1,2}}{NUMBER}'
DASH = r'\s*(?:[-–—]|to)\s*'
RANGE = re.compile(
    rf'\b{NUMBER}(?:\s*s)?{DASH}{NUMBER}\s*(?:s|secs?|seconds?)\b'
    rf'|\b{CLOCK}{DASH}{CLOCK}\b|#t={NUMBER},{NUMBER}\b', re.I)
LICENCE = re.compile(r'\b(?:CC[- ]?BY|CC0|Creative Commons|CDLA|MIT|Apache|BSD|public domain)\b'
                     r'|\blicen[cs]e:\s*\S', re.I)


def missing_source(name, credits):
    """Check the module docstring. Only a reviewer can verify the recording and terms."""
    try:
        source = (ROOT / 'sims' / name / f'{name}.py').read_text()
        header = ast.get_docstring(ast.parse(source)) or ''
    except (SyntaxError, UnicodeError, OSError):
        header = ''
    # A timestamp for a single grip elsewhere in the notes is not the clip range.
    if header.startswith('Source: ') and ' | Licence: ' in header.splitlines()[0]:
        header = header.splitlines()[0]
    missing = []
    links = re.findall(r'https?://([^/\s]+)', header, re.I)
    licence_sites = {'creativecommons.org', 'opensource.org'}
    if not any(host.lower().removeprefix('www.') not in licence_sites for host in links):
        missing.append('video link')
    if not RANGE.search(header):
        missing.append('time range (e.g. 12–16 s)')
    if not LICENCE.search(header):
        missing.append('licence')
    if name not in credits:
        missing.append('entry in CREDITS.md')
    return missing


def failure(name, exc):
    if isinstance(exc, FileNotFoundError):
        file = Path(exc.filename or '')
        if file.name.endswith('.npz'):
            return f'Missing {file.name}. Run python -m tools.retarget {name}.'
        if file.suffix in ('.bf', '.webp'):
            return f'Missing {file.name}. Run .venv-models/bin/python -m tools.models --sims {name}.'
    if 'is not built from the sources' in str(exc):
        return 'Engine missing or out of date. Run bash engine/build.sh.'
    return str(exc) or type(exc).__name__


def replay(name):
    with redirect_stdout(sys.stderr):
        return run(name)


def paths(goals):
    # Start in the original grip. Move both hands together, leaving fitted
    # parts and objects at rest untouched. Copy zero follows the saved path.
    g = np.repeat(goals[:, None], 4, axis=1)
    g[1:, 1:, :, :3] += .00002*np.eye(3)[:, None, :]
    return g


def run(name):
    start = time.monotonic()
    simulation = None
    try:
        t, goals, arm, calls = arm_demo(name, calls=True)
        e = patient(name, batch=4, bake=None, arm=arm)
        try:
            stepping = None

            def at_reset():
                nonlocal stepping
                # Stillness rules look back up to half a second. Supply the
                # same reset pose throughout that window without stepping.
                def still(x):
                    return np.broadcast_to(x[0], (51, *x.shape[1:]))

                initial = Replay(e, still(e.state()[0]), still(e.nodes()[..., :3]), np.zeros(51))
                if judge(initial, lying=True)[0]:
                    raise ValueError('already solved at reset')

                stepping = time.monotonic()

            if calls is not None:
                info = Solution(e, goals[0]).play(calls, at_reset=at_reset)
                simulation = time.monotonic() - stepping
                verdicts = [(r['success'], r['checks']) for r in info]
                lost = [r['lost'] for r in info]
            else:
                goals = paths(goals)
                states, nodes, diagnostics = play(e, goals, at_reset=at_reset)
                simulation = time.monotonic() - stepping
                flags = diagnostics[:, :, DIAG.index('overflow')].astype(int) & ~SOLVE_WARNINGS
                verdicts = [judge(Replay(e, states[:, i], nodes[:, i], t, env=i)) for i in range(4)]
                lost = np.bitwise_or.reduce(flags, axis=0)
            passed = sum(ok and not lost[i] for i, (ok, _) in enumerate(verdicts))
            solved = passed == 4
            reason = 'path only, no tool calls' if calls is None else ''
            if not solved:
                reason = f'solves {passed} of 4 paths (original and 0.02 mm shifts)'
            for shift, (ok, checks) in zip(('original', 'x shift', 'y shift', 'z shift'), verdicts):
                if not ok:
                    missed = [k for k, v in checks.items() if v is False]
                    measured = [f'{k} {v}' for k, v in checks.items() if not isinstance(v, bool)]
                    reason += f'\n  {shift}: misses ' + ', '.join(missed + measured)
            if any(lost):
                i = next(i for i, flag in enumerate(lost) if flag)
                when = '' if calls is not None else f' at tick {np.flatnonzero(flags[:, i])[0]}'
                reason += f', physics flag {lost[i]}{when} on path {i}'
        finally:
            e.close()
    except Exception as exc:
        solved, reason = False, failure(name, exc)
    return bool(solved), time.monotonic() - start, simulation, reason


def snapshot():
    """Invalidate saved results if a source, path, model or built engine changed."""
    digest = sha256()
    for file in sorted(f for root in ('engine', 'models', 'play', 'sims', 'tools') for f in (ROOT / root).rglob('*')):
        if not file.is_file() or '__pycache__' in file.parts or ('build' in file.parts and file.name != 'libmesh.so'):
            continue
        digest.update(str(file.relative_to(ROOT)).encode() + b'\0')
        digest.update(sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='+', help='scene names, @quick or @all')
    parser.add_argument('-j', '--jobs', type=int, default=1, help='parallel GPU workers')
    parser.add_argument('--resume', type=Path, metavar='DIR', help='save each result and reuse solved rows for the same tree')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    available = usable()
    selected = set(args.names) - {'@all', '@quick'}
    groups = {'@all': available, '@quick': QUICK}
    names = list(dict.fromkeys(n for arg in args.names for n in groups.get(arg, [arg])))
    if not names or set(names) - set(available):
        print('Unknown or empty selection:', *sorted(set(names) - set(available)),
              '— run python -m tools.tasks to list scenes.', file=sys.stderr)
        return 1

    folder = args.resume
    if folder:
        folder /= snapshot()
        folder.mkdir(parents=True, exist_ok=True)

    file = ROOT / 'CREDITS.md'
    credit_text = file.read_text() if file.exists() else ''
    credits = set(re.findall(r'^\|\s*\[?([\w-]+)(?:\]|\s*\|)', credit_text, re.M))
    print('| Sim | Result | Total s | Replay s |\n| --- | --- | ---: | ---: |', flush=True)
    failed = 0

    def report(name, row, cached=False):
        nonlocal failed
        ok, seconds, simulation, reason = row
        failed += not ok
        status = 'solved' if ok else 'not solved'
        if ok and reason:
            status += f' ({reason})'
        elif reason:
            print(f'{name}: {reason}', file=sys.stderr, flush=True)
            if reason == 'already solved at reset':
                status += ' (already solved at reset)'
        if cached:
            status += ' (cached)'
        elif folder and ok:
            temp = folder / f'{name}.tmp'
            temp.write_text(json.dumps(row))
            temp.replace(folder / f'{name}.json')
        elapsed = '—' if simulation is None else f'{simulation:.3f}'
        print(f'| {name} | {status} | {seconds:.2f} | {elapsed} |', flush=True)

    todo = []
    for name in names:
        saved = folder and folder / f'{name}.json'
        if saved and saved.is_file():
            report(name, json.loads(saved.read_text()), cached=True)
        else:
            todo.append(name)
    if args.jobs == 1:
        for name in todo:
            report(name, replay(name))
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            jobs = {pool.submit(replay, name): name for name in todo}
            for job in as_completed(jobs):
                report(jobs[job], job.result())
    print(f'\n{len(names)-failed}/{len(names)} solved')
    # Include cached rows. Old scenes can have incomplete headers, so these are warnings.
    counts = Counter()
    for name in names:
        missing = missing_source(name, credits)
        if missing and name in selected:
            print(f"{name}: please add " + ", ".join(missing) + ". See CONTRIBUTING.md.", file=sys.stderr)
        elif missing:
            counts.update(missing)
    if counts:
        print("Missing source details (warnings): " + ", ".join(f"{item}: {n}" for item, n in counts.items()))
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main())
