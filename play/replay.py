"""Replay the moves of a finished try and check that they end as recorded, solved or not.

python -m play.replay out/apple_out-abc123
"""
import argparse
import json
from pathlib import Path

from engine.host import Host
from play.server import Attempt


def replay(folder):
    """The new Attempt after the same moves with the same pauses."""
    scene = json.loads((folder/'try.json').read_text())['slug']
    turns = [json.loads(line) for line in (folder/'turns.jsonl').open()]
    with Host(1) as host:
        attempt = Attempt(host.open(scene, size=(1024, 1024), arm=True, go_on=True, clock=True), scene, folder/'replay')
        for turn in turns[1:]:
            attempt.do(turn['reply'], turn['think'])
            if attempt.over:
                break
        return attempt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    a, recorded = replay(folder), json.loads((folder/'try.json').read_text())['success']
    same = bool(a.last['success']) == recorded
    print(f"{a.slug} {'solved' if a.last['success'] else 'not solved'}, {'as' if same else 'NOT as'} recorded")
    raise SystemExit(not same)
