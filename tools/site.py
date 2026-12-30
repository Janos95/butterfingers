"""Build sims.json, board.json, atlas.webp and the README badge in the clips checkout.

python -m tools.site ../many-hands-clips [--stills DIR]

Run in the simulator environment. Results come from results.csv in that
checkout, one counted try per line without a header: sim name, model, move
count (blank for a loss). Leave out tries spoiled by a fault of the sim.
Delete the lines of a sim when its task changes.
"""
import argparse
import csv
import importlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from PIL import Image, ImageEnhance

from tools.tasks import usable


def score(tries):
    wins = [moves for moves in tries if moves is not None]
    moves = median(wins) if wins else None
    if not tries:
        level = 'new'
    elif not wins:
        level = 'unsolved'
    elif len(wins) < len(tries) or moves > 30:
        level = 'hard'
    elif moves <= 15:
        level = 'easy'
    else:
        level = 'medium'
    return dict(level=level, tried=len(tries), solved=len(wins), moves=moves)


def thumbnail(im, size, box=None):
    """Square crop around the handled object, a little brighter than the still."""
    w, h = im.size
    x, y, bw, bh = box or (w * .3, h * .2, w * .4, h * .6)
    side = round(min(max(1.7 * max(bw, bh), .4 * h), h))
    left = round(min(max(x + bw / 2 - side / 2, 0), w - side))
    top = round(min(max(y + bh / 2 - side / 2, 0), h - side))
    tile = im.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.LANCZOS)
    tile = ImageEnhance.Color(tile).enhance(1.45)
    return ImageEnhance.Brightness(tile).enhance(1.12)


# A new task needs a failed try from each of these and no solution from anyone.
GATE = ('Opus 5.6 (high)', 'GPT-6.3 Astra (high)')
SIZE = 100
# The best model solves at most this share.
TOP = .5


def leaderboard(tries, names, hard):
    """Update the hard set and rank the models on it. tries is {sim: {model: [moves or None]}}."""
    solved = {n: {m: any(x is not None for x in rows) for m, rows in tries[n].items()} for n in names if n in tries}
    won = lambda m: [n for n in sorted(hard) if solved.get(n, {}).get(m)]
    best = lambda: max((len(won(m)) for by in solved.values() for m in by), default=0) / max(len(hard), 1)
    hard = {n for n in hard if n in names}
    new = [n for n, by in sorted(solved.items()) if n not in hard and not any(by.values()) and all(m in by for m in GATE)]
    while new and len(hard) < SIZE:
        hard.add(new.pop(0))
    # The easiest are solved by the largest share of models, then in the fewest moves.
    def ease(n):
        by = solved.get(n, {})
        return (-sum(by.values()) / max(len(by), 1), min((x for rows in tries.get(n, {}).values() for x in rows if x is not None), default=1e9), n)
    while new and best() > TOP:
        hard.remove(min(hard, key=ease))
        hard.add(new.pop(0))
    models = {m for n in hard for m in solved.get(n, ())}
    rows = [dict(model=m, solved=won(m), failed=sum(solved.get(n, {}).get(m) is False for n in hard)) for m in models]
    rows.sort(key=lambda r: (-len(r['solved']), r['model']))
    return dict(hard=sorted(hard), models=rows)


def build(folder, stills):
    path = folder / 'sims.json'
    tries = defaultdict(lambda: defaultdict(list))
    with (folder / 'results.csv').open() as f:
        for name, model, moves in csv.reader(f):
            tries[name][model].append(int(moves) if moves else None)
    fresh = score([])
    results = {name: score(sum(rows.values(), [])) for name, rows in tries.items()}

    clips = folder / 'clips.json'
    boxes = json.loads(clips.read_text()) if clips.exists() else {}
    # The JSON index is the sprite address, independent of the live tree.
    names = usable()
    size = 64
    atlas = Image.new('RGBA', (32 * size, ((len(names) + 31) // 32) * size))
    data = []
    for i, name in enumerate(names):
        title = importlib.import_module(f'sims.{name}.{name}').scene['title']
        data.append(dict(name=name, title=title, **results.get(name, fresh)))
        still = stills / (name + '.webp')
        if still.exists():
            with Image.open(still) as im:
                tile = thumbnail(im, size, boxes.get(name, {}).get('box'))
                atlas.paste(tile, (i % 32 * size, i // 32 * size))
    # Leave the last complete files readable while WebP is encoding.
    image = folder / '.atlas.webp'
    atlas.save(image, quality=80)
    image.replace(folder / 'atlas.webp')
    tmp = folder / '.sims.json'
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n')
    tmp.replace(path)
    board = folder / 'board.json'
    hard = json.loads(board.read_text())['hard'] if board.exists() else []
    ranking = leaderboard(tries, names, hard)
    board.write_text(json.dumps(ranking, indent=1) + '\n')
    goal = 100
    while goal < len(ranking['hard']):
        goal *= 10
    (folder / 'hard.json').write_text(json.dumps(dict(
        schemaVersion=1, label='benchmark tasks', message=f'{len(ranking["hard"])} · goal {goal}')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--stills', type=Path, help='default: FOLDER/stills')
    args = parser.parse_args()
    build(args.folder, args.stills or args.folder / 'stills')
