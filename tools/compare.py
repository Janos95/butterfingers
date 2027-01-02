"""Put four hand-picked moments from two local videos side by side.

    python -m tools.compare demo.mp4 out/film/NAME.mp4 --demo 0 1.8 2.3 3 --sim 0 8 10 12

Pick start, first contact, middle and end separately in each clip, in seconds.
The labels show decoded frame times. Keep the resulting PNG out of Git.
"""
import argparse
from io import BytesIO
import math
from pathlib import Path
import re
import subprocess

from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw, ImageFont


EVENTS = ('Start', 'First contact', 'Middle', 'End')
WIDTH, HEIGHT = 560, 315


def frame(path, seconds):
    # Keep the input timeline when seeking. Use the first frame at or after
    # the mark even on a variable-rate recording. Never repeat the final frame.
    time = f'{seconds:.6f}'
    filters = (f'select=gte(t\\,{time}),showinfo,'
               f'scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:reset_sar=1')
    cmd = [get_ffmpeg_exe(), '-nostdin', '-hide_banner', '-loglevel', 'info',
           '-ss', time, '-copyts', '-start_at_zero', '-i', str(path.resolve(strict=True)),
           '-map', '0:v:0', '-vf', filters, '-frames:v', '1', '-fps_mode', 'passthrough',
           '-c:v', 'png', '-f', 'image2pipe', '-']
    result = subprocess.run(cmd, capture_output=True)
    stamp = re.search(rb'Parsed_showinfo_.*?\bn:\s*0\s+pts:.*?pts_time:([\d.eE+-]+)', result.stderr)
    if result.returncode or not result.stdout or not stamp:
        raise ValueError(f'Cannot read a frame at {time} s in {path.name}. Check the clip and its duration.')
    with Image.open(BytesIO(result.stdout)) as image:
        return image.convert('RGB'), float(stamp[1])


def compare(demo, sim, demo_times, sim_times):
    sheet = Image.new('RGB', (2*WIDTH, len(EVENTS)*(HEIGHT+36)), '#15181d')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for col, (path, times, label) in enumerate(((demo, demo_times, 'Demo'), (sim, sim_times, 'Sim'))):
        if (len(times) != len(EVENTS) or not all(math.isfinite(t) and t >= 0 for t in times)
                or any(b <= a for a, b in zip(times, times[1:]))):
            raise ValueError(f'{label} needs four nonnegative times in chronological order.')
        last = -1
        for row, (event, t) in enumerate(zip(EVENTS, times)):
            image, stamp = frame(path, t)
            if stamp <= last:
                raise ValueError(f'{label} needs distinct frames. Check the mark for {event}.')
            last = stamp
            x, y = col*WIDTH, row*(HEIGHT+36)
            draw.text((x+12, y+7), f'{event}  /  {label}  {stamp:.3f} s', font=font, fill='white')
            sheet.paste(image, (x+(WIDTH-image.width)//2, y+36+(HEIGHT-image.height)//2))
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('recording', type=Path)
    parser.add_argument('film', type=Path)
    for name in ('--demo', '--sim'):
        parser.add_argument(name, type=float, nargs=4, required=True, metavar=('START', 'CONTACT', 'MIDDLE', 'END'))
    parser.add_argument('--out', type=Path, default=Path('out/compare.png'))
    args = parser.parse_args()
    try:
        image = compare(args.recording, args.film, args.demo, args.sim)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('xb') as f:
            image.save(f, 'PNG')
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(args.out)


if __name__ == '__main__':
    main()
