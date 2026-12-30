"""Set lens blur and lamp strength and cache baked lighting."""
from pathlib import Path
import ctypes as C
import hashlib
import os
import threading
import time
import zipfile
import numpy as np


DIR = Path(os.environ.get('MESH_LIGHT_DIR') or Path(__file__).resolve().parent/'build/light')
GB = float(os.environ.get('MESH_LIGHT_GB') or 8)


def key(source, *what):
    """source: which engine bakes. what: arrays and plain values."""
    h = hashlib.sha256(source)
    for x in what:
        if isinstance(x, np.ndarray):
            h.update(f'{x.dtype}{x.shape}'.encode())
            h.update(np.ascontiguousarray(x))
        else:
            h.update(repr(x).encode())
        h.update(b'\0')
    return h.hexdigest()[:40]


def read(name, cells):
    """The light, (cells, 4), or None."""
    file = DIR/f'{name}.npz'
    try:
        with np.load(file) as z:
            if int(z['cells']) != cells:
                return None
            some, words = np.unpackbits(z['some'], count=cells*4).view(bool), z['words']
        out = np.zeros(cells*4, np.uint32)
        out[some] = words
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
        return None
    try:
        os.utime(file)                                   # used just now
    except OSError:
        pass
    return out.view(np.float32).reshape(cells, 4)


def write(name, light):
    """More than half of the numbers are zero (every triangle has a square of cells): only the others are kept, bit by bit."""
    cells, words = len(light), light.reshape(-1).view(np.uint32)
    some, tmp = words != 0, DIR/f'.{name}.{os.getpid()}-{threading.get_ident()}.tmp'
    try:
        DIR.mkdir(parents=True, exist_ok=True)
        with open(tmp, 'wb') as f:
            np.savez(f, cells=cells, some=np.packbits(some), words=words[some])
        os.replace(tmp, DIR/f'{name}.npz')
        trim()
    except OSError as x:                                 # a full disk must not stop a sim
        print(f'The light was not kept: {x}', flush=True)
        tmp.unlink(missing_ok=True)


def trim():
    files = []
    for p in DIR.iterdir():
        try:
            s = p.stat()
            if p.suffix == '.tmp' and time.time()-s.st_mtime > 3600:       # its process died
                p.unlink()
            elif p.suffix == '.npz':
                files.append((s.st_mtime, s.st_size, p))
        except FileNotFoundError:                        # another process was faster
            pass
    size = sum(f[1] for f in files)
    for _, n, p in sorted(files):
        if size <= GB*1e9:
            break
        p.unlink(missing_ok=True)
        size -= n


# Camera blur and relative lamp strength.


LOOK = dict(soft=.6, room=0., lamp=.3, key=3.)
PLAIN = dict(soft=0., room=0., lamp=1., key=1.)                   # sharp, lamps as modelled: what a tool puts into LOOK to compare with it


class Lens(C.Structure):
    _fields_ = [('soft', C.c_float), ('room', C.c_float), ('lamp', C.c_float)]


def balance(strong, lights, work):
    """The lamps, changed in place. work: where the hand works."""
    if len(lights) and strong != 1:
        d = lights[:, :3]-work
        gives = lights[:, 5:8].mean(1)*lights[:, 3]*lights[:, 4]*np.maximum(d[:, 2], 0)**2/(d**2).sum(1)**2       # on a level surface at the work
        if gives.sum() > 0:
            new = np.where(np.arange(len(gives)) == gives.argmax(), strong, 1.)
            lights[:, 5:8] *= (new*gives.sum()/(new*gives).sum())[:, None]
