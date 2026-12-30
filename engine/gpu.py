"""Coordinate GPU access among processes running simulations."""
import fcntl
import functools
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time


GPU = os.environ.get('MESH_GPU', '')                      # with several trainers on a machine: the card of this one, with a sharing daemon of its own
MPS = Path(f'/tmp/mesh-{os.getuid()}/mesh-mps{GPU and "-gpu"+GPU}')

SEATS, TOLD, TAKING = [], [], threading.Lock()           # locks held by this process; many sims of one process open at once and must not take a place each
ALONE = threading.Event()                                # set when nobody wants this process's sims any more (engine/host.py): it stops waiting for a place


@functools.cache
def cpu():
    """Identify the built library before contacting the driver or the sharing daemon."""
    from .bindings import built
    return b'mesh_cpu_backend' in Path(os.environ.get('MESH_LIB') or built()).read_bytes()


def card():
    """This trainer's card by its fixed name. Numbers do not do: under a daemon that has one of four cards CUDA counts 1, PyTorch asks the driver, counts 4 and stops."""
    if cpu():
        return ''
    names = subprocess.run(['nvidia-smi', '-i', GPU, '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=60, check=True).stdout.split()
    return names[0]


def share():
    """Start NVIDIA's sharing daemon where there is none, for this process and the sims it starts: only then do kernels
    of several processes run at the same time. Call it before anything touches the GPU. False: not possible here, they take turns."""
    if cpu():
        return False
    mine = {'CUDA_VISIBLE_DEVICES': card()} if GPU else {}
    if not (MPS/'control').exists():
        MPS.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(['nvidia-cuda-mps-control', '-d'], env=dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=str(MPS), CUDA_MPS_LOG_DIRECTORY=str(MPS), **mine),
                           check=True, capture_output=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return False
    if GPU:                                              # daemon and clients name the same card
        os.environ.update(mine)
        os.environ['CUDA_MPS_PIPE_DIRECTORY'] = str(MPS)
    os.environ.setdefault('CUDA_MPS_PIPE_DIRECTORY', str(MPS))
    return True


def seat():
    """At most as many replays at a time as MPS/slots says; one place per process, given back when it ends."""
    if cpu() or SEATS or os.environ.get('MESH_FIRST') or not (MPS/'slots').exists():       # MESH_FIRST: does not queue
        return True
    with TAKING:
        for i in range(0 if SEATS else int((MPS/'slots').read_text())):
            f = open(MPS/f'seat{i}', 'w')
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                continue
            SEATS.append(f)
            break
        return bool(SEATS)


def takers():
    """The processes that hold the places on the card."""
    if cpu():
        return []
    seats = {f.stat().st_ino for f in MPS.glob('seat*')}
    locks = [x.split() for x in Path('/proc/locks').read_text().splitlines()]
    return sorted({int(x[4]) for x in locks if x[1] == 'FLOCK' and int(x[5].split(':')[2]) in seats})


def wait(most=float('inf')):
    """Until this process has a place on the card, at most so many seconds. After 10 it says once who has them."""
    start = time.monotonic()
    while not seat():
        waited = time.monotonic()-start
        if waited > most:
            raise RuntimeError('No place on the card became free')
        with TAKING:
            tell = waited > 10 and not TOLD
            if tell:
                TOLD.append(True)
        if tell:
            print(f'Process {os.getpid()} is waiting for a place on the card, taken by process', ', '.join(map(str, takers())), file=sys.stderr, flush=True)
        if ALONE.wait(4+2*random.random()):
            raise RuntimeError('nobody waits for this sim any more')


def patient(*args, minutes=180, **kw):
    """An Engine, however long the GPU is busy or its memory full: others use the card too."""
    from . import Engine

    if cpu():
        return Engine(*args, **kw)
    wait(60*minutes)
    for k in range(minutes*6):
        free = int(subprocess.run(['nvidia-smi', *(['-i', GPU] if GPU else []), '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0])
        if free > 800:
            try:
                return Engine(*args, **kw)
            except RuntimeError as x:
                if 'out of memory' not in str(x):
                    raise
                own = re.fullmatch(r'0=(\d+)M', os.environ.get('CUDA_MPS_PINNED_DEVICE_MEM_LIMIT', ''))
                if own and free > int(own[1]):       # the card has room, this job does not: waiting would never end
                    raise RuntimeError(f'This job may use {int(own[1])/1024:g} GB of the GPU and needs more: raise the MPS memory limit') from x
        if not k:
            print('Waiting for memory on the card', flush=True)
        time.sleep(6+8*random.random())
    raise RuntimeError('The GPU stayed full')
