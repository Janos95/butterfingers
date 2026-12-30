"""Share a GPU process across independent simulation clients.

    with Host() as host:
        sim = host.open('cup_microwave', 8, arm=True)      # 8 copies of one sim (engine/batch.py, Group). Does not wait: several get ready at once
        sim.spec; seen = sim.reset()
        seen, info = sim.step([{'kind': 'grip', 'width_mm': 0}, None, ...])  # from many threads: each call returns as soon as its own copies are through
        sim.close(keep=True)                                        # it stays open for the next open() of the same sim; keep=False: closed now

A few processes share all sims, because the arm's arithmetic is Python and one process computes one arm at a time. In its process every sim has a thread of its own.

A process that dies takes all its sims along: their calls raise Died, and whoever plays begins those tries again from the same start. Every death is told, with the sims that were
playing in it. A sim that played in OUT deaths is refused from then on, and more than HOUR deaths within an hour end the run (TooManyDeaths)."""
from concurrent.futures import Future
import ctypes
import gc
import os
from pathlib import Path
import pickle
import queue
import subprocess
import sys
import threading
import time
import traceback

from engine.gpu import cpu

ROOT = Path(__file__).resolve().parents[1]
PROCESSES = 4
STRIDE = 20                                              # ticks between looks at what else was asked
OUT, HOUR, ONCE = 3, 5, 30                               # deaths; deaths; s: processes that die within them died of one cause
QUEUES = 104                                             # of the 120 to the card that NVIDIA's sharing daemon has for all programs together; the rest is for the model. At most 32 a process. Few make sims wait for each other
CALLS = 'reset', 'step', 'wait', 'lie', 'shape', 'push', 'observe'


class Died(RuntimeError):
    """The process of this sim died. The try can be played again from its start."""


class TooManyDeaths(RuntimeError):
    """Something is broken, no use in playing on."""


class Host:
    def __init__(self, processes=PROCESSES, most=None, log=None):
        """most: so many sims may be open at once, counting the kept ones; those are closed first, the one unused longest before the others. log: a file for what they print."""
        self.log = log
        self.most, self.running = most, [None]*processes
        self.lock, self.kept, self.deaths, self.broken, self.queues = threading.RLock(), {}, [], None, min(32, max(2, QUEUES//processes))      # kept: Sim -> what it was opened with, oldest first

    def open(self, name, n=1, **kw):
        key = name, n, repr(sorted(kw.items()))
        with self.lock:
            self.check(name)
            old = next((s for s, k in self.kept.items() if k == key and not s.process.dead), None)
            if old:
                del self.kept[old]
            sim = Sim(self, old.process, key, old) if old else None
        while self.most and self.kept and self.count()+(not old) > self.most:     # first make room on the card
            self.close_kept()
        if not sim:
            with self.lock:
                process = self.place(name)
                sim = Sim(self, process, key)
            sim.about = process.send(sim.number, 'open', name, n, kw)
        return sim

    def count(self):
        with self.lock:
            return sum(len(p.sims) for p in self.running if p and not p.dead)

    def place(self, name):
        """Prefer a free process, then one with fewer sims or the same recording."""
        some = [p for p in self.running if p and not p.dead]
        there = [p for p in some if any(s.name == name for s in p.sims.values())]
        if not any(not p.sims for p in some) and len(some) < len(self.running):
            k = next(i for i, p in enumerate(self.running) if not p or p.dead)
            self.running[k] = p = Process(self)
            return p
        return min(some, key=lambda p: len(p.sims)-2*(p in there))

    def check(self, name):
        if self.broken:
            raise TooManyDeaths(self.broken)
        if (times := sum(name in d['sims'] for d in self.deaths)) >= OUT:
            raise RuntimeError(f'{name} is refused: it played in {times} processes when they died')

    def close_kept(self):
        """Closes the kept sim that was unused longest, or else a process without sims. False: there is nothing to close."""
        with self.lock:
            sim = next(iter(self.kept), None)
            self.kept.pop(sim, None)
            idle = next((i for i, p in enumerate(self.running) if p and not p.sims), None) if sim is None else None
            process = self.running[idle] if idle is not None else None
            if process:
                self.running[idle] = None
        if sim:
            sim.close()
        elif process:
            process.close()
        return bool(sim or process)

    def room(self, card, main=4000):
        """Are so many MB of the card and of main memory free? Closes kept sims for it."""
        while min(free_card()-card, free_main()-main) < 0:
            if not self.close_kept():
                return False
        return True

    def memory(self):
        return memory({p.p.pid for p in self.running if p and not p.dead})

    def died(self, process, why):
        if 'busy or unavailable' in why and self.queues > 2:                     # it never got to the card: no death, others have the queues
            self.queues //= 2
            print(f'!!! {time.strftime("%H:%M:%S")} a process of the sims got no connection to the card, the next one asks for {self.queues} queues only', flush=True)
            return
        with self.lock:
            playing = sorted({s.name for s in process.sims.values() if s not in self.kept})
            for s in process.sims.values():
                self.kept.pop(s, None)
            now = time.time()
            if self.deaths and now-self.deaths[-1]['time'] < ONCE:
                d = self.deaths[-1]
                d.update(processes=d['processes']+1, sims=sorted({*d['sims'], *playing}))
            else:
                self.deaths.append(dict(time=now, why=why, processes=1, sims=playing))
            hour = sum(now-d['time'] < 3600 for d in self.deaths)
            out = [n for n in playing if sum(n in d['sims'] for d in self.deaths) == OUT]
            if hour > HOUR and not self.broken:
                self.broken = f'the processes of the sims died {hour} times within an hour, the last time: {why}'
        print(f'!!! {time.strftime("%H:%M:%S")} A PROCESS WITH SIMS DIED ({len(self.deaths)} deaths so far): {why}. In it played: {" ".join(playing) or "none"}', flush=True)
        if out:
            print(f'!!! REFUSED FROM NOW ON, they played in {OUT} deaths: {" ".join(out)}', flush=True)
        if 'CUDA: ' in why:                              # a fault reaches all programs that share the card's daemon: the others are ruined too, they only have not asked yet
            with self.lock:
                others = [p for p in self.running if p and p is not process]
            for p in others:
                p.fall(f'with the one next to it: {why}')

    def close(self):
        with self.lock:
            some, self.running, self.kept = [p for p in self.running if p], [None]*len(self.running), {}
        for p in some:
            p.close(wait=False)
        for p in some:
            p.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class Sim:
    """An open sim. Its calls are those of engine/batch.py, Group."""

    def __init__(self, host, process, key, old=None):
        self.host, self.process, self.key, (self.name, self.n, _) = host, process, key, key
        self.about = old and old.about
        self.number = old.number if old else process.next()
        process.sims[self.number] = self

    @property
    def spec(self):
        return self.about.result()                       # raises what went wrong when it was opened

    def __getattr__(self, what):
        if what not in CALLS:
            raise AttributeError(what)
        return lambda *a, **kw: self.call(what, *a, **kw)

    def call(self, what, *a, **kw):
        self.spec
        return self.process.send(self.number, what, *a, **kw).result()

    def close(self, keep=False):
        """Waits until its memory is free. Calls that are still open fail."""
        with self.host.lock:
            if self.process.dead or self.process.sims.get(self.number) is not self:          # gone with its process, or closed before
                return
            if keep and self.about.done() and not self.about.exception():
                self.host.kept[self] = self.key
                return
        try:
            self.process.send(self.number, 'close').result()
        except Died:
            pass
        with self.host.lock:
            self.process.sims.pop(self.number, None)


class Process:
    """This side of a process with sims: (number of the call, number of the sim, what, arguments) goes in, (number of the call, good, value) comes out."""

    def __init__(self, host):
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get('PYTHONPATH', '')]))
        if not cpu():                                    # the CPU renderer needs the caller's thread pool size
            env['OMP_NUM_THREADS'] = '1'
        env.setdefault('MALLOC_ARENA_MAX', '2')          # many threads: without it each keeps main memory of its own
        env['CUDA_DEVICE_MAX_CONNECTIONS'] = str(host.queues)
        if os.environ.get('MESH_GPU_SHARE'):             # percent of the GPU's threads; CUDA reserves stack for every thread a process may use
            env['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = os.environ['MESH_GPU_SHARE']
        self.p = subprocess.Popen([sys.executable, '-B', '-m', 'engine.host'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=host.log, env=env, cwd=ROOT)
        self.host, self.sims, self.dead, self.ending, self.why = host, {}, False, False, ''        # dead: takes no calls any more
        self.lock, self.asked, self.count, self.numbers = threading.Lock(), {}, 0, 0
        self.reader = threading.Thread(target=self.listen, daemon=True)
        self.reader.start()

    def next(self):
        self.numbers += 1
        return self.numbers

    def send(self, sim, what, *a, **kw):
        answer = Future()
        with self.lock:
            if self.dead:
                raise Died(self.why)
            self.count += 1
            self.asked[self.count] = answer
            try:
                pickle.dump((self.count, sim, what, a, kw), self.p.stdin, -1)
                self.p.stdin.flush()
            except (OSError, ValueError):                # its end is on the way: listen() answers
                pass
        return answer

    def listen(self):
        said = ''
        try:
            while True:
                i, good, value = pickle.load(self.p.stdout)
                if not i:                                # its last words
                    said = value
                    continue
                with self.lock:
                    answer = self.asked.pop(i, None)
                if answer:
                    answer.set_result(value) if good else answer.set_exception(RuntimeError(value))
        except Exception as x:                           # the end of its output, mostly
            try:
                code = self.p.wait(10)
            except subprocess.TimeoutExpired:
                code = 'still there'
            why = said or f'it ended without a word ({code}, {type(x).__name__})'
        self.over(why)

    def over(self, why):
        with self.lock:
            if self.why:
                return
            self.why = f'its process died: {why}'
        if not self.ending:
            self.host.died(self, why)                    # first told, then felt: whoever opens a sim now meets the new count
        with self.lock:
            self.dead = True
            left, self.asked = self.asked, {}
        for answer in left.values():
            answer.set_exception(Died(self.why))

    def fall(self, why):
        """It is ruined and does not know yet: told to end, and nobody waits for it. Never killed: that could bring down who else uses the card."""
        self.over(why)
        self.close(wait=False)

    def close(self, wait=True):
        self.ending = True
        try:
            self.p.stdin.close()
        except OSError:
            pass
        if wait:
            try:
                self.p.wait(120)
            except subprocess.TimeoutExpired:
                self.p.terminate()
            self.reader.join(20)


def memory(pids):
    """MB of the card, as its driver counts them, and MB of main memory that these processes hold."""
    if cpu():
        if not pids:
            return 0, 0
        rss = subprocess.run(['ps', '-o', 'rss=', '-p', ','.join(map(str, pids))], capture_output=True, text=True).stdout
        return 0, round(sum(map(int, rss.split()))/1024)
    rows = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.splitlines()
    return sum(int(r.split(',')[1]) for r in rows if int(r.split(',')[0]) in pids), round(sum(int(open(f'/proc/{p}/statm').read().split()[1]) for p in pids)*4096/2**20)


def free_card():
    """MB"""
    if cpu():
        return free_main()
    gpu = os.environ.get('MESH_GPU', '')
    return int(subprocess.run(['nvidia-smi', *(['-i', gpu] if gpu else []), '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True).stdout.split()[0])


def free_main():
    """MB"""
    if sys.platform == 'darwin':
        rows = subprocess.check_output(['vm_stat'], text=True).splitlines()
        pages = sum(int(l.split()[2].rstrip('.')) for l in rows if l.startswith(('Pages free:', 'Pages inactive:')))
        return pages*os.sysconf('SC_PAGE_SIZE')//2**20
    return next(int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemAvailable'))//1024


# ---- the other side: the process with the sims
def ruined(x):
    """Does CUDA answer every further call of this process with an error? Only a full card is no harm."""
    return 'CUDA: ' in str(x) and 'out of memory' not in str(x)


class Room(threading.Thread):
    """One sim and its calls. Turns of different copies overlap: the group moves all that have ticks ahead, and answers each turn when its copies arrive. Everything else waits for
    the open turns, but `close` ends them."""

    def __init__(self, house, make):
        super().__init__(daemon=True)
        self.house, self.make, self.calls, self.group = house, make, queue.Queue(), None

    def open(self, name, n, kw):
        self.group = self.make(name, n, **kw)
        return self.group.spec

    def answer(self, i, f, *a, **kw):
        try:
            r = i, True, f(*a, **kw)
        except Exception as x:
            if ruined(x):
                return self.house.ruin(x)                # no answer: the end of the process is one
            traceback.print_exc()                        # the caller gets one line, the log all of it
            r = i, False, f'{type(x).__name__}: {x}'
        if not r[1] and self.group is None:              # it did not open: what it took of the card is free only when nothing holds the engine any more
            gc.collect()
        self.house.say(r)

    def run(self):
        def fail(x):
            raise x

        turns, held, last = {}, None, None               # held: a call that waits for the open turns; last: the number of the call `close`, 0 without one
        while not self.house.ruined.is_set():
            while last is None and held is None and (not turns or not self.calls.empty()):
                i, what, a, kw = self.calls.get()
                if what == 'close':
                    last = i
                elif what == 'step' and self.group:
                    try:
                        turns[i] = self.group.begin_turn(*a)
                    except Exception as x:
                        self.answer(i, fail, x)
                else:
                    held = i, what, a, kw
            if last is not None:
                break
            for i in [i for i, t in turns.items() if self.group.settled(t)]:
                self.answer(i, self.group.end_turn, turns.pop(i))
            if turns:
                try:
                    self.group.advance(STRIDE)
                except Exception as x:
                    for i in list(turns):
                        turns.pop(i)
                        self.answer(i, fail, x)
            elif held:
                (i, what, a, kw), held = held, None
                self.answer(i, *((self.open, *a) if what == 'open' else (getattr(self.group, what), *a)), **kw)
        if self.house.ruined.is_set():                   # nobody gets an answer any more: the process ends
            return
        for i in turns:
            self.answer(i, fail, RuntimeError('the sim was closed'))
        self.answer(last, self.shut) if last else self.shut()

    def shut(self):
        group, self.group = self.group, None
        if group:
            group.close()
        del group
        gc.collect()
        try:
            ctypes.CDLL(None).malloc_trim(0)             # main memory goes back to the computer
        except AttributeError:
            pass


class House:
    """The sims of this process."""

    def __init__(self, make):
        self.make, self.rooms, self.lock, self.ruined, self.last = make, {}, threading.Lock(), threading.Event(), ''
        self.out = os.fdopen(os.dup(1), 'wb')
        os.dup2(2, 1)                                    # prints go to stderr

    def say(self, r):
        data = pickle.dumps(r, -1)
        with self.lock:
            self.out.write(data)
            self.out.flush()

    def ruin(self, x):
        with self.lock:
            first, self.last = not self.last, self.last or f'{type(x).__name__}: {x}'
        if first:
            self.say((0, False, f'{self.last} (first met by {next((r.name for r in self.rooms.values() if r is threading.current_thread()), "?")})'))
            self.ruined.set()
            for r in list(self.rooms.values()):          # those that wait for calls
                r.calls.put((0, 'close', (), {}))
            threading.Thread(target=self.leave).start()

    def leave(self):
        """All rooms stop between two calls: a process that ends in the middle of its work can take the card's sharing daemon down."""
        end = time.monotonic()+10
        for r in list(self.rooms.values()):
            r.join(max(0, end-time.monotonic()))
        os._exit(3)

    def serve(self):
        while True:
            try:
                i, sim, what, a, kw = pickle.load(sys.stdin.buffer)
            except EOFError:
                break
            if what == 'open':
                self.rooms[sim] = room = Room(self, self.make)
                room.name = a[0]
                room.start()
            if sim not in self.rooms:
                self.say((i, False, 'RuntimeError: the sim was closed'))
                continue
            self.rooms[sim].calls.put((i, what, a, kw))
            if what == 'close':
                del self.rooms[sim]
        from engine import ALONE
        ALONE.set()                                      # who still waits for a place on the card gives up
        for r in self.rooms.values():
            r.calls.put((0, 'close', (), {}))
        for r in self.rooms.values():
            r.join()


if __name__ == '__main__':
    from engine.batch import Group
    House(Group).serve()
