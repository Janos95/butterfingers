"""The robot as an MCP server: tools look, move, grip, done over HTTP, one address per try. The address fixes task and start; the program that calls knows neither, and never sees the rule or its checks.

    s = Server();  a = Attempt(sim, slug, folder);  url = s.add(a);  ... a program plays ...;  a.over, a.result();  s.drop(a)

Real time: the seconds between a reply and the next call pass in the sim before that call is carried out (`sim.wait`), the first call starts the clock. After SECONDS the try ends.
The try ends as soon as the task is solved. A `done` before that is answered with "Not finished.", never with what is missing, and the try goes on."""
import base64
import collections
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import secrets
import threading
import time

import numpy as np
from PIL import Image


SECONDS = 900                                            # of the sim's clock: thinking and moving
VIEWS = dict(ext='Outside view', wrist='Wrist view', left_wrist='Left wrist view', right_wrist='Right wrist view')
took = collections.deque(maxlen=20000)                   # (when, how long) of the calls in the sims
OVER = 'The attempt is over. Do not call the robot again.'
SOLVED = 'The task is solved. '+OVER
NUMBER = dict(type='number')
TOOLS = [
    dict(name='look', description='Both camera pictures, the state of the arm and the facts about the robot, as they are now. Does not move the arm.', inputSchema=dict(type='object', properties={}, additionalProperties=False)),
    dict(name='move', description='Move the hand through 1 to 6 waypoints. Each is [dx, dy, dz, droll, dpitch, dyaw] in mm and degrees, relative to the pose of the hand at the start of this move: +X right and +Y down in the wrist picture, +Z forward along the fingertips.',
         inputSchema=dict(type='object', properties=dict(waypoints=dict(type='array', minItems=1, maxItems=6, items=dict(type='array', minItems=6, maxItems=6, items=NUMBER))), required=['waypoints'], additionalProperties=False)),
    dict(name='grip', description='Set the opening of the jaws in millimetres: 0 = closed, 80 = fully open.', inputSchema=dict(type='object', properties=dict(width_mm=NUMBER), required=['width_mm'], additionalProperties=False)),
    dict(name='done', description='Say that the task is complete and things are at rest. If the task is not finished yet, the answer says so, and the attempt goes on.', inputSchema=dict(type='object', properties={}, additionalProperties=False)),
]


def bilateral(tool, description):
    value, = tool['inputSchema']['properties'].values()
    return dict(name=tool['name'], description=description,
                inputSchema=dict(type='object', properties=dict(left=value, right=value),
                                 minProperties=1, additionalProperties=False))


PAIR_TOOLS = [
    dict(TOOLS[0], description='Show the outside view, both wrist views, both arm states and the robot limits.'),
    bilateral(TOOLS[1], 'Move either hand or both together. Give each hand 1 to 6 waypoints [dx, dy, dz, droll, dpitch, dyaw] in mm and degrees relative to its starting pose. +X right and +Y down in its wrist view, +Z forward along its fingertips.'),
    bilateral(TOOLS[2], 'Set either or both jaw openings together in millimetres. 0 = closed, 80 = fully open.'),
    TOOLS[3],
]


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x.item() if hasattr(x, 'item') else x


def number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def action(tool, args, arms=1):
    """The action as the sim reads it (a plain dict); ValueError says what is wrong with the arguments."""
    if tool in ('look', 'done'):
        return dict(kind=tool)
    if arms == 2 and tool in ('move', 'grip'):
        if not args or set(args)-{'left', 'right'}:
            raise ValueError('Provide left, right, or both.')
        key = 'waypoints' if tool == 'move' else 'width_mm'
        out = dict(kind=tool)
        for side, value in args.items():
            try:
                action(tool, {key: value})
            except ValueError as err:
                raise ValueError(f'{side} {err}') from err
            out[side] = value
        return out
    if tool == 'grip':
        w = args.get('width_mm')
        if not number(w) or not 0 <= w <= 80:
            raise ValueError(f'width_mm must be a number of millimetres from 0 to 80, not {json.dumps(w)}')
        return dict(kind='grip', width_mm=w)
    if tool == 'move':
        w = args.get('waypoints')
        if not isinstance(w, list) or not 1 <= len(w) <= 6 or not all(isinstance(p, list) and len(p) == 6 and all(map(number, p)) for p in w):
            raise ValueError(f'waypoints must be a list of 1 to 6 waypoints, each a list of 6 numbers [dx, dy, dz, droll, dpitch, dyaw], for example [[10, -5, 40, 0, 2, 0]], not {json.dumps(w)[:300]}')
        return dict(kind='move', waypoints=w)
    raise ValueError(f'there is no tool {tool}, only look, move, grip and done')


class Attempt:
    """One try of one task."""

    def __init__(self, sim, slug, to):
        to.mkdir(parents=True, exist_ok=True)
        self.sim, self.slug, self.to, self.lock = sim, slug, to, threading.RLock()
        self.obs, = sim.reset()
        if not any(np.asarray(im).any() for _, im in self.obs['images']):
            raise RuntimeError('the first pictures are all black')
        spec = sim.spec
        self.task = spec['task'].strip().rstrip('.')
        self.arms = spec['arms']
        robot = {k: spec[k] for k in ('embodiment', 'arms', 'dof', 'jaw_mm', 'cameras') if k in spec}
        if spec.get('gripper'):
            robot['gripper'] = spec['gripper']
        if spec.get('joint_limits_deg'):
            robot['joint_limits_deg'] = spec['joint_limits_deg']
        self.robot = json.dumps(robot, separators=(',', ':'))
        self.t0, self.said, self.now, self.k, self.over, self.fault = time.time(), None, 0., 0, None, None       # said: when the last reply went out; k: calls that were carried out
        self.acts, self.calls, self.heard, self.slow = [], [], [], 0.          # heard: every call of the program: its number, what was wrong with it, or `late`
        self.last, self.refused = dict(success=False), []             # refused: every `done` that came too early, and the checks that did not hold: for us, the program is not told
        self.course = open(to/'turns.jsonl', 'w')
        self.write(dict(turn=0, **self.where()))
        self.keep(self.obs['images'], 0)

    def where(self):
        shape = self.sim.shape()[0]
        return dict(lie=self.sim.lie()[0], **dict(shape=shape) if shape else {})             # shape: the nodes of cloth and cables, in mm

    def write(self, d):
        print(json.dumps(clean(d)), file=self.course, flush=True)

    def keep(self, images, k):
        for cam, im in images or []:
            Image.fromarray(np.asarray(im)).save(self.to/f'{k:02}_{cam}.jpg', quality=92)

    def state(self):
        return json.dumps(self.obs['state'], separators=(',', ':'))

    def verdict(self):
        return SOLVED if self.over.startswith('solved') else OVER

    def reply(self, images, tool):
        out, no = [], 'Not finished.\n' if self.refused and self.refused[-1]['turn'] == self.k else ''
        for cam, im in images or []:
            b = io.BytesIO()
            Image.fromarray(np.asarray(im)).save(b, 'PNG')
            out += [dict(type='text', text=f'{VIEWS[cam]}:'), dict(type='image', mimeType='image/png', data=base64.b64encode(b.getvalue()).decode())]
        return out+[dict(type='text', text=self.verdict() if self.over else f'{no}State: {self.state()}'+f'\nRobot: {self.robot}'*(tool == 'look'))]

    def call(self, tool, args):
        """What a program gets for a call: (content, is it an error). Wrong arguments cost nothing but time."""
        came = time.time()
        with self.lock:
            if self.over:
                self.heard.append('late')
                return [dict(type='text', text=self.verdict())], False
            try:
                act = action(tool, args if isinstance(args, dict) else {}, self.arms)
            except ValueError as x:
                self.heard.append(str(x))
                return [dict(type='text', text=str(x))], True
            self.heard.append(self.k+1)
            try:
                return self.reply(self.do(act, max(0., came-self.said) if self.said else 0.), tool), False
            except Exception as x:                       # the sims, not the program
                self.fault, self.over = x, 'fault'
                return [dict(type='text', text=OVER)], False
            finally:
                self.said = time.time()

    def answered(self):
        with self.lock:
            self.said = time.time()

    def do(self, act, think):
        """`think` seconds pass, then the action. Returns the pictures."""
        with self.lock:
            t, was, self.k, kind = time.time(), self.state(), self.k+1, act['kind']
            (seen,), (info,) = self.sim.wait(max(0., min(think, SECONDS-self.now)))
            self.now, meanwhile, robot = info['time'], info['done'], 0.
            if self.now >= SECONDS and not meanwhile:
                return self.end('out of time', act, think, was)
            if kind == 'look' and not meanwhile:
                (seen,), info = self.sim.observe([0]), self.last
            elif not meanwhile:
                (seen,), (info,) = self.sim.step([act])
                robot, self.now = info['time']-self.now, info['time']
            if kind != 'look' or meanwhile:
                self.last = info
                if info['done']:
                    self.over = ('solved while thinking' if meanwhile else 'solved') if info['success'] else 'broke'
            images = info.pop('last', None) or (seen and seen['images'])
            self.obs = seen or self.obs
            if kind == 'done' and not self.over:
                self.refused.append(dict(turn=self.k, time=self.now, failed=[c for c, v in info['checks'].items() if v is False]))
            self.note(act, None if meanwhile else act, think, robot, was, time.time()-t)
            self.keep(images, self.k)
            return images

    def note(self, act, carried, think, robot, was, sec):
        self.slow += sec
        took.append((time.time(), sec))
        self.acts.append(act)
        self.calls.append(dict(think=round(think, 2), robot=round(robot, 2)))
        self.write(dict(turn=self.k, state=was, act=carried, reply=act, think=think, time=self.now, after=self.state(), info=self.last, **self.where()))

    def end(self, why, act=None, think=0., was=None):
        """The try ends without the program: it ran out of time or stopped calling. The same pause as after `done`, then the rule is asked."""
        with self.lock:
            if self.over:
                return None
            done = dict(kind='done')
            (seen,), (info,) = self.sim.step([done])
            self.last, self.over, images = info, 'solved in the pause' if info['success'] else why, info.pop('last', None) or (seen and seen['images'])
            self.note(done if act is None else act, None, think, 0., was or self.state(), 0.)
            self.keep(images, self.k)
            return images

    def late(self):
        """Ends the try if its time runs out while the program thinks."""
        with self.lock:
            if self.said and not self.over and self.now+time.time()-self.said > SECONDS:
                self.do(dict(kind='look'), SECONDS)

    def result(self):
        self.course.close()
        last, moves = self.last, [a for a in self.acts if a['kind'] != 'look']
        return clean(dict(slug=self.slug, success=bool(last['success']), turns=len(moves), looks=len(self.acts)-len(moves), ended=self.over,
                          wrong_done=len(self.refused), refused=self.refused, parse_errors=sum(isinstance(h, str) and h != 'late' for h in self.heard), heard=self.heard, task=self.task, actions=self.acts, info={x: last.get(x) for x in ('checks', 'ticks', 'broke', 'force', 'lost', 'crossed')},
                          seconds=round(self.now, 1), thinking=round(sum(c['think'] for c in self.calls), 1), robot=round(sum(c['robot'] for c in self.calls), 1), sec=round(time.time()-self.t0), sim_sec=round(self.slow, 1), use=self.calls))


class Server:
    def __init__(self):
        self.there = {}
        there = self.there

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def send(self, code, d=None):
                b = json.dumps(d).encode() if d is not None else b''
                self.send_response(code)
                if b:
                    self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(b)))
                self.end_headers()
                self.wfile.write(b)
                self.wfile.flush()

            def do_GET(self):                            # no stream of messages from the server
                self.send(405)

            do_DELETE = do_GET

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
                attempt = there.get(self.path.strip('/'))
                if not attempt:
                    return self.send(404)
                try:
                    m = json.loads(body)
                except ValueError:
                    return self.send(400)
                if not isinstance(m, dict) or 'id' not in m or 'method' not in m:            # a notification or an answer
                    return self.send(202)
                what, p, r, e, asked = m['method'], m.get('params') or {}, {}, None, False
                if what == 'initialize':
                    r = dict(protocolVersion=p.get('protocolVersion', '2025-06-18'), capabilities=dict(tools={}), serverInfo=dict(name='robot', version='1'))
                elif what == 'tools/list':
                    r = dict(tools=PAIR_TOOLS if attempt.arms == 2 else TOOLS)
                elif what == 'tools/call':
                    asked = True
                    content, bad = attempt.call(p.get('name'), p.get('arguments') or {})
                    r = dict(content=content, isError=bad)
                elif what != 'ping':
                    e = dict(code=-32601, message=f'no method {what}')
                self.send(200, dict(jsonrpc='2.0', id=m['id'], **(dict(error=e) if e else dict(result=r))))
                if asked:
                    attempt.answered()

            def log_message(self, *_):
                pass

        class Http(ThreadingHTTPServer):
            daemon_threads, request_queue_size = True, 512

            def handle_error(self, *_):                  # a program that was ended in the middle of a call
                pass
        self.http = Http(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def add(self, attempt):
        key = secrets.token_hex(12)
        self.there[key] = attempt
        return f'http://127.0.0.1:{self.http.server_port}/{key}'

    def drop(self, attempt):
        for k in [k for k, a in self.there.items() if a is attempt]:
            del self.there[k]
