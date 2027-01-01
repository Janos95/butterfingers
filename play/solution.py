"""Run a fixed list of MCP calls with zero thinking time, without drawing replies."""
import numpy as np

from engine.batch import DONE, GRIP, SETTLE, Group
from engine.motion import SHORT
from play.server import SECONDS, action
from tools.run import Progress


def estimate(call):
    """Ticks until the call is planned. Timing and settling are exact for the part already replayed."""
    a = call['arguments']
    if call['name'] == 'move':
        n = max(len(a.get(key, ())) for key in ('waypoints', 'left', 'right'))
        return round(n*100/a['hz']) if a.get('hz') else n*SHORT
    return {'done': DONE+SETTLE, 'grip': GRIP+SETTLE}.get(call['name'], 0)


class Solution(Group):
    def __init__(self, e, first):
        self.name, self.base, self.jaw_max = e.sim.__name__, None, .08
        self.clock, self.progress = True, None
        self.setup(e, first, True, True)

    def observe(self, copies):
        return [None]*self.n

    def advance(self, most=None):
        super().advance(most)
        if self.progress is None:
            return
        end = max(t+max(map(len, p), default=0) for t, p in zip(self.time, self.ahead))
        self.progress.update(max(self.time), end+self.remaining)

    def play(self, calls, at_reset=None, ticks=None):
        """Copy zero plays as written. The next three shift the first move by .02 mm along one wrist axis each."""
        self.reset(at_reset=at_reset)
        self.progress = Progress()
        self.remaining = ticks if ticks is not None else sum(map(estimate, calls)) if isinstance(calls, list) else 0
        self.calls, last, shifted = [], [None]*self.n, False
        for call in calls:
            self.calls.append(call)
            act = action(call['name'], call['arguments'], self.arms)
            self.remaining = max(0, self.remaining-estimate(call))
            if act['kind'] == 'look':
                continue
            actions, expired = [], []
            for k in range(self.n):
                if self.over[k]:
                    actions.append(None)
                elif self.time[k] >= 100*SECONDS:
                    expired.append(k)
                    actions.append(dict(kind='done'))  # the server's final pause
                elif k and act['kind'] == 'move' and not shifted:
                    offset = .02*np.eye(6)[k-1]
                    shifted_act = act.copy()
                    for key in ('waypoints', 'left', 'right'):
                        if key in act:
                            shifted_act[key] = [(offset+p[:6]).tolist()+p[6:] for p in act[key]]
                    actions.append(shifted_act)
                else:
                    actions.append(act)
            shifted |= act['kind'] == 'move'
            _, info = self.step(actions)
            for k, result in enumerate(info):
                if result:
                    last[k] = result
            for k in expired:
                self.over[k] = True
            if all(self.over):
                break
        if not all(last):
            raise ValueError('empty solution')
        return last
