"""Run a fixed list of MCP calls with zero thinking time, without drawing replies."""
import numpy as np

from engine.batch import Group
from play.server import SECONDS, action


class Solution(Group):
    def __init__(self, e, first):
        self.name, self.base, self.jaw_max = e.sim.__name__, None, .08
        self.setup(e, first, True, True)

    def observe(self, copies):
        return [None]*self.n

    def play(self, calls, at_reset=None):
        """Copy zero plays as written. The next three shift the first move by .02 mm along one wrist axis each."""
        self.reset(at_reset=at_reset)
        self.calls, last, shifted = [], [None]*self.n, False
        for call in calls:
            self.calls.append(call)
            act = action(call['name'], call['arguments'], self.arms)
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
                    actions.append(dict(kind='move', **{key: (offset+v).tolist() for key, v in act.items() if key != 'kind'}))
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
