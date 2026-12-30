"""Host a single task on a temporary local MCP endpoint."""
import argparse
import json
import re
from pathlib import Path
from tempfile import mkdtemp
import time

from engine.host import Host
from tools.tasks import usable
from play.server import Attempt, Server


PROMPT = (Path(__file__).parent/'prompt.md').read_text().strip()


def prompt_for(task, arms):
    """Select the one-arm or two-arm wording before inserting the task verbatim."""
    return re.sub(r'\{\{([^|]*)\|([^}]*)\}\}', lambda m: m[arms], PROMPT).replace('{task}', task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene')
    args = parser.parse_args()
    if args.scene not in usable():
        parser.error('unknown scene, run python -m tools.tasks for names')
    Path('out').mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix=args.scene + '-', dir='out'))
    print(f'Loading {args.scene} · {folder}', flush=True)
    with Host(1) as host:
        sim = host.open(args.scene, size=(1024, 1024), arm=True, go_on=True, clock=True)
        attempt = Attempt(sim, args.scene, folder)
        server = Server()
        try:
            prompt = prompt_for(attempt.task, attempt.arms)
            (folder/'prompt.txt').write_text(prompt + '\n')
            print(f'Connect robot to {server.add(attempt)}\n\n{prompt}\n', flush=True)
            try:
                while not attempt.over:
                    time.sleep(.25)
                    attempt.late()
            except KeyboardInterrupt:
                attempt.end('stopped')
            if attempt.fault:
                raise attempt.fault
            with attempt.lock:
                result = attempt.result()
                (folder/'try.json').write_text(json.dumps(result, indent=2) + '\n')
                print(f'{attempt.over} · {folder}')
        finally:
            server.drop(attempt)
            server.http.shutdown()
            server.http.server_close()


if __name__ == '__main__':
    main()
