"""One call to a running `python -m play`, for agents that cannot add an MCP server.

    python -m play.call URL look
    python -m play.call URL move '{"waypoints": [[0, 0, 40, 0, 0, 0]]}'
    python -m play.call URL grip '{"width_mm": 20}'

Prints the answer and where its pictures are.
"""
import base64
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen


def call(url, tool, args):
    body = dict(jsonrpc='2.0', id=1, method='tools/call', params=dict(name=tool, arguments=args))
    with urlopen(Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})) as reply:
        return json.load(reply)['result']['content']


if __name__ == '__main__':
    url, tool, *args = sys.argv[1:]
    folder = Path('out')/f'seen-{url[-6:]}'
    folder.mkdir(parents=True, exist_ok=True)
    for part in call(url, tool, json.loads(args[0]) if args else {}):
        if part['type'] == 'text':
            print(part['text'])
        else:
            picture = folder/f'{len(list(folder.iterdir())):03}.png'
            picture.write_bytes(base64.b64decode(part['data']))
            print(picture)
