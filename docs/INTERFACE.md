# Batch simulation interface (`engine.host.Host` and `engine.batch.Group`)

Use many copies of many sims on one GPU through `engine.host.Host` (no wall clock). `play/` uses the same `Host` with `clock=True` and `sim.wait()` behind its MCP server. The simulator takes and returns plain numbers and RGB arrays; the MCP server translates tool calls into actions.

## Opening, reset, step, close

- **`Host(processes=4, most=None, log=None)`** manages worker processes. `sim = host.open(name, n=1, **kw)` opens `n` copies of task `name` asynchronously; `sim.spec` blocks until open and returns `{name, title, task, embodiment, arms, dof, jaw_mm, cameras, gripper, joint_limits_deg}`. `sim.close(keep=True)` keeps the sim warm until evicted by `most` or `host.room(card_mb, main_mb)`.
- Use `obs = sim.reset()` to start all copies at the first pose of the saved path.
- **Actions** into `sim.step(actions)` (length-`n` list; `None` freezes a copy; thread-safe across copies):
  - Move (1-arm): `{'kind': 'move', 'waypoints': [[dx, dy, dz, droll, dpitch, dyaw], ...]}` — 1–6 waypoints in mm and deg relative to the current wrist-camera TCP frame (`+X` right, `+Y` down in wrist image, `+Z` forward along fingertips; clamped to `±400 mm`, `±180 deg`). 2-arm: `{'kind': 'move', 'left': [...], 'right': [...]}` (either or both; omitted arm holds).
  - Grip (1-arm): `{'kind': 'grip', 'width_mm': w}` (clamped to `0..jaw_mm[1]`). 2-arm: `{'kind': 'grip', 'left': wl, 'right': wr}`.
  - Done: `{'kind': 'done'}` (settles 1.5 s, then checks the rule; with `go_on=True` or `'refuse'` an unsolved `done` does not end the episode — for interactive players, `play/` answers only `"Not finished."`, never what is missing).
- **Live clock (`play/`):** `sim.wait(seconds, k=0)` advances time while a player thinks, skipping ticks once the scene rests. `sim.observe(copies)`, `sim.lie()`, `sim.shape()` inspect current views, body positions, and deformable nodes.

## What comes back

- **`obs[k]`** (`None` if copy `k` was frozen or ended): `{'images': [(cam, HxWx3 uint8), ...], 'state': {turn, [time_s], ee_mm|tip_mm, rpy_deg, jaw_mm, [q_deg, q_margin_deg]}}` (2-arm: `state` holds `left`/`right` dicts). Camera order: `['ext', 'wrist']` (1-arm) or `['ext', 'left_wrist', 'right_wrist']` (2-arm).
- **`info[k]`** (`None` if copy `k` was frozen) is private to the harness. Players receive only the observations and the MCP reply.

Each sim defines one rule in `success(r)`. All its boolean conditions must hold, along with the physics and anti-cheating checks in `tools.run.judge`. Numbers in the rule describe the replay for builders. The only result at the end of a try is `int(info[k]['success'])` — 1 for solved, 0 otherwise. A try ends as soon as it succeeds, including while the player thinks. Demonstration builders can use `until=False` to replay the whole path through `done`.

| Key | Meaning | Visibility |
|---|---|---|
| `done`, `broke`, `ticks`, `time`, `turns` | Episode end, physics failure (forces `success=False`), timing | Harness / logging |
| `success` | Whether the rule holds (`bool`) | Harness |
| `checks` | Named conditions and measurements for diagnosing failures | Builders and judges only |
| `force`, `lost`, `crossed` | Jaw force, contact overflow, cloth intersections | Diagnostics |
| `refused` / `false_done`, `last` | Early-`done` marker (`go_on`), final images | Harness / logging |

## Copies, processes on one card, stability, version pinning

- **Copies & VRAM:** `n=1` in `play/`; ~850–950 MiB per open sim, ~0.75 GB per worker process. `Host(processes=4)` splits up to 104 CUDA queues across workers (leaving room for the model under NVIDIA MPS's 120-queue limit); `MESH_GPU_SHARE` caps worker MPS threads.
- **Process faults & signals:** a worker crash raises `Died` for its sims (replay those tries from their start); `TooManyDeaths` aborts after >5 deaths/hour. **Never `SIGKILL` or `timeout` an MPS client** — it brings down neighbours on the card; always call `host.close()`.
- **Contract (never changes without notice):** `Host`/`Sim` method names and signatures, action dict schema/units/TCP axes, `obs` keys and camera order, core `info` keys (`done`, `success`, `checks`, `broke`, `lost`).
- **Pinning a version:** pin a git commit, rebuild `engine/build.sh` whenever `engine/` changes (it refuses a mismatched `libmesh.so`), and record the commit beside every result.

## Example

```python
from engine.host import Host

with Host(processes=1) as host:
    sim = host.open('apple_out', n=2, arm=True)
    print(sim.spec['task'], sim.spec['cameras'])
    obs = sim.reset()
    actions = [
        [{'kind': 'move', 'waypoints': [[10, -5, 30, 0, 2, 0]]}, {'kind': 'move', 'waypoints': [[-10, 5, 25, 0, 0, 0]]}],
        [{'kind': 'grip', 'width_mm': 0}, {'kind': 'grip', 'width_mm': 20}],
        [{'kind': 'done'}, {'kind': 'done'}],
    ]
    for step_acts in actions:
        obs, info = sim.step([a if o else None for a, o in zip(step_acts, obs)])
        print([int(i['success']) if i and i['done'] else None for i in info])
    sim.close()
```
