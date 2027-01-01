# Physics in a scene

Each substep solves rigid motion, joints, jaw motion, contacts and flexible parts together. If a jaw bends a clip, the clip pushes back on the jaw in that solve. Grains and liquids exchange forces with that solver in separate particle iterations.

## Where to start

| Feature | Scene description | Example |
| --- | --- | --- |
| Solids and contact | Give an object a closed `model`, position `at`, `mass` and `friction`. Omit mass for a fixed support. | [Apple and plate](../sims/apple_out/apple_out.py) |
| Joints | Match `joints` keys to hinges or slides in the model. Set mass, friction and damping. | [Bin lid](../sims/bin_lid_shut/bin_lid_shut.py) |
| Jaws | The last value of each hand pose is the requested gap. Both fingers share it. Contact limits closure. | [Cup grasp](../sims/green_cup_off_tray/green_cup_off_tray.py) |
| Screws and threads | Use `metric_contacts=True`. Keep thread dimensions in the model. Give the object `thread_mu` and a `bearing` for clamp load. | [Stool nut](../sims/stool_nut_tight/stool_nut_tight.py) |
| Springs and clips | Set joint `stiffness` and `rest` for a spring. For bending contacts use `sheets=contact_bank(...)`. | [Spring clamp](../sims/clamp_on_towel/clamp_on_towel.py), [plug contacts](../sims/white_video_plug/white_video_plug.py) |
| Soft solids | In `sheets`, give the part `bricks=(points, cells)`, a material and pinned nodes. | [Mouse cover tabs](../sims/receiver_in_mouse/receiver_in_mouse.py) |
| Cables | In `cables` set `points`, anchors, `radius`, `density` (kg/m) and `EI` (N m²). | [Mouse cord](../sims/mouse/mouse.py) |
| Cloth | Set `stuff`, `size`, `grid` and the starting shape in `sheets`. | [Towel](../sims/clamp_on_towel/clamp_on_towel.py) |
| Paper | Use `stuff='paper'` and a triangle `net` for a shaped page. | [Stapler](../sims/teal_stapler_page/teal_stapler_page.py) |
| Reel | Attach a strip to a hub joint. Set `reel` with `hub`, outer radius and layer thickness. | [Barrier belt](../sims/barrier_belt_to_post/barrier_belt_to_post.py) |
| Grains | Give each group in `grains` a grain type and either starting poses or a count and box. | [Chickpeas](../sims/chickpeas_to_bowl/chickpeas_to_bowl.py) |
| Liquid | Set `liquid=dict(name='water', liquid='water', ml=100, inside=point)` with a point inside a vessel. | [Fill example](../engine/liquid.py) |

## Units and limits

Use metres, kilograms, seconds, newtons and radians. Rigid object `yaw` and joint `angle` use degrees. Sheet `yaw` uses radians. Quaternions are xyzw. A scripted pose lasts 10 ms. Liquid `ml` is millilitres.

- Up to two hands, 128 bodies, 4,096 candidate body pairs and 4,096 rigid contacts per copy. Count the robot too.
- Up to 160 cable nodes and 320 cable contacts. Ordinary sheets share 1,400 nodes.
- Use either grains (400 pieces, four shapes) or liquid (16,384 particles) with rigid bodies only. These scenes fit 32 bodies and 144 pairs.

## Coupled mesh solves

The mesh and its moving supports share a Newton step. Conjugate gradients check the residual against the original matrix. Near convergence the inner solve tightens its residual target to at most 0.5 µm/s. The outer solve checks the full node velocity change before line search and the mesh residual after updating the contact forces. Both tests use a 5 µm/s threshold.

When the rigid support is moving quickly and the mesh is almost still, single precision can lose the remaining correction. If the final inner solve stalls at 2,048 rounds after a verified residual below 5 µm/s, the solver returns to the best such direction. It recomputes the rigid part of the residual in double precision and solves for the remaining correction. The original residual target still applies. Failure to verify it within 64 additional rounds sets bit 16384.

The residual is a mass-normalized estimate based on the preconditioner. It can miss motion shared by many nodes. In a sample from the tube drag, a direct solution of the coupled linear system after the last contact update still gave a maximum node correction of 11.3 µm/s. The 5 µm/s threshold therefore gives no upper bound on the error at an individual node.

If four consecutive line searches make only tiny steps at the same penalty, with no appreciable decrease in the mesh residual and energy changes at round-off level, the solver can stop with warning 2048. The mesh residual must already be below 5 µm/s. The remaining rigid force checks still apply.

For a slow inner solve, the engine factors the net's elastic tangent, inertia and single-node contacts with static surfaces and reuses the factor within a substep. A symbolic elimination at load time estimates fill, work and synchronization cost. If the full factor is too large, the engine bisects the net into patches for preconditioning. The residual still includes contact, moving supports and all edges crossing patch boundaries.

Contact stiffness can change sharply as a net hits or leaves a surface. If a factored solve reaches 2,048 rounds without a direction eligible for the final precision correction, the engine rebuilds the factor once with the current contact diagonals and restarts from zero. Both attempts use the same target and iteration budget. A verified recovery sets bit 8192. A second failure sets bit 16384.

## Time-step sensitivity

The [drive belt](../sims/drive_belt/drive_belt.py) is **not converged in time**. The script uses five substeps per 10 ms tick. Even the runs with 10 and 20 substeps differ by 13.9 mm at their peak. Tightening a solve at a fixed time step cannot remove that difference.

These measurements compare the same nodes at the same ticks from reset on the engine before the mesh solver changes. The contact search count increased in proportion to the substep count. Peak is the largest distance across all nodes and ticks in the interval. End is the largest distance at the last tick. All distances are in millimetres.

| Scene | Last tick | Substeps | Standard vs 2×, peak / end | Standard vs 4×, peak / end | 2× vs 4×, peak / end |
|---|---:|---:|---:|---:|---:|
| [Drive belt](../sims/drive_belt/drive_belt.py) | 420 | 5, 10, 20 | 14.72 / 10.41 | 22.90 / 8.86 | 13.89 / 4.67 |
| [Black cord](../sims/black_cord_knot/black_cord_knot.py) | 645 | 10, 20, 40 | 9.55 / 2.96 | 9.83 / 5.82 | 11.53 / 5.62 |
| [Pipe](../sims/pipe_through_straps/pipe_through_straps.py) | 704 | 3, 6, 12 | 30.82 / 4.25 | 82.53 / 82.53 | 84.02 / 84.01 |

The comparison includes incomplete solves. The pipe reached the old solver limit on 492, 81 and 0 ticks respectively. Both finer black cord runs finished without warnings. With the revised mesh solver at five substeps, the belt differed from the same 20-substep reference by 19.06 mm at the peak and 8.26 mm at tick 420.

## Reading a replay

The `overflow` diagnostic is a bit mask. Zero is clean. A replay can pass with 2048, 8192 or both. Any other bit disqualifies the run. Both warnings can occur in the same tick, even in the same substep if a retry succeeds at the iteration limit.

| Bit | Meaning |
| ---: | --- |
| 2048 | An accepted solve ran out of iterations or stalled before satisfying the convergence test. |
| 8192 | A retry or a replay with finer substeps succeeded. |
| 16384 | The mesh linear solver broke down or hit its safety limit before confirming the residual. The replay fails validation. |
| 4096 | The solve failed. A residual was nonfinite or exceeded 0.01 m/s or 1 rad/s. These thresholds measure impulse imbalance. |
| 512 | The GPU stopped this copy after an invalid state. |
| 128 | Runaway motion or invalid data. Some particle buffers also report this bit when full. |
| 1024 | A contact was missed or counted twice, or the coupled system exceeded its storage. |

## Wanted physics

- Add tearing along a stressed edge or cutting along a blade path. Keep the new edges visible and in contact. Sheets already support sticking and [peeling](../sims/label_on_parcel/label_on_parcel.py).
- Build a recorded pouring task with the existing liquid solver. No current script exercises it.

## Known limits

- Contact is searched to a depth of 6 mm. Solids that start deeper inside each other are not pushed apart, so check the first picture of a new scene.
- One contact point does not resist twisting. A thing that rests or is held on a single point can spin too freely about it.
- Near a glued cable end, contact with its own housing is masked. The wire can enter the housing.
- Thick cloth can compress in contact while the picture still shows its full thickness.
- Mesh simulations can remain sensitive to the time step and the grip. See [time-step sensitivity](#time-step-sensitivity) above.
- Fast belts and cords still depend on the time step. With half the step, the drive belt moves by up to 15 mm and the [black cord](../sims/black_cord_knot/black_cord_knot.py) by up to 10 mm during the motion. Neither is converged, so treat their exact path as approximate.
- In one prolonged driver stall, a bit penetrated the socket wall by 0.13 mm.
- Screw heads without an explicit bearing can rely on ordinary mesh friction. The solver does not infer the stiffness of several loose parts clamped together.
- Water waves die away too fast. Cloth and cable scenes usually take longer to replay than rigid ones.

## Slow scenes

Four of the longest replays in the last full round, in seconds including reset. The GPUs were shared. Use these to pick a scene and measure your own baseline on an idle card.

| Scene | Seconds |
| --- | ---: |
| [Route a pipe](../sims/pipe_through_straps/pipe_through_straps.py) | 1,646.8 |
| [Assemble a ring setter](../sims/load_ring_setter/load_ring_setter.py) | 981.3 |
| [Fit piston rings](../sims/piston_rings/piston_rings.py) | 678.8 |
| [Fit a drive belt](../sims/drive_belt/drive_belt.py) | 649.1 |

Two more speedup targets from a separate shared-GPU check, including setup and judging, are [scooping chickpeas](../sims/chickpeas_to_bowl/chickpeas_to_bowl.py) (775.75 s) and [driving a screw](../sims/plate_screwed_down/plate_screwed_down.py) (82.53 s).

## Add a physical effect

Use two files for a force on one body, between two bodies or along a joint (including torque), and edit the engine directly for anything else.

A damper resists motion along the line between two points. Put these files in `engine/features/dashpot/`. The folder, both files and the function share a name. Capitalize each word for the parameter type (`soft_stop` becomes `SoftStop`).

```python
# dashpot.py
from engine.features import PairForce, Field

effect = PairForce(Field('dash_c', 'N s/m', positive=True), Field('rod_z', 'm'))
```

```cpp
// dashpot.h
D void dashpot(PairForce &pair, const Dashpot &p) {
    V x = pair.a.p, y = pair.b*v3(0,0,p.rod_z);
    pair.pull(x,y,-p.dash_c*pair.closing(x,y),0,p.dash_c);
}
```

Put `dash_c=100` on one object with mass and `rod_z=0` on another. Each source acts on every target. Use distinct keys. Optional source fields go in `extra=(Field('preload', 'N', default=0),)`.

A law reads only its fields, poses and velocities. A joint gives position and speed. `pair.a.p` is the body's origin, which can differ from its centre of mass. An off-centre pull turns the body. Multiply a pose by a local point to get a world point. `closing(x,y)` is positive as the points approach.

- `pair.pull(x,y,F,k,d,min_gap)` pulls the two world points together with force `F` in N. Below `min_gap` metres the force tapers linearly to zero.
- `BodyForce(Field('wind_d','N s/m'))` takes an object field. In CUDA use `BodyForce &body`, `body.pose`, `body.velocity(x)` and `body.push(x,direction,F,k,d)` with a world direction.
- `JointForce(Field('close_k','N/m'))` takes a field inside the joint's dictionary. Use `JointForce &j`, `j.position`, `j.speed` and `j.apply(F,k,d)`. Slides use metres and N, hinges radians and N m.

Pass the current force including damping. For an implicit spring or damper, give nonnegative stiffness `k` (N/m) and damping `d` (N s/m). A pair pulls harder as the gap grows and less as closing speed rises. Arguments after `F` default to zero. Omit both slopes to hold the force for the substep.

Rebuild with `bash engine/build.sh`. Try the damper without an arm in Python. Two 0.2 kg blocks in free fall share gravity. After 1 ms the closing speed should be `0.5 / (1 + 2 × 0.001 × 100 / 0.2) = 0.25` m/s.

```python
from engine import Engine
def block(name, z, **fields):
    return dict(name=name, model='small_block', at=[0,0,z], mass=.2, **fields)
objects = [block('a', .2, dash_c=100), block('b', .4, rod_z=0)]
e = Engine(dict(title='Probe', objects=objects), bake=None, dt=.001, substeps=1, searches=1)
a, b = map(e.names.index, ('a', 'b'))
s = e.state()[0]
s[0,a,9] = .5  # initial Z velocity in m/s
e.set_state(s)
e.step([[[[.1,-.15,.5,0,0,0,1,.08]]]])  # keep the hand still
v = e.state()[0][0,:,9]
print(v[a]-v[b])
e.close()
```

## When two files are not enough

You're welcome to edit the engine directly for gears, contacts, materials, cloth or liquid. Put forces and equal and opposite reactions in the joint solve, supply a derivative or hold the load for the substep, and count each contact once. After rebuilding, `python -m tools.check NAME @quick` must solve your [scene](../CONTRIBUTING.md) and the quick set, about as fast as before. Other sims may move differently after a fix. Those that no longer solve get a new trajectory.
