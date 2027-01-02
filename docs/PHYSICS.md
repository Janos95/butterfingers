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

For a tapered or reinforced cable, replace the constant properties with `profile`, a list of rows `(distance, radius, density, EI, step)` in SI units. Measure distance along the free cable from zero. A node sits at each row, with spacing close to its `step` up to the next row. Radius, mass per metre and bending stiffness interpolate between rows and stay constant past the last one. Keep short steps where the cable bends tightly.

For a printed cable, set `jacket=(image, repeat)` on the cable. The RGB image wraps around the circumference and repeats every `repeat` metres along the jacket. Its colours multiply the jacket colour. To shade fine circumferential grooves, add a third entry with the relief in metres at each image column. The normals follow its slope at the mesh rings.

### Hook-and-loop tape

Give a sheet `hook_loop=dict(hooks=-1, loops=1, peel=8., press=1000.)` for hooks underneath and loops on top. Omit either face for one-sided patches. The signs follow the sheet normal. These example properties are estimates.

A hook node holds only on the loop face of a sheet, including another part of its own strip, after contact pressure exceeds `press` in Pa. Proximity at reset is insufficient. The attachment resists separation and shear at the point pressed, with the same edge peel law as an adhesive label. The energy per unit area to release it is `peel` in J/m². Press the faces together again to reattach them.

## Units and limits

Use metres, kilograms, seconds, newtons and radians. Rigid object `yaw` and joint `angle` use degrees. Sheet `yaw` uses radians. Quaternions are xyzw. A scripted pose lasts 10 ms. Liquid `ml` is millilitres.

- Up to two hands, 128 bodies, 4,096 candidate body pairs and 4,096 rigid contacts per copy. Count the robot too.
- Up to 240 cable nodes and 480 cable contacts. Ordinary sheets share 1,400 nodes, soft brick solids up to 16,384.
- Use either grains (400 pieces, four shapes) or liquid (16,384 particles) with rigid bodies only. These scenes fit 32 bodies and 144 pairs.

## Coupled mesh solves

The mesh and its supports share a Newton step. Near convergence the inner linear solve checks its residual against the original matrix to 0.5 µm/s.
The outer solve checks the full velocity correction before line search and the mesh residual after updating contact forces, both to 5 µm/s.
Neither threshold bounds the final error at each node. A direct solve after the last contact update in the pipe drag still gave an 11.3 µm/s correction at one node.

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

## Twisting at a rigid contact

One mesh contact resists spin about its normal. We estimate the Hertz radius `a = (3 N R / (4 E*))^(1/3)` with effective modulus 1 GPa for hard surfaces and 5 MPa for rubber jaws. For two metals with `E* = 100 GPa`, using 1 GPa overestimates the uncapped radius by 4.6×. At the 5 mm radius cap the rubber stiffness `2 E* a` matches the 50 kN/m pad spring.

Hertz pressure gives a mean radius `b = 3 π a / 16`. Tangential force F and spin torque M share `|F|² + (M/b)² ≤ (μ N)²` and oppose combined slip. Rolling still acts across the normal.

We fit a sphere to chords around each vertex and treat the opposing face as flat. At edge crossings we add both curvatures. Sharp features use a 0.5 mm rounding and R is at most 50 mm. Each point carries its own load N. At fixed curvature, k coincident points sharing a load equally give `k^(-1/3)` of the single patch torque before capping. Separated points also resist spin through sliding friction.

Cloth and cord nodes have no independent spin. Analytic screw contacts already distribute traction around the thread and bearing. Only ordinary mesh contacts get a patch.

## Wanted physics

- Add tearing along a stressed edge or cutting along a blade path. Keep the new edges visible and in contact. Sheets already support sticking and [peeling](../sims/label_on_parcel/label_on_parcel.py).
- Build a recorded pouring task with the existing liquid solver. No current script exercises it.

## Known limits

- Contact is searched to a depth of 6 mm. Solids that start deeper inside each other are not pushed apart, so check the first picture of a new scene.
- Near a glued cable end, contact with its own housing is masked. The wire can enter the housing.
- A tightly stretched sheet can pass through a thin cable under load. Check the full motion of a wrap for crossings. A closed loop in the last frame alone cannot rule this out.
- Thick cloth can compress in contact while the picture still shows its full thickness.
- Fast belts and cords still depend on the time step. With half the step, the drive belt moves by up to 15 mm and the [black cord](../sims/black_cord_knot/black_cord_knot.py) by up to 10 mm during the motion. Even at 10 versus 20 substeps per tick the [drive belt](../sims/drive_belt/drive_belt.py) differed by 13.9 mm at the peak. Neither motion is converged in time.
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

The processor build compiles the same kernels with `THREADS = 1` and `WARP = 1`. Share work across lanes with `for (int i = tid; i < n; i += THREADS)`, never `if (tid < n)`, and keep per-lane state across barriers in shared or global state rather than thread-local variables. Bound warp loops, masks and `WARPS`-sized buffers with `WARP` and `WARP_SHIFT` instead of literal `32` or `16`.
