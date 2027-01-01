#pragma once
#include "scene.h"

struct EffectData; struct ForceRow;
struct Cord; struct CableEnv; struct Soft;

struct M3 { V a, b, c; };                                // rows
HD V operator*(const M3 &m, V x) { return v3(dot(m.a, x), dot(m.b, x), dot(m.c, x)); }
HD M3 outer(V n, float s) { return {n*(n.x*s), n*(n.y*s), n*(n.z*s)}; }
HD M3 rotated(const M3 &m, Q q) {                        // R m R^T
    V x = rot(q, v3(1, 0, 0)), y = rot(q, v3(0, 1, 0)), z = rot(q, v3(0, 0, 1));
    V a = x*m.a.x+y*m.a.y+z*m.a.z, b = x*m.b.x+y*m.b.y+z*m.b.z, c = x*m.c.x+y*m.c.y+z*m.c.z;   // columns of m R^T, transposed
    return {a*x.x+b*y.x+c*z.x, a*x.y+b*y.y+c*z.y, a*x.z+b*y.z+c*z.z};
}

enum { STATIC, FREE, HINGE, GRIPPER, SLIDE, CABLE, LINK };   // LINK: part of the arm that carries the hand, see arm.h
enum { DEEPEST, CONTACTS, PINCH, BUMP, ARM, RAWS, OVERFLOW_, CABLE_DEEP };   // diagnostics, worst value over the last tick
constexpr int MANY = 4096, MANY_PAIR = 4096;             // contacts of a copy, and pairs of bodies that can touch, in crowded copies; up to MAX_BODY bodies
constexpr int MAX_PAIR = 144, BODIES = 32; // capacities of the grain and liquid kernels
constexpr int GIVEN = 144, MAX_HAND = 2, LINKS = 9, MAX_LINK = LINKS*MAX_HAND, MAX_RIDE = 7, MAX_TIE = 16;

struct Body {
    int driver; float ratio, tooth, prevailing; int bit; float recess;
    float trigger, stall, grid_x, grid_y, dx, dy, down, start, depth, crest, arc, fade, face_z, pilot;  // pilot: cylindrical core beyond the last crest
    float zthread, slope, seat, bearing, bolt_k, seat_k, seat_mu;
    float pitch, radius, span;  // signed lead (negative for bore), pitch radius, threaded length
    int kind, hand, group; float invm; V com;                         // centre of mass in the mesh frame
    M3 I, invI;                                          // about it, mesh axes; joints use invI.a.x along or about the axis
    V pivot, axis; Q base; float rest, lo, hi, damping, friction, mu, stiffness, spring, roll;   // jaws: axis = travel per metre of gap
    // A lid, cover or button of a loose thing, and what turns or slides on a door, a drawer or another lid, is a free body tied to that thing: pivot, axis and base are then in the frame of body `on`, com and I its own.
    int on, slides; uint8_t tie, root, many, none;       // 0: none; its joint is a slide; its place in Env::tie, counted from 1, also of what such things sit on; the place of the first of them all; how many hang together
    float drive, period; int endless;                    // a motor: its speed (rad/s, m/s), which `friction` (N m, N) keeps up; period: back and forth, its speed is then the greatest; endless: a belt, whose surface runs and whose shape stays
    float hold, at, near; int key; float keyed;          // a catch: so much force (hinge: N m) holds it within `near` of `at`, unless body `key` is pressed in by `keyed`
};
struct Pair { int a, b; float mu, roll; };             // roll: rolling resistance, metres
struct Params {
    float dt; int substeps, searches, iterations, relax, cable_loops, nhand, hand[MAX_HAND], nlink, link[MAX_LINK];
    V gravity;
    float contact_hz, contact_zeta, pad_hz, contact_k, slop, max_push;
    float servo_hz, max_force, max_torque, gap_k, invm_gap, max_pinch, max_gap, max_lin, max_ang, max_jaw;
    int npair; Pair pairs[GIVEN];                        // what can touch in the ordinary tick; from Python: pairs that rub with a friction of their own
    Pose mount;                                          // the hand, seen from the arm's last joint
    unsigned meets[MAX_LINK];                            // for every link of the arm near its base, which touches nothing otherwise: the things it can meet, one bit for each of the first 32 bodies. They feel the arm, it does not feel them
    int seated, geared, nfeature;
    int chain, nchain; float half_link;
    float rigid_margin;                                 // extra distance beyond predicted travel between rigid parts, metres
    int fixed_steps;                                     // keep an explicitly chosen step for close fits too
    int reel; int : 32;                                  // preserve Params offsets for MESH_LIB
    float outer, layer, tail; int : 32;
    float high[7];                                       // the upper ends of the arm's joints; some recorded arms go further than ours may
    unsigned more[MAX_LINK][3];                          // meets, for bodies 32 and on
    const Pair *all;                                     // on the card: what can touch in the tick of crowd.cu
    const EffectData *features; ForceRow *rows;             // one description per pair, one linearization per copy
};
struct Target { Pose pose; float gap; };                 // for a link of the arm: where it would be, and its joint's angle
struct Dyn { V x, v, w; Q q; float angle, jf, jl; };
struct Grip { Target cmd; float gap, gapv, jg; V js, jw; };   // command, jaw coordinate, servo impulses
struct Warm { V la, n, t; float jn; int pair; unsigned key; float sep, spin; };
struct Diag {
    float v[8];                      // cleared each tick
    float peak[2][3];                // since reset, linear and angular (error, mover, tick)
    int tick;
};
struct List { int n; Pose rel; float clear; bool shoulder; };            // nearby features of a pass, the relative pose they were found at, and clearance when empty
struct Ride { M3 vv, vw, wv, ww; V sv, sw; };             // velocity and spin of a link from those of the hand, and from the elbow's swing (arm.h)
struct Tie {                                             // a body with others on joints of its own, or on a joint of one of those, in this substep. Velocity (v, w), push (f, t), all at its centre of mass (of a hinge of the room: at its pivot)
    int body, up;                                        // up: the place of what it sits on; -1: none
    V sv, sw, uv, uw, r;                                 // what its joint lets it do; the push that needs; from there to here
    float give, free;                                    // how fast the joint goes per unit of push on it, while what it sits on is held still and while that is free
    int held;                                            // its friction or a stop keeps it from moving: then it is no joint at all, until that takes more than they have (Dyn::jf)
    M3 vv, vw, ww;                                       // how fast it goes itself per unit of push on it, with all that hangs on it
};
struct ArmEnv { float q[7], null[7], swing, push, turned; int on; Ride ride[MAX_RIDE]; V by[7], turn[7]; float end[7], gone[7]; };   // by, turn: rate of every joint from the hand's velocity and spin; end: impulse at its ends; gone: how far it went
//   // joint angles, their share in the swing, its rate, the impulse of its servo, how far it went
struct Groove { float z; bool engaged; };               // nominal axial position at the last search, unwrapped by spin
struct RowMeta { V la, lb; short pair; unsigned short keen; unsigned key; float sep, radius; };
template<int N, int BODY, int PAIR> struct EnvOf {
    Dyn dyn[BODY]; Grip grip[MAX_HAND]; Diag diag; float time;     // everything up to here is reported
    int nrow; Warm warm[N];
    ArmEnv arm[MAX_HAND];
    List list[2*PAIR];
    V turn[N];                                           // impulses of the rolling resistance, one per contact, since the last search
    Tie tie[MAX_TIE];
    float click[MAX_TIE];
    RowMeta meta[N];
    Pose prev_pose[BODY];
    Pose tick_pose[BODY];
    int prev_valid;
    float motor[MAX_TIE];
    float twist[PAIR];  // current substep only
    int fine;                                            // so many more ticks searching every substep, see TIGHT
    int deep;                                            // so many more ticks with the rounds of a stack, see STACK_OF
    int broken;                                          // it stands still for good, see `broken` in physics.cu
    Groove groove[PAIR];
};
using Crowd = EnvOf<MANY, MAX_BODY, MANY_PAIR>;          // a crowded copy
