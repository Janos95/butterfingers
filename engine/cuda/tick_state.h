#pragma once
#include "sim.h"
#include "physics.h"
#include "arm.h"
#include "whole.h"
#include <cstddef>
#include <cstdint>

struct WholeExtTable; struct ContactOwner; struct CableShared;
struct Cord; struct CableEnv; struct Soft; struct SoftShared; struct Bank;
struct Loose; struct Liquid;

constexpr int SOLVE_LIMIT = 1<<11, SOLVE_FAILED = 1<<12, SOLVE_RECOVERED = 1<<13, PCG_LIMIT = 1<<14;
constexpr int THREADS = 128, MAX_ITEM = 32768;
constexpr int CROWD_RAW = 65536, CROWD_WORK = 1<<20;
constexpr int SHIFT = 32;
using Job = unsigned long long;
using u64 = unsigned long long;
constexpr Job WHICH = (Job(1)<<SHIFT)-1;

constexpr float HARD = 1e6f;
constexpr float BACK = .3f;
constexpr float PAD = 5e4f;
constexpr float TIGHT = .001f;
constexpr int LINGER = 50;
constexpr int STACK_OF = 4, CALM = 60;
constexpr float LOAD = 4;
constexpr float HOLDS = 5e-6f;  // m/s, shared by the nonlinear and linear solves
constexpr float SETTLED = 5e-5f, BACK_STACK = .03f, NEARLY = .02f;
constexpr int BROKEN = 1<<9;
constexpr float DEPTH = .006f;
constexpr float THICK = .02f;
constexpr float SKIN = .008f;

struct Mask : Bodies {
    D bool both(int a, int b) const { return has(a) && has(b); }
    D bool one(int a, int b) const { return has(a) || has(b); }
};
struct Raw { V p, q, n; float sep; unsigned key; short pair; unsigned short keen; float radius; };
struct Pass { short a, b, pair, edges; int item0, room; };
struct Item { int id; float bound; };
struct Row {
    V n, t, ra, rb;
    float mu, kn, kt, ks, jn, jt, js, spin, bias, ms;
    uint8_t a, b;
    bool pad;
};
struct Kin { V x, v, w, axis; M3 I; float invm, invg; };
struct Servo { V goalv, goalw, ex, ew; float gapgoal, gapspeed, m; M3 I; };
struct Log { char *states, *rows; size_t one; int first, every; };

// Persistent state and solver scratch for one environment.
struct CrowdEnv : Crowd {
    V axial[MAX_BODY];
    Row row[MANY];
    Kin kin[MAX_BODY];
    Pose pose[MAX_BODY];
    uint8_t bkind[MAX_BODY], bhand[MAX_BODY];
    int same[MANY];
    int count[2*MANY_PAIR], live[2*MANY_PAIR];
    float moved[2*MANY_PAIR], reach[2*MANY_PAIR], quick[MAX_BODY];
    float owe[WHOLE_MAX_MOVER][6];
    WholeExtTable ext; ContactOwner owner;
    Whole whole;
    // Whole and the search workspaces are rebuilt on the first substep.
    Crowd saved;
    float saved_owe[WHOLE_MAX_MOVER][6];
};

struct EnvView {
    Dyn *dyn; Grip *grip; Diag *diag; float *time;
    int *nrow; Warm *warm; ArmEnv *arm; List *list;
    V *turn; Tie *tie; float *click; RowMeta *meta;
    Pose *prev_pose, *tick_pose; int *prev_valid; float *motor; float *twist;
    int *fine, *deep; int *broken; Groove *groove;
    V *axial;
    int max_row, max_body, max_pair;
};

template<class E> D EnvView view_of(E &e, V *axial, int mr, int mb, int mp) {
    return {e.dyn, e.grip, &e.diag, &e.time, &e.nrow, e.warm, e.arm, e.list,
            e.turn, e.tie, e.click, e.meta, e.prev_pose, e.tick_pose, &e.prev_valid, e.motor, e.twist,
            &e.fine, &e.deep, &e.broken, e.groove, axial, mr, mb, mp};
}

struct Shared;
// One substep, shared by the solid, elastic and cable terms. cable points
// to this copy, not to the start of the batch.
struct WholeCtx {
    Shared *s; const Body *body; EnvView *e; const Params *p;
    const Soft *soft; SoftShared *ss; const Cord *cord; CableShared *cs; CableEnv *cable;
    int en, nb; float h; bool biased, retry, precise;
};

// Per-block control & pointer state (~2 KB in shared memory, no padding tricks).
struct Shared {
    int next, nwork, nedge, nraw, overflow, nrow, nold, fast, seedi, nkept, nlive;
    int max_row, max_raw, max_work;
    bool deep, any, more;
    Mask grip_mask, still_mask;
    float swing[MAX_HAND], aim[MAX_HAND];
    V hv[MAX_HAND], hw[MAX_HAND];
    float gapv[MAX_HAND];
    float bs, ms, is, bw, mw, iw, bg, mg, ig, bc, mc, ic;
    V hand_ax[MAX_HAND]; float hand_da[MAX_HAND];
    Target from[MAX_HAND], to[MAX_HAND];
    const Pair *pairs;
    Row *row;
    Kin *kin; Pose *pose;
    uint8_t *bkind, *bhand;
    int *same, *count, *live;
    float *moved_p, *reach_p, *quick;
    Whole *whole;
    WholeExtTable *ext; ContactOwner *owner;
    float (*owe)[6];
    float tell[THREADS/32][6], said[2][THREADS/32][6];
    // Per-block EnvView in SMEM (broadcast to all threads, never on local stack).
    EnvView ev;
    WholeCtx ctx;
    bool mechanisms;
    union {
        struct {
            Servo servo[MAX_HAND];
            float met[MAX_HAND], arm_iv[MAX_HAND][7];
        } turn;
        ArmMath arm;
    } u;
};

__device__ void small_pre_build(WholeCtx &c);
__device__ void small_linearize(WholeCtx &c, bool slopes, float share, bool first);
__device__ void small_coupled_step(WholeCtx &c);
__device__ void small_steep(WholeCtx &c, float alpha, float share);
__device__ void small_error(WholeCtx &c, float alpha, float share, float *worst, float *rough);
__device__ void small_refresh(WholeCtx &c, float share, bool gradual, float relax);
__device__ void small_advance(WholeCtx &c, float alpha, float share, bool take);
__device__ void small_post_substep(WholeCtx &c);
__device__ void soft_checkpoint_dev(WholeCtx &ctx, bool restore);
__device__ void large_restart(WholeCtx &c, bool restore);
__device__ void small_restart(WholeCtx &c, bool restore);
__device__ void large_pre_build(WholeCtx &c);
__device__ void large_linearize(WholeCtx &c, bool slopes, float share, bool first);
__device__ void large_precond_rigid(WholeCtx &c);
__device__ void large_coupled_step(WholeCtx &c);
__device__ void large_steep(WholeCtx &c, float alpha, float share);
__device__ void large_advance(WholeCtx &c, float alpha, float share, bool take);
__device__ void cord_pre_build(WholeCtx &c);
__device__ void cord_linearize(WholeCtx &c, bool slopes, float share, bool first);
__device__ void cord_coupled_step(WholeCtx &c);
__device__ void cord_steep(WholeCtx &c, float alpha, float share);
__device__ void cord_error(WholeCtx &c, float alpha, float share, float *worst, float *rough);
__device__ void cord_refresh(WholeCtx &c);
__device__ void cord_advance(WholeCtx &c, float alpha, float share, bool take);
__device__ void cord_post_substep(WholeCtx &c);
__device__ void mech_pre_build(WholeCtx &c);
__device__ void mech_linearize(WholeCtx &c, bool slopes, float share, bool first);
__device__ void mech_steep(WholeCtx &c, float alpha, float share);
__device__ void mech_advance(WholeCtx &c, float alpha, float share, bool take);
__device__ void mech_post_substep(WholeCtx &c);

#define PAIR(i) s.pairs[i]
#define ONCE if (threadIdx.x == 0)

#ifdef __CUDACC__
extern "C" __device__ __device_builtin__ void __nvvm_barrier_sync_cnt(unsigned, unsigned);
// Works identically for 128-thread blocks and for threads 0..127 of 256/512-thread loose/liquid blocks.
D void sync128() { __nvvm_barrier_sync_cnt(0, THREADS); }
#endif

D void bind_crowd(Shared &s, CrowdEnv &c, const Params &P) {
    s.max_row = MANY; s.max_raw = CROWD_RAW; s.max_work = CROWD_WORK;
    s.pairs = P.all;
    s.row = c.row; s.kin = c.kin; s.pose = c.pose; s.bkind = c.bkind; s.bhand = c.bhand;
    s.count = c.count; s.same = c.same; s.live = c.live;
    s.moved_p = c.moved; s.reach_p = c.reach; s.quick = c.quick;
    s.ext = &c.ext; s.owner = &c.owner; s.whole = &c.whole; s.owe = c.owe;
    s.ev = view_of(c, c.axial, MANY, MAX_BODY, MANY_PAIR);
}

D V spin(const Kin &k, V r) { return k.v+cross(k.w, r); }
D void push(Kin &k, V r, V j) { k.v += j*k.invm+k.axis*(dot(k.axis, j)*k.invg); k.w += k.I*cross(r, j); }
D float mass(const Kin &a, const Kin &b, V ra, V rb, V n, float arm) {
    V x = cross(ra, n), y = cross(rb, n);
    float k = arm+a.invm+b.invm+dot(x, a.I*x)+dot(y, b.I*y);
    k += sq(dot(a.axis, n))*a.invg+sq(dot(b.axis, n))*b.invg;
    return k > 1e-12f ? 1/k : 0;
}
D M3 operator+(const M3 &x, const M3 &y) { return {x.a+y.a, x.b+y.b, x.c+y.c}; }
D M3 operator-(const M3 &x, const M3 &y) { return {x.a-y.a, x.b-y.b, x.c-y.c}; }
D M3 operator*(const M3 &x, const M3 &y) { return {y.a*x.a.x+y.b*x.a.y+y.c*x.a.z, y.a*x.b.x+y.b*x.b.y+y.c*x.b.z, y.a*x.c.x+y.b*x.c.y+y.c*x.c.z}; }
D M3 flip(const M3 &x) { return {v3(x.a.x, x.b.x, x.c.x), v3(x.a.y, x.b.y, x.c.y), v3(x.a.z, x.b.z, x.c.z)}; }
D M3 outer(V a, V b) { return {b*a.x, b*a.y, b*a.z}; }
D M3 before(V r, const M3 &x) { return {x.c*r.y-x.b*r.z, x.a*r.z-x.c*r.x, x.b*r.x-x.a*r.y}; }
D M3 behind(const M3 &x, V r) { return {cross(x.a, r), cross(x.b, r), cross(x.c, r)}; }
D M3 even(const M3 &x) { const M3 y = flip(x); return {(x.a+y.a)*.5f, (x.b+y.b)*.5f, (x.c+y.c)*.5f}; }
D M3 inverse(const M3 &x) { const V a = cross(x.b, x.c), b = cross(x.c, x.a), c = cross(x.a, x.b); const float k = 1/dot(x.a, a); return even({a*k, b*k, c*k}); }
D V sym(const float *k, V p) { return v3(k[0]*p.x+k[1]*p.y+k[2]*p.z, k[1]*p.x+k[3]*p.y+k[4]*p.z, k[2]*p.x+k[4]*p.y+k[5]*p.z); }
D void add_outer(float *k, V a, V b, float s) {
    k[0] += s*a.x*b.x; k[1] += .5f*s*(a.x*b.y+a.y*b.x); k[2] += .5f*s*(a.x*b.z+a.z*b.x); k[3] += s*a.y*b.y; k[4] += .5f*s*(a.y*b.z+a.z*b.y); k[5] += s*a.z*b.z;
}
D void inverted(const float *a, float *r) {
    const float c0 = a[3]*a[5]-a[4]*a[4], c1 = a[2]*a[4]-a[1]*a[5], c2 = a[1]*a[4]-a[2]*a[3], d = 1/(a[0]*c0+a[1]*c1+a[2]*c2);
    r[0] = c0*d; r[1] = c1*d; r[2] = c2*d; r[3] = (a[0]*a[5]-a[2]*a[2])*d; r[4] = (a[1]*a[2]-a[0]*a[4])*d; r[5] = (a[0]*a[3]-a[1]*a[1])*d;
}
D float ease(const Tie &z, V n, V w) { return dot(n, z.vv*n)+2*dot(n, z.vw*w)+dot(w, z.ww*w); }

D float joint_speed(const Shared &s, const Tie &z, const Tie *all) {
    const Kin &C = s.kin[z.body];
    if (z.up < 0) return dot(z.sv, C.v)+dot(z.sw, C.w);
    const Kin &O = s.kin[all[z.up].body];
    return dot(z.sv, C.v-O.v-cross(O.w, z.r))+dot(z.sw, C.w-O.w);
}
D V at_v(const Shared &s, const EnvView &e, int b, V r) {
    const uint8_t k = s.bkind[b];
    if (k == STATIC) return v3(0);
    if (k == GRIPPER) { int g = s.bhand[b]; return s.hv[g]+cross(s.hw[g], r)+s.kin[b].axis*s.gapv[g]; }
    if (k == LINK && s.bhand[b]) { const Ride &z = e.arm[s.bhand[b] >> 3].ride[(s.bhand[b] & 7)-1]; const V v = s.hv[s.bhand[b] >> 3], w = s.hw[s.bhand[b] >> 3]; return z.vv*v+z.vw*w+z.sv*s.swing[s.bhand[b] >> 3]+cross(z.wv*v+z.ww*w+z.sw*s.swing[s.bhand[b] >> 3], r); }
    return spin(s.kin[b], r);
}
D float felt_v(const Shared &s, const EnvView &e, int b, V r, V j, V &f, V &t, V moment = v3(0)) {
    const Ride &z = e.arm[s.bhand[b] >> 3].ride[(s.bhand[b] & 7)-1]; const V u = cross(r, j)+moment;
    f = times(z.vv, j)+times(z.wv, u); t = times(z.vw, j)+times(z.ww, u);
    return dot(z.sv, j)+dot(z.sw, u);
}
D float yields_v(const Shared &s, const EnvView &e, const Params &P, int b, V r, V n, V moment = v3(0)) {
    if (s.bkind[b] != LINK || !s.bhand[b]) return 0.f;
    V f, t; const float x = felt_v(s, e, b, r, n, f, t, moment); const Kin &k = s.kin[P.hand[s.bhand[b] >> 3]];
    return len2(f)*k.invm+dot(t, k.I*t)+x*x/ELBOW;
}
D void give_v(Shared &s, const EnvView &e, const Params &P, int b, V r, V j, V moment) {
    const uint8_t k = s.bkind[b];
    if (k == STATIC) return;
    if (k == GRIPPER) { int g = s.bhand[b]; s.hv[g] += j*s.kin[b].invm; s.hw[g] += s.kin[b].I*(cross(r, j)+moment); s.gapv[g] += dot(s.kin[b].axis, j)*s.kin[b].invg; }
    else if (k == LINK && s.bhand[b]) { V f, t; const float x = felt_v(s, e, b, r, j, f, t, moment); const Kin &K = s.kin[P.hand[s.bhand[b] >> 3]]; s.hv[s.bhand[b] >> 3] += f*K.invm; s.hw[s.bhand[b] >> 3] += K.I*t; s.swing[s.bhand[b] >> 3] += x/ELBOW; }
    else { push(s.kin[b], r, j); s.kin[b].w += s.kin[b].I*moment; }
}

D bool thick_b(const Body *body, const Params &P, int b) { return body[b].kind == LINK || (body[b].kind == GRIPPER && b == P.hand[body[b].hand]); }
D bool robot_b(const Body *body, int b) { return body[b].kind == LINK || body[b].kind == GRIPPER; }
D bool turns_b(const Body *body, int b) { return body[b].kind == HINGE || body[b].kind == SLIDE || body[b].on; }
D float deepest_p(const Body *body, const Params &P, const Pass &q) { return (thick_b(body, P, q.a) && turns_b(body, q.b)) || (thick_b(body, P, q.b) && turns_b(body, q.a)) ? THICK : DEPTH; }
D bool forced_p(const Body *body, const Pass &q) { return (turns_b(body, q.a) && robot_b(body, q.b)) || (turns_b(body, q.b) && robot_b(body, q.a)); }

D unsigned short pack(V d) {
    if (d.x == 0 && d.y == 0 && d.z == 0) return 0;
    if (fabsf(d.x) == ALL_KEEN) return 1;
    d = d*((d.z < 0 ? -1.f : 1.f)/(fabsf(d.x)+fabsf(d.y)+fabsf(d.z)));
    return (unsigned short)(2+255*__float2int_rn(127*(1+d.x+d.y))+__float2int_rn(127*(1+d.x-d.y)));
}
D V unpack(unsigned short k) {
    const float u = ((k-2)/255)/127.f-1, v = ((k-2)%255)/127.f-1, x = .5f*(u+v), y = .5f*(u-v);
    return unit(v3(x, y, 1-fabsf(x)-fabsf(y)));
}
D void add_raw(Shared &s, Raw *raw, const Pass &q, V pa, V pb, V n, float sep, unsigned key, V keen = v3(0), float curvature = -1) {
    if (!(len2(n) > .9f && sep < 1)) return;
    int i = atomicAdd(&s.nraw, 1);
    if (i >= s.max_raw) { s.overflow |= 2; return; }
    const unsigned short k = len2(keen) > 0 && len2(keen) < 2 ? pack(rot(conj(s.pose[min(q.a, q.b)].q), keen)) : pack(keen);
    // Limit the local sphere to 50 mm on flats. Analytic rows have no mesh patch.
    const float radius = curvature < 0 ? 0 : 1/fmaxf(20.f, curvature);
    raw[i] = q.a < q.b ? Raw{pa, pb, n, sep, key, short(q.pair), k, radius} : Raw{pb, pa, -n, sep, key, short(q.pair), k, radius};
}
D void keep_bytes(void *to, const void *from, size_t bytes) {
    for (size_t i = threadIdx.x; i < bytes/4; i += THREADS) ((int *)to)[i] = ((const int *)from)[i];
}

template<class E> constexpr size_t HEAD_OF = offsetof(E, nrow);
template<class E> constexpr size_t ROWS_OF = offsetof(E, warm)-offsetof(E, nrow)+sizeof(E::warm);

#ifdef __CUDACC__
// rigid_solve.cu
__device__ void shove(Shared &s, const Body *body, EnvView &e, int b, V f, V t, float j = 0);
__device__ void arm_setup(Shared &s, const Body *body, EnvView &e, const Target *goals, const Params &P, int g);
__device__ void tie_setup(Shared &s, const Body *body, EnvView &e, int nb);
__device__ void tie_go(Shared &s, const Body *body, EnvView &e, int nb, float h);
__device__ void hold_on_dev(const Shared &s, const Body *body, EnvView &e, int b, float h);
__device__ void track_cam_dev(const Body &m, EnvView &e, float position);
__device__ void bit_pressure_dev(const Shared &s, const Body &m, EnvView &e, float h);
__device__ void whole_build_dev(WholeCtx &ctx, bool fresh, bool searched, bool tied);
__device__ void whole_solve_dev(WholeCtx &ctx, bool roll, bool tied, bool again = false);
__device__ bool screw_contacts_dev(Shared &s, Raw *raw, const Pass &q, const Body *body, Groove &groove);
__device__ void shaft_contacts_dev(Shared &s, const Soft &o, Raw *raw, const Params &P);

// rigid_search.cu
__device__ int stacked(const Shared &s, const EnvView &e, int nb);
__device__ void rigid_search_phase(Shared &s, const World &w, const Body *body, const Pass *pass, int npass, EnvView &e, const Pose *last_poses,
                                   Raw *raw, Job *work, Item *items, const Params &P, const uint8_t *tri_cmask, const uint8_t *node_cmask,
                                   const Soft *soft_all, int sub, int searches, bool roll);

// cable_solve.cu
struct CableShared;
__device__ void cable_search_dev(Shared &s, CableShared &cs, const Cord &C, CableEnv &c, const World &w, const Body *body,
                                 const Params &P, const uint8_t *tri_cmask, const uint8_t *node_cmask, int nn, int nb, int searches, float reach);
__device__ void cable_substep_prep_dev(Shared &s, CableShared &cs, const Cord &C, CableEnv &c, const Params &P, int nn, float h);
__device__ bool mixed_search_dev(const Soft &o, size_t en, const Cord &C, const CableShared &cs, CableEnv &c, float h);

// soft_solve.cu
__device__ void soft_tick_backup(const Soft &o, int en, bool restore);
__device__ void soft_search_dev(Shared &s, SoftShared &c, const Soft &o, int en, const World &w, const Body *body, const Params &P, float h, int refinement);
__device__ void soft_begin_dev(Shared &s, SoftShared &c, const Soft &o, int en, const World &w, const Body *body, EnvView &e, const Params &P, float h);
__device__ void soft_move_dev(Shared &s, SoftShared &c, const Soft &o, int en, EnvView &e, const Params &P, float h);
__device__ void place_roots_dev(const Shared &s, const Soft &o, int en);
__device__ void soft_keep_dev(const Soft &o, int en, V *to);

// finger_solve.cu
__device__ void finger_search_dev(Shared &s, const Bank &b, int en, const World &w, const Body *body, const EnvView &e, float h);
__device__ void finger_move_dev(Shared &s, const Soft &o, size_t en, const EnvView &e, float h);

// physics.cu (<=128 regs, shared by rigid, cable, soft, crowd, loose, liquid)
struct TickCtx {
    int substeps, searches, every;
    float h, reach;
    bool ok;
};
__device__ TickCtx tick_begin_dev(Shared &s, int en, const World &w, const Body *body, EnvView &e, const Target *goals, const Params &P, const Cord *cord, CableEnv *cables, int refinement = 1);
__device__ bool tick_search_dev(Shared &s, int en, const World &w, const Body *body, const Pass *pass, int npass, EnvView &e, Pose *poses, Raw *raw, Job *work, Item *items,
                                const Params &P, const uint8_t *tri_cmask, const uint8_t *node_cmask, const Soft *soft_all, int sub, int searches, bool roll, const Cord *cord, const V *cable_x, float &reach);
__device__ void tick_substep_prep_dev(Shared &s, const World &w, const Body *body, EnvView &e, const Params &P, int sub, int substeps, float h, bool tied);
__device__ void tick_substep_warm_dev(Shared &s, const Body *body, EnvView &e, const Params &P, bool roll, bool tied);
__device__ void tick_integrate_dev(Shared &s, const World &w, const Body *body, EnvView &e, const Params &P, float h, bool tied);
__device__ void tick_substep_diag_dev(Shared &s, const World &w, const Body *body, EnvView &e, const Params &P, const Cord *cord, const CableEnv *cables, int en, int substeps, float h, bool tied);
__device__ void tick_end_dev(Shared &s, int en, const World &w, const Body *body, EnvView &e, Pose *poses, const Params &P, const Cord *cord, const V *cable_x, CableEnv *cables, const Soft *soft_all);
#endif
