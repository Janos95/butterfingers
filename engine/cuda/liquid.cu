// Liquids: host setup, state I/O, and 512-thread block kernel calling tick_step() via separate compilation.
#define LIQUID
#include "unified_iface.h"
#include "geom_helpers.h"
#include "mover.h"
#include "liquid.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <vector>

namespace {
#include "liquid_tick.h"

__global__ void __launch_bounds__(CREW, 1)
liquid_kernel(const World w, const Body *body, const Pass *pass, int npass, int nitem, CrowdEnv *envs, Pose *poses, const Target *goals, int ticks, int from, const Log log,
              Raw *raws, Job *works, Item *itemss, const Params *P_, const uint8_t *tri_cmask, const uint8_t *node_cmask, const Liquid *liquid) {
    __shared__ Shared s;
    extern __shared__ char dyn_smem[];
    LiquidShared &c = *(LiquidShared *)dyn_smem;
    const Params &P = *P_;
    const size_t k = blockIdx.x, en = from+k, B = gridDim.x, nb = w.nb, one = P.nhand+P.nlink;
    if (threadIdx.x == 0) bind_crowd(s, envs[en], P);
    together();
    EnvView &ev = s.ev;
    if (threadIdx.x >= THREADS) {
        while (together(), c.job != LEAVE) loose_part(c.job, s, c, *liquid, int(en), w, body, ev, P, P.dt/P.substeps, tri_cmask, node_cmask);
        return;
    }
    constexpr size_t HEAD = HEAD_OF<Crowd>, ROWS = ROWS_OF<Crowd>;
    Raw *raw = raws+k*CROWD_RAW; Job *work = works+k*CROWD_WORK; Item *items = itemss+en*nitem;
    for (int t = 0; t < ticks; t++) {
        TickCtx ctx = tick_begin_dev(s, int(en), w, body, ev, goals+(t*B+k)*one, P, nullptr, nullptr);
        if (ctx.ok) {
            bool alive = true;
            WholeCtx &a = s.ctx;
            ONCE {
                a = {&s, body, &ev, &P, nullptr, nullptr, nullptr, nullptr, nullptr, int(en), int(nb), ctx.h, true, false};
                s.mechanisms = P.geared || P.nchain || P.nfeature || P.reel;
            }
            sync128();
            for (int sub = 0; sub < ctx.substeps; sub++) {
                if (P.seated) for (int p = threadIdx.x; p < P.npair; p += THREADS) ev.twist[p] = 0;
                if (sub%ctx.every == 0) {
                    if (!tick_search_dev(s, int(en), w, body, pass, npass, ev, poses, raw, work, items, P, tri_cmask, node_cmask, nullptr, sub, ctx.searches, true, nullptr, nullptr, ctx.reach)) { alive = false; break; }
                    loose_do(LOOK, s, c, *liquid, int(en), w, body, ev, P, ctx.h, tri_cmask, node_cmask);
                }
                tick_substep_prep_dev(s, w, body, ev, P, sub, ctx.substeps, ctx.h, true);
                tick_substep_warm_dev(s, body, ev, P, true, true);
                loose_do(BEGIN, s, c, *liquid, int(en), w, body, ev, P, ctx.h, tri_cmask, node_cmask);
                ONCE a.biased = true;
                sync128();
                whole_build_dev(a, !sub, sub%ctx.every == 0, true);
                if (s.overflow & OWNER_BAD_BIT) {
                    ONCE ev.diag->v[OVERFLOW_] = s.overflow&~(1<<30);
                    alive = false;
                    break;
                }
                contact_owner_clear(s.owner, s.nrow, 0, 0);
                whole_solve_dev(a, true, true);
                contact_owner_verify(s.owner, s, s.nrow, 0, 0);
                for (int r = 0; r < P.iterations && !(s.overflow & SOLVE_FAILED); r++) {
                    loose_do(SOLVE, s, c, *liquid, int(en), w, body, ev, P, ctx.h, tri_cmask, node_cmask);
                    whole_solve_dev(a, true, true, true);
                }
                if (s.overflow & SOLVE_FAILED) break;
                loose_do(MOVE, s, c, *liquid, int(en), w, body, ev, P, ctx.h, tri_cmask, node_cmask);
                tick_integrate_dev(s, w, body, ev, P, ctx.h, true);
                ONCE a.biased = false;
                sync128();
                whole_solve_dev(a, true, true);
                if (s.overflow & SOLVE_FAILED) break;
                tick_substep_diag_dev(s, w, body, ev, P, nullptr, nullptr, int(en), ctx.substeps, ctx.h, true);
            }
            // Particle workers have no tick checkpoint. Stop this copy on
            // the first unbalanced solve, keeping the failure visible.
            if (s.overflow & SOLVE_FAILED) {
                ONCE { ev.diag->v[OVERFLOW_] = s.overflow&~(1<<30); *ev.broken = 1; }
            } else if (alive) tick_end_dev(s, int(en), w, body, ev, poses, P, nullptr, nullptr, nullptr, nullptr);
        }
        sync128();
        if (log.states) {
            char *out = log.states+log.one*t;
            keep_bytes(out+k*HEAD, envs+en, HEAD); keep_bytes(out+B*HEAD+k*nb*sizeof(Pose), poses+en*nb, nb*sizeof(Pose));
            const int n = liquid->n; const float4 *x = liquid->x+en*n; V *at = (V *)(out+B*(HEAD+nb*sizeof(Pose)))+k*n;
            for (int i = threadIdx.x; i < n; i += THREADS) at[__float_as_int(x[i].w)] = v3(x[i]);
        }
        if (log.every && !k && (log.first+t)%log.every == 0) keep_bytes(log.rows+ROWS*((log.first+t)/log.every), &envs[en].nrow, ROWS);
        sync128();
    }
    if (!threadIdx.x) c.job = LEAVE;
    together();
}

__global__ void brim_kernel(const Feature *feat, const Edge *edge, uint8_t *brim, int n) {
    const int f = blockIdx.x*256+threadIdx.x;
    if (f >= n) return;
    int m = 0;
    for (int u = 0; u < 3; u++) { const int o = feat[f].e[u]; if (edge[o < 0 ? ~o : o].convex) m |= 1<<u; }
    brim[f] = m;
}

struct LiquidHost { Liquid o; std::vector<void *> held; std::vector<float4> start; };
std::map<const Sim *, LiquidHost> made;
template<class T> int room(LiquidHost &h, T *&to, size_t n) {
    CHECK(cudaMalloc(&to, sizeof(T)*n)); h.held.push_back(to);
    return cudaMemset(to, 0, sizeof(T)*n);
}
int begin(LiquidHost &h, int from, int to) {
    const Liquid &o = h.o;
    LEnv env{}; env.fresh = 1;
    for (int e = from; e < to; e++) {
        CHECK(cudaMemcpy(o.env+e, &env, sizeof env, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(o.x+size_t(e)*o.n, h.start.data(), sizeof(float4)*o.n, cudaMemcpyHostToDevice));
        CHECK(cudaMemset(o.v+size_t(e)*o.n, 0, sizeof(float4)*o.n));
    }
    return 0;
}
}

int liquid_launch(const Sim &s, void *const *a, int copies, int npass, int nitem, int ticks, int from) {
    liquid_kernel<<<copies, CREW, sizeof(LiquidShared)>>>(s.w, (const Body *)a[0], (const Pass *)a[1], npass, nitem, (CrowdEnv *)a[2], s.poses, (const Target *)a[3], ticks, from, *(const Log *)a[4],
                                                          (Raw *)a[5], (Job *)a[6], (Item *)a[7], (const Params *)a[8], (const uint8_t *)a[9], (const uint8_t *)a[10], s.liquid);
    return cudaGetLastError();
}

extern "C" int mesh_liquid(Sim *s, int n, const float *what, const float4 *start) {
    Work work;
    auto make = [&]() -> int {
        LiquidHost &h = made[s] = {}; Liquid &o = h.o;
        if (n < 1 || n > MAX_DROP || physics_vast(*s)) return cudaErrorInvalidValue;
        memcpy(&o.d, what, 10*sizeof(float)); o.n = n;
        h.start.assign(start, start+n);
        const size_t B = s->batch, N = B*n;
        CHECK(room(h, o.env, B)); CHECK(room(h, o.x, N)); CHECK(room(h, o.v, N)); CHECK(room(h, o.x2, N)); CHECK(room(h, o.v2, N)); CHECK(room(h, o.start, B*(BUCKETS+1))); CHECK(room(h, o.cell, N)); CHECK(room(h, o.seen, KEPT*N)); CHECK(room(h, o.nseen, N)); CHECK(room(h, o.many, N));
        CHECK(room(h, o.side, CLOSE*N)); CHECK(room(h, o.wall, SIDES*N));
        for (float **p : {&o.c, &o.rate, &o.press, &o.way, &o.way1}) CHECK(room(h, *p, N));
        for (float4 **p : {&o.star, &o.left, &o.gone, &o.q, &o.p, &o.walled}) CHECK(room(h, *p, N));
        CHECK(room(h, o.pre, 6*N));
        uint8_t *brim; CHECK(room(h, brim, s->w.ntri)); o.brim = brim; brim_kernel<<<(s->w.ntri+255)/256, 256>>>(s->w.feat, s->w.edge, brim, s->w.ntri);
        CHECK(room(h, s->liquid, 1)); CHECK(cudaMemcpy(s->liquid, &o, sizeof o, cudaMemcpyHostToDevice));
        static const int attr = [] {
            cudaFuncSetAttribute((const void *)liquid_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
            cudaFuncSetAttribute((const void *)liquid_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(LiquidShared)));
            return 0;
        }();
        (void)attr;
        return begin(h, 0, s->batch);
    };
    return fail(make());
}

extern "C" int mesh_liquid_state(Sim *s, int env, int set, void *blob, long long *bytes) {
    Work work;
    auto go = [&]() -> int {
        LiquidHost &h = made.at(s); const Liquid &o = h.o;
        if (set == 2) return begin(h, env < 0 ? 0 : env, env < 0 ? s->batch : env+1);
        if (env < 0 || env >= s->batch) return cudaErrorInvalidValue;
        const size_t e = env;
        const std::pair<void *, size_t> parts[] = {{o.x+e*o.n, sizeof(float4)*o.n}, {o.v+e*o.n, sizeof(float4)*o.n}, {o.nseen+e*o.n, sizeof(int)*o.n}, {o.seen+e*o.n*KEPT, sizeof(LSeen)*o.n*KEPT}, {o.env+e, sizeof(LEnv)}};
        size_t at = 0;
        for (auto [p, n] : parts) {
            if (blob) CHECK(set ? cudaMemcpy(p, (char *)blob+at, n, cudaMemcpyHostToDevice) : cudaMemcpy((char *)blob+at, p, n, cudaMemcpyDeviceToHost));
            at += n;
        }
        *bytes = (long long)at;
        return 0;
    };
    return fail(go());
}

const float4 *liquid_places(const Sim &s, int &n, float &d) { const Liquid &o = made.at(&s).o; n = o.n; d = o.d; return o.x; }
int liquid_count(const Sim &s) { return made.at(&s).o.n; }
void liquid_destroy(Sim &s) {
    liquid_unseen(s);
    auto h = made.find(&s);
    if (h == made.end()) return;
    for (void *p : h->second.held) cudaFree(p);
    made.erase(h); s.liquid = nullptr;
}
