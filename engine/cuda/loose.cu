// Grains: host setup, state I/O, and 256-thread block kernel calling tick_step() via separate compilation.
#include "unified_iface.h"
#include "geom_helpers.h"
#include "mover.h"
#include "loose.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <vector>

namespace {
#include "grain_tick.h"

__global__ void __launch_bounds__(CREW, 1)
loose_kernel(const World w, const Body *body, const Pass *pass, int npass, int nitem, CrowdEnv *envs, Pose *poses, const Target *goals, int ticks, int from, const Log log,
             Raw *raws, Job *works, Item *itemss, const Params *P_, const uint8_t *tri_cmask, const uint8_t *node_cmask, const Loose *loose) {
    __shared__ Shared s;
    extern __shared__ char dyn_smem[];
    LooseShared &c = *(LooseShared *)dyn_smem;
    const Params &P = *P_;
    const size_t k = blockIdx.x, en = from+k, B = gridDim.x, nb = w.nb, one = P.nhand+P.nlink;
    if (threadIdx.x == 0) bind_crowd(s, envs[en], P);
    together();
    EnvView &ev = s.ev;
    if (threadIdx.x >= THREADS) {
        while (together(), c.job != LEAVE) loose_part(c.job, s, c, *loose, int(en), w, body, ev, P, P.dt/P.substeps, tri_cmask, node_cmask);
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
                a = {&s, body, &ev, &P, nullptr, nullptr, nullptr, nullptr, nullptr, int(en), int(nb), ctx.h, true};
                s.mechanisms = P.geared || P.nchain || P.nfeature || P.reel;
            }
            sync128();
            for (int sub = 0; sub < ctx.substeps; sub++) {
                if (P.seated) for (int p = threadIdx.x; p < P.npair; p += THREADS) ev.twist[p] = 0;
                if (sub%ctx.every == 0) {
                    if (!tick_search_dev(s, int(en), w, body, pass, npass, ev, poses, raw, work, items, P, tri_cmask, node_cmask, nullptr, sub, ctx.searches, true, nullptr, nullptr, ctx.reach)) { alive = false; break; }
                    loose_do(LOOK, s, c, *loose, int(en), w, body, ev, P, ctx.h, tri_cmask, node_cmask);
                }
                tick_substep_prep_dev(s, w, body, ev, P, sub, ctx.substeps, ctx.h, true);
                tick_substep_warm_dev(s, body, ev, P, true, true);
                loose_do(BEGIN, s, c, *loose, int(en), w, body, ev, P, ctx.h, tri_cmask, node_cmask);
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
                    loose_do(SOLVE, s, c, *loose, int(en), w, body, ev, P, ctx.h, tri_cmask, node_cmask);
                    whole_solve_dev(a, true, true, true);
                }
                if (s.overflow & SOLVE_FAILED) break;
                loose_do(MOVE, s, c, *loose, int(en), w, body, ev, P, ctx.h, tri_cmask, node_cmask);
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
            const int n = loose->n; V *at = (V *)(out+B*(HEAD+nb*sizeof(Pose)))+k*n;
            for (int i = threadIdx.x; i < n; i += THREADS) at[i] = v3(loose->grain[en*n+i].x);
        }
        if (log.every && !k && (log.first+t)%log.every == 0) keep_bytes(log.rows+ROWS*((log.first+t)/log.every), &envs[en].nrow, ROWS);
        sync128();
    }
    if (!threadIdx.x) c.job = LEAVE;
    together();
}

struct LooseHost { Loose o; Loose *card; LooseView view; std::vector<void *> held; std::vector<Grain> start; };
std::map<const Sim *, LooseHost> made;
template<class T> int put(LooseHost &h, const T *&to, const T *from, size_t n) {
    T *p; CHECK(cudaMalloc(&p, sizeof(T)*std::max<size_t>(n, 1))); h.held.push_back(p); to = p;
    return n ? cudaMemcpy(p, from, sizeof(T)*n, cudaMemcpyHostToDevice) : 0;
}
template<class T> int room(LooseHost &h, T *&to, size_t n) {
    CHECK(cudaMalloc(&to, sizeof(T)*n)); h.held.push_back(to);
    return cudaMemset(to, 0, sizeof(T)*n);
}
int begin(LooseHost &h, int from, int to) {
    const Loose &o = h.o;
    const GEnv env = [] { GEnv e{}; e.fresh = 1; return e; }();
    for (int e = from; e < to; e++) {
        CHECK(cudaMemcpy(o.env+e, &env, sizeof env, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(o.grain+size_t(e)*o.n, h.start.data(), sizeof(Grain)*o.n, cudaMemcpyHostToDevice));
        CHECK(cudaMemset(o.first+size_t(e)*(o.n+1), 0, sizeof(int)*(o.n+1)));
    }
    return 0;
}
}

int loose_launch(const Sim &s, void *const *a, int copies, int npass, int nitem, int ticks, int from) {
    loose_kernel<<<copies, CREW, sizeof(LooseShared)>>>(s.w, (const Body *)a[0], (const Pass *)a[1], npass, nitem, (CrowdEnv *)a[2], s.poses, (const Target *)a[3], ticks, from, *(const Log *)a[4],
                                                        (Raw *)a[5], (Job *)a[6], (Item *)a[7], (const Params *)a[8], (const uint8_t *)a[9], (const uint8_t *)a[10], s.loose);
    return cudaGetLastError();
}

extern "C" int mesh_loose(Sim *s, const int *count, const Shape *shape, const int *kind, const Grain *start) {
    Work work;
    auto make = [&]() -> int {
        LooseHost &h = made[s] = {}; Loose &o = h.o;
        o.nshape = count[0]; o.n = count[1];
        if (o.nshape > MAX_SHAPE || o.n > MAX_GRAIN || o.n < 1 || physics_vast(*s)) return cudaErrorInvalidValue;
        for (int i = 0; i < o.nshape; i++) o.shape[i] = shape[i];
        h.start.assign(start, start+o.n);
        CHECK(put(h, o.kind, kind, o.n));
        o.cands = 16*o.n+64; o.rows = 16*o.n+64;
        const size_t B = s->batch, n = B*o.n;
        CHECK(room(h, o.env, B)); CHECK(room(h, o.grain, n)); CHECK(room(h, o.was, n)); CHECK(room(h, o.near, B*o.cands)); CHECK(room(h, o.spot, B*o.cands*SPOTS)); CHECK(room(h, o.count, B*(o.cands+1)));
        CHECK(room(h, o.row, 2*B*o.rows)); CHECK(room(h, o.first, B*(o.n+1))); CHECK(room(h, o.link, B*(o.n+1))); CHECK(room(h, o.links, B*o.rows)); CHECK(room(h, o.fill, B*(o.n+1)));
        CHECK(room(h, o.had, 2*n)); CHECK(room(h, o.pre, 21*n)); CHECK(room(h, o.own, 6*n)); CHECK(room(h, o.side, 3*FULL*n)); CHECK(room(h, o.with, FULL*n)); CHECK(room(h, o.left, 2*n)); CHECK(room(h, o.gone, 2*n)); CHECK(room(h, o.q, 2*n));
        LooseView &v = h.view; v = {}; v.n = o.n; v.kind = o.kind;
        for (int i = 0; i < o.nshape; i++) v.shapes.add(shape[i].body);
        for (int m = o.n;; m = (m+3)/4) { v.from[v.levels] = v.boxes; v.many[v.levels++] = m; v.boxes += m; if (m == 1) break; }
        CHECK(room(h, v.pose, n)); CHECK(room(h, v.order, n)); CHECK(room(h, v.low, B*v.boxes)); CHECK(room(h, v.high, B*v.boxes));
        const Loose *card; CHECK(put(h, card, &o, 1)); v.shape = card->shape; s->loose = h.card = const_cast<Loose *>(card);
        static const int attr = [] {
            cudaFuncSetAttribute((const void *)loose_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute((const void *)loose_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(LooseShared)));
            return 0;
        }();
        (void)attr;
        return begin(h, 0, s->batch);
    };
    return fail(make());
}

extern "C" int mesh_loose_state(Sim *s, int env, int set, void *blob, long long *bytes) {
    Work work;
    auto go = [&]() -> int {
        LooseHost &h = made.at(s); const Loose &o = h.o;
        if (set == 2) return begin(h, env < 0 ? 0 : env, env < 0 ? s->batch : env+1);
        if (env < 0 || env >= s->batch) return cudaErrorInvalidValue;
        const size_t e = env; GEnv v;
        if (set) memcpy(&v, (char *)blob+sizeof(Grain)*o.n, sizeof v); else CHECK(cudaMemcpy(&v, o.env+e, sizeof v, cudaMemcpyDeviceToHost));
        const std::pair<void *, size_t> parts[] = {{o.grain+e*o.n, sizeof(Grain)*o.n}, {o.env+e, sizeof(GEnv)}, {o.was+e*o.n, sizeof(Was)*o.n}, {o.first+e*(o.n+1), sizeof(int)*(o.n+1)}, {o.row+(2*e+v.flip)*o.rows, sizeof(GRow)*v.nrow}};
        size_t at = 0;
        for (auto [p, n] : parts) {
            if (blob && n) CHECK(set ? cudaMemcpy(p, (char *)blob+at, n, cudaMemcpyHostToDevice) : cudaMemcpy((char *)blob+at, p, n, cudaMemcpyDeviceToHost));
            at += n;
        }
        *bytes = (long long)at;
        return 0;
    };
    return fail(go());
}

const LooseView &loose_view(const Sim &s, const Grain *&grains) { const LooseHost &h = made.at(&s); grains = h.o.grain; return h.view; }
int loose_count(const Sim &s) { return made.at(&s).o.n; }
void loose_destroy(Sim &s) {
    loose_unseen(s);
    auto h = made.find(&s);
    if (h == made.end()) return;
    for (void *p : h->second.held) cudaFree(p);
    made.erase(h); s.loose = nullptr;
}
