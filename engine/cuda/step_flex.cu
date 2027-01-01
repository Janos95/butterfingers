// 255-reg/thread kernels for cables, soft bodies, and crowded scenes (2 blocks/SM).
#include "unified_iface.h"
#include "cable.h"
#include "soft_shared.h"

namespace {
constexpr int MAX_REFINEMENT = 8;
constexpr size_t CORD = offsetof(CableEnv, lam);
constexpr size_t CHEAD = HEAD_OF<Crowd>, CROWS = ROWS_OF<Crowd>;
constexpr size_t SOFT_ALIGNED = (sizeof(SoftShared)+15)&~size_t(15);

// The poses and cable x/v/lam are published only after the final solve.
// Contact impulses and the residuals carried to the next solve change during a trial.
// A restored broad phase must rebuild its lists: their item buffers are scratch.
__device__ __noinline__ void tick_backup(CrowdEnv &c, CableEnv *cable, const Soft *soft,
                                          int en, int npass, int npair, bool restore) {
    Crowd &live = c;
    const Crowd &src = restore ? c.saved : live;
    Crowd &dst = restore ? live : c.saved;
    const int n = src.nrow;
    keep_bytes(&dst, &src, offsetof(Crowd, warm));
    keep_bytes(dst.warm, src.warm, n*sizeof(Warm));
    keep_bytes(dst.arm, src.arm, sizeof(src.arm));
    keep_bytes(dst.turn, src.turn, n*sizeof(V));
    keep_bytes(dst.tie, src.tie, sizeof(src.tie));
    keep_bytes(dst.click, src.click, sizeof(src.click));
    keep_bytes(dst.meta, src.meta, n*sizeof(RowMeta));
    keep_bytes(dst.prev_pose, src.prev_pose, offsetof(Crowd, groove)-offsetof(Crowd, prev_pose));
    keep_bytes(dst.groove, src.groove, npair*sizeof(Groove));
    if (restore) {
        keep_bytes(c.owe, c.saved_owe, sizeof(c.owe));
        for (int p = threadIdx.x; p < npass; p += THREADS) c.list[p] = {-1};
        ONCE c.whole.n = 0;
    } else keep_bytes(c.saved_owe, c.owe, sizeof(c.owe));
    if (cable) {
        CableEnv &a = cable[en];
        if (restore) {
            ONCE a.nrow = a.saved_nrow;
            keep_bytes(a.row, a.saved_row, a.saved_nrow*sizeof(CRow));
        } else {
            ONCE a.saved_nrow = a.nrow;
            keep_bytes(a.saved_row, a.row, a.nrow*sizeof(CRow));
        }
    }
    if (soft) soft_tick_backup(*soft, en, restore);
    sync128();
}

D void tick_flex(Shared &s, CableShared *cs, SoftShared *c_soft, const Soft *soft_all,
                 int en, const World &w, const Body *body, const Pass *pass, int npass, EnvView &e, Pose *poses, const Target *goals,
                 Raw *raw, Job *work, Item *items, const Params &P, const Cord *cord, CableEnv *cables,
                 const uint8_t *tri_cmask, const uint8_t *node_cmask, bool roll, bool tied, int refinement, bool precise) {
    const int tid = threadIdx.x, nb = w.nb;
    TickCtx ctx = tick_begin_dev(s, en, w, body, e, goals, P, cord, cables, refinement);
    if (!ctx.ok) return;
    const int nn = cord ? cord->n : 0;
    if (soft_all && soft_all->parent) { place_roots_dev(s, *soft_all, en); sync128(); }
    if (cord) {
        const Cord &C = *cord; CableEnv &c = cables[en];
        for (int i = tid; i < nn; i += THREADS) { cs->x[i] = c.x[i]; cs->v[i] = c.v[i]; cs->lam[i] = c.lam[i]; }
        for (int i = tid; i < nn; i += THREADS) if (C.glue[i] >= 0) cs->x[i] = s.pose[C.glue[i]]*C.at[i];
    }
    WholeCtx &a = s.ctx;
    ONCE {
        a = {&s, body, &e, &P, soft_all, c_soft, cord, cs, cord ? cables+en : nullptr, en, nb, ctx.h, true, false, precise};
        s.mechanisms = P.geared || P.nchain || P.nfeature || P.reel || (soft_all && soft_all->npin);
    }
    sync128();
    for (int sub = 0; sub < ctx.substeps; sub++) {
        if (P.seated) for (int p = tid; p < P.npair; p += THREADS) e.twist[p] = 0;
        if (sub%ctx.every == 0) {
            if (!tick_search_dev(s, en, w, body, pass, npass, e, poses, raw, work, items, P, tri_cmask, node_cmask, soft_all, sub, ctx.searches, roll, cord, cord ? cs->x : nullptr, ctx.reach)) return;
            if (cord) cable_search_dev(s, *cs, *cord, cables[en], w, body, P, tri_cmask, node_cmask, nn, nb, ctx.searches, ctx.reach);
            if (soft_all && !soft_all->bank.n) soft_search_dev(s, *c_soft, *soft_all, en, w, body, P, ctx.h, refinement);
        }
        if (cord) cable_substep_prep_dev(s, *cs, *cord, cables[en], P, nn, ctx.h);
        tick_substep_prep_dev(s, w, body, e, P, sub, ctx.substeps, ctx.h, tied);
        if (soft_all && soft_all->bank.n)
            finger_search_dev(s, soft_all->bank, en, w, body, e, ctx.h);
        tick_substep_warm_dev(s, body, e, P, roll, tied);
        if (soft_all && !soft_all->bank.n) {
            soft_begin_dev(s, *c_soft, *soft_all, en, w, body, e, P, ctx.h);
            if (cord) mixed_search_dev(*soft_all, size_t(en), *cord, *cs, cables[en], ctx.h);
        }
        ONCE a.biased = true;
        sync128();
        whole_build_dev(a, !sub, sub%ctx.every == 0, tied);
        if (s.overflow & OWNER_BAD_BIT) { ONCE e.diag->v[OVERFLOW_] = s.overflow&~(1<<30); return; }
        const int bank = soft_all ? soft_all->bank.n : 0;
        const int ns = !soft_all ? 0 : bank ? bank : soft_all->env[en].nrow;
        const int nc = cord ? a.cable->nrow : 0, nm = cord ? a.cable->nmixed : 0;
        contact_owner_clear(s.owner, s.nrow, ns, nc, nm);
        whole_solve_dev(a, roll, tied);
        if (bank) for (int i = tid; i < min(bank, OWNER_MAX_SOFT); i += THREADS) {
            const bool active = soft_all->bank.row[size_t(en)*bank+i].b >= 0;
            if (s.owner->soft[i] != unsigned(active)) atomicOr(&s.overflow, OWNER_BAD_BIT);
        }
        sync128();
        ONCE if (ns > OWNER_MAX_SOFT || nc > OWNER_MAX_CABLE || nm > OWNER_MAX_MIXED) s.overflow |= OWNER_BAD_BIT;
        contact_owner_verify(s.owner, s, s.nrow, bank ? 0 : ns, nc, nm);
        if (s.overflow & SOLVE_FAILED) return;
        if (soft_all && !bank) soft_move_dev(s, *c_soft, *soft_all, en, e, P, ctx.h);
        tick_integrate_dev(s, w, body, e, P, ctx.h, tied);
        if (cord) { const Cord &C = *cord; for (int i = tid; i < nn; i += THREADS) if (C.glue[i] < 0) cs->x[i] += cs->v[i]*ctx.h; }
        ONCE a.biased = false;
        sync128();
        whole_solve_dev(a, roll, tied);
        if (s.overflow & SOLVE_FAILED) return;
        if (cord) sync128();
        tick_substep_diag_dev(s, w, body, e, P, cord, cables, en, ctx.substeps, ctx.h, tied);
        if (soft_all && soft_all->parent) place_roots_dev(s, *soft_all, en);
        if (soft_all && soft_all->bank.n) finger_move_dev(s, *soft_all, size_t(en), e, ctx.h);
        if (cord) { const Cord &C = *cord; for (int i = tid; i < nn; i += THREADS) if (C.glue[i] >= 0) cs->x[i] = s.pose[C.glue[i]]*C.at[i]; }
    }
    if (cord) { CableEnv &c = cables[en]; for (int i = tid; i < nn; i += THREADS) { c.x[i] = cs->x[i]; c.v[i] = cs->v[i]; c.lam[i] = cs->lam[i]; } }
    tick_end_dev(s, en, w, body, e, poses, P, cord, cord ? cs->x : nullptr, cables, soft_all);
}

__global__ void __launch_bounds__(THREADS, 2)
crowd_kernel(const World w, const Body *body, const Pass *pass, int npass, int nitem, CrowdEnv *envs, Pose *poses, const Target *goals, int ticks, int from, const Log log,
             Raw *raws, Job *works, Item *itemss, const Params *P_, const Cord *cord, CableEnv *cables, const uint8_t *tri_cmask, const uint8_t *node_cmask, const Soft *soft, bool roll, bool tied) {
    __shared__ Shared s;
    extern __shared__ char dyn_smem[];
    SoftShared *c_soft = soft ? (SoftShared *)dyn_smem : nullptr;
    CableShared *cs = cord ? (CableShared *)(dyn_smem+(soft ? SOFT_ALIGNED : 0)) : nullptr;
    const Params &P = *P_;
    const size_t k = blockIdx.x, en = from+k, B = gridDim.x, nb = w.nb, one = P.nhand+P.nlink;
    if (threadIdx.x == 0) bind_crowd(s, envs[en], P);
    sync128();
    EnvView &ev = s.ev;
    for (int t = 0; t < ticks; t++) {
        const Target *target = goals+(t*B+k)*one;
        if (target->gap >= -1 && !*ev.broken) {
            CrowdEnv &c = envs[en];
            tick_backup(c, cables, soft, int(en), npass, P.npair, false);
            // Only after refinement fails, retry at the same step size with
            // incremental joint speeds and cable impulses to avoid cancellation.
            for (int refine = 1; ; refine *= 2) {
                const bool precise = refine > MAX_REFINEMENT;
                tick_flex(s, cs, c_soft, soft, int(en), w, body, pass, npass, ev, poses, target,
                          raws+k*CROWD_RAW, works+k*CROWD_WORK, itemss+en*nitem, P, cord, cables,
                          tri_cmask, node_cmask, roll, tied, min(refine, MAX_REFINEMENT), precise);
                sync128();
                if (!(s.overflow & SOLVE_FAILED)) {
                    if (refine > 1) ONCE ev.diag->v[OVERFLOW_] = (s.overflow|SOLVE_RECOVERED)&~(1<<30);
                    break;
                }
                // Discard even the successful substeps of this attempt. Keep
                // the last residual for diagnosis only if no attempt succeeds.
                const bool stop = precise || (refine == MAX_REFINEMENT && !(P.geared || P.reel || cord)) ||
                                  (s.overflow & ~(SOLVE_LIMIT|SOLVE_RECOVERED|PCG_LIMIT|SOLVE_FAILED));
                if (stop) {
                    ONCE {
                        c.saved.diag = c.diag;
                        c.saved.diag.v[OVERFLOW_] = s.overflow&~(1<<30);
                        c.saved.broken = 1;
                    }
                    sync128();
                }
                tick_backup(c, cables, soft, int(en), npass, P.npair, true);
                if (stop) break;
            }
        }
        sync128();
        if (log.states) {
            char *out = log.states+log.one*t;
            keep_bytes(out+k*CHEAD, envs+en, CHEAD); keep_bytes(out+B*CHEAD+k*nb*sizeof(Pose), poses+en*nb, nb*sizeof(Pose));
            if (cord) keep_bytes(out+B*(CHEAD+nb*sizeof(Pose))+k*CORD, cables+en, CORD);
            if (soft) soft_keep_dev(*soft, int(en), (V *)(out+B*(CHEAD+nb*sizeof(Pose)+(cord ? CORD : 0)))+k*soft->n);
        }
        if (log.every && !k && (log.first+t)%log.every == 0) keep_bytes(log.rows+CROWS*((log.first+t)/log.every), &envs[en].nrow, CROWS);
        sync128();
    }
}
}

void flex_init_attrs() {
    cudaFuncSetAttribute((const void *)crowd_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
    const int max_dyn = int(SOFT_ALIGNED+sizeof(CableShared));
    cudaFuncSetAttribute((const void *)crowd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
}

int launch_crowd_step(int copies, const World &w, const Body *body, const Pass *pass, int npass, int nitem, CrowdEnv *envs, Pose *poses, const Target *goals, int ticks, int from, const Log &log,
                      Raw *raws, Job *works, Item *itemss, const Params *P, const Cord *cord, CableEnv *cables, const uint8_t *tri_cmask, const uint8_t *node_cmask, const Soft *soft, bool roll, bool tied) {
    const size_t dyn = soft ? (cord ? SOFT_ALIGNED+sizeof(CableShared) : sizeof(SoftShared)) : (cord ? sizeof(CableShared) : 0);
    crowd_kernel<<<copies, THREADS, dyn>>>(w, body, pass, npass, nitem, envs, poses, goals, ticks, from, log, raws, works, itemss, P, cord, cables, tri_cmask, node_cmask, soft, roll, tied);
    return cudaGetLastError();
}
