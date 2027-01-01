// Soft bodies (sheets, rubber, elastic beams, shells, glue, reels): compiled once.
#include "soft_shared.h"
#include "soft_history.h"
#include "cable.h"

__device__ void mixed_product_dev(WholeCtx &, const V *, float4 *);
__device__ void mixed_residual_dev(WholeCtx &, float4 *, bool, float, bool);

namespace {
using ::meet;
using ::sym;
#include "soft_tick.h"
}

__device__ void soft_search_dev(Shared &s, SoftShared &c, const Soft &o, int en, const World &w, const Body *body, const Params &P, float h, int refinement) {
    soft_search(s, c, o, en, w, body, P, h, refinement);
}
__device__ void soft_begin_dev(Shared &s, SoftShared &c, const Soft &o, int en, const World &w, const Body *body, EnvView &e, const Params &P, float h) {
    soft_begin(s, c, o, en, w, body, e, P, h);
}
__device__ void soft_move_dev(Shared &s, SoftShared &c, const Soft &o, int en, EnvView &e, const Params &P, float h) {
    soft_move(s, c, o, en, e, P, h);
}
__device__ void place_roots_dev(const Shared &s, const Soft &o, int en) {
    place_roots(s, o, en);
}
__device__ void soft_keep_dev(const Soft &o, int en, V *to) {
    soft_keep(o, en, to);
}

// Between search and CCD the aligned candidate rows are scratch. The
// condensed solve advances q, the full solve advances velocity and impulse.
// A modal finger only updates its contact multiplier until post_substep.
D void soft_checkpoint(WholeCtx &ctx, bool restore, bool restart) {
    const Soft &o = *ctx.soft;
    if (o.bank.n) return;
    const SoftHere H{o, size_t(ctx.en)};
    static_assert(NEAR_CORNERS*sizeof(SRow) >= 4*MAX_SOFT*sizeof(float4));
    static_assert(alignof(SRow) >= alignof(float4));
    auto *saved = reinterpret_cast<float4 *>(H.of(o.raw, o.rows));
    // The last accepted Newton iterate must never overwrite the initial state.
    if (restart) saved += 2*o.n;
    const bool large = restart || ctx.s->ext->use_pcg;
    float4 *v = large ? H.v() : H.of(o.q, o.n);
    for (int i = threadIdx.x; i < o.n; i += THREADS) {
        if (restore) {
            v[i] = saved[i];
            if (large) H.imp()[i] = saved[o.n+i];
        } else {
            saved[i] = v[i];
            if (large) saved[o.n+i] = H.imp()[i];
        }
    }
}

__device__ void soft_checkpoint_dev(WholeCtx &ctx, bool restore) {
    soft_checkpoint(ctx, restore, false);
}

__device__ void large_restart(WholeCtx &ctx, bool restore) {
    if (ctx.biased && ctx.soft && ctx.s->ext->use_pcg)
        soft_checkpoint(ctx, restore, true);
}

__device__ void large_pre_build(WholeCtx &ctx) { register_mesh(ctx); }
__device__ void large_linearize(WholeCtx &ctx, bool slopes, float share, bool first) {
    mesh_linearize(ctx, slopes, share, first && !ctx.retry);
    // A Newton retry starts from the original velocities. Refresh its
    // contact diagonal once, before beginning a new CG recurrence.
    if (first && ctx.retry && ctx.ss->net_status == 1) {
        const bool ok = net_factor(SoftHere{*ctx.soft, size_t(ctx.en)}, ctx.h);
        ONCE ctx.ss->net_status = ok ? 1 : -1;
    }
}
__device__ void large_precond_rigid(WholeCtx &ctx) { mesh_precond_rigid(ctx); }
__device__ void large_coupled_step(WholeCtx &ctx) { mesh_pcg(ctx); }
__device__ void large_steep(WholeCtx &ctx, float alpha, float share) { mesh_steep(ctx, alpha); }
__device__ void large_advance(WholeCtx &ctx, float alpha, float share, bool take) { mesh_advance(ctx, alpha); }

// Capture the selectors before the corresponding headers can change.
// Scratch (including the reel column, Bank rows, and patch factors) is
// rebuilt before use. Reel angle and speed are part of the rigid state.
__device__ void soft_tick_backup(const Soft &o, int en, bool restore) {
    unsigned *saved = o.history+size_t(en)*o.history_words;
    if (!restore && !o.bank.n) ONCE {
        saved[0] = o.env[en].nrow;
        saved[1] = o.env[en].flip;
        saved[2] = o.ccd_cap ? 1+o.ccd_pairs[size_t(en)*o.ccd_cap].x : 0;
    }
    meet();
    const int rows = saved[0], flip = saved[1], pairs = saved[2];
    saved += 3;
    auto transfer = [&](unsigned *data, unsigned *slot, size_t words) {
        unsigned *to = restore ? data : slot;
        const unsigned *from = restore ? slot : data;
        for (size_t i = threadIdx.x; i < words; i += THREADS) to[i] = from[i];
    };
    soft_history(o, en, flip, rows, pairs, [&](auto *p, size_t index, int capacity, int live) {
        constexpr size_t stride = sizeof(*p)/sizeof(unsigned);
        if (live) transfer(reinterpret_cast<unsigned *>(p+index*capacity), saved, stride*live);
        saved += stride*capacity;
    });
    if (o.npin) transfer(reinterpret_cast<unsigned *>(o.holes+size_t(en)*o.npin),
                         reinterpret_cast<unsigned *>(o.saved_holes+size_t(en)*o.npin), sizeof(Hole)*o.npin/sizeof(unsigned));
    if (o.glue) transfer(reinterpret_cast<unsigned *>(o.bond+size_t(en)*o.n),
                         reinterpret_cast<unsigned *>(o.saved_bond+size_t(en)*o.n), sizeof(Bond)*o.n/sizeof(unsigned));
    if (restore && o.nwall) ONCE o.factor_step[en] = 0;
    meet();
}
