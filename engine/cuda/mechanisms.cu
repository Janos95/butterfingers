// Generalized mechanism rows in the same Newton system as body contacts.
#include "unified_iface.h"
#include "soft.h"
#include "../build/feature_data.h"

namespace {
#include "chain.h"
#include "forces.h"
#include "pinboard.h"
#include "transmission.h"

D int needles(const WholeCtx &c) { return c.soft ? c.soft->npin : 0; }

D float speed(const WholeCtx &c, const MechanismRow &r, bool direction) {
    const Whole &W = *c.s->whole;
    if (r.joint) {
        auto rate = [&](int b) {
            if (!b) return 0.f;
            if (direction) return W.d[b][0];
            // On retry retain small Newton corrections when the starting
            // speed and W.x nearly cancel, just as for joint friction.
            if (c.precise && !W.still[b]) return W.joint[b].v;
            const Body &m = c.body[b];
            const Kin &k = c.s->kin[b];
            return W.x[b][0]+(m.tie ? joint_speed(*c.s,c.e->tie[m.tie-1],c.e->tie+m.root-1)
                                     : dot(m.axis,m.kind == SLIDE ? k.v : k.w));
        };
        return r.force.x*rate(r.a)+r.force.y*rate(r.b);
    }
    auto twist = [&](int b) {
        if (!b) return Twist{};
        if (direction) return W.goes[b];
        const Kin &k = c.s->kin[b];
        return Twist{k.v+W.gone[b].v,k.w+W.gone[b].w};
    };
    const Twist a = twist(r.a), b = twist(r.b);
    return dot(r.force,a.v-b.v)+dot(r.ta,a.w)+dot(r.tb,b.w);
}

D float law(const MechanismRow &r, float v, bool biased, float share, float &K) {
    const float bias = biased || r.elastic ? r.bias : fmaxf(0.f,r.lo == 0 ? r.bias : 0.f);
    const float slope = 1/(r.elastic ? r.R : share*r.R);
    const float j = (r.elastic ? 0.f : r.lam)-(v+bias)*slope;
    K = j >= r.lo && j <= r.hi ? slope : 0.f;
    return clamp(j,r.lo,r.hi);
}

// Each row contributes J^T j and J^T K J. Direct assembly allows a pin
// loop longer than the pool of condensed multi-body elements.
D void assemble(WholeCtx &c, MechanismRow &r, bool slopes, float share, bool first) {
    if (!r.R) return;
    Whole &W = *c.s->whole;
    if (first) {
        if (c.retry) r.lam = r.old;
        else r.old = r.lam;
    }
    float K = 0;
    const float j = (slopes ? law(r,speed(c,r,false),c.biased,share,K) : r.lam)-r.old;
    const int n = r.joint ? 1 : 6;
    const float J[2][6] = {{r.force.x,r.force.y,r.force.z,r.ta.x,r.ta.y,r.ta.z},
                           {r.joint ? r.force.y : -r.force.x,-r.force.y,-r.force.z,r.tb.x,r.tb.y,r.tb.z}};
    for (int u = 0; u < (r.b ? 2 : 1); ++u) {
        const int a = u ? r.b : r.a;
        if (W.still[a]) { W.held[a] += J[u][0]*j; continue; }
        for (int i = 0; i < n; ++i) W.r[a][i] += J[u][i]*j;
        if (!K) continue;
        for (int v = 0; v < (r.b ? 2 : 1); ++v) {
            const int b = v ? r.b : r.a;
            const int k = W.where[a][b];
            if (k < 0 || W.still[b]) continue;
            for (int i = 0; i < n; ++i) for (int l = 0; l < n; ++l)
                W.block[k][6*i+l] += J[u][i]*K*J[v][l];
        }
    }
}

// Links on alternate edges share no coordinates. Gears share a driver only
// during assembly; steep and advance touch each gear independently.
template<class F> D void visit(WholeCtx &c, F f) {
    MechanismState &m = c.s->whole->mech;
    const int i = threadIdx.x;
    if (c.p->nchain) for (int parity = 0; parity < 2; ++parity) {
        const int k = 2*i+parity;
        if (k < c.p->nchain) for (auto &r : m.pins[k]) f(r);
        sync128();
    }
    if (i < needles(c)) for (auto &r : m.needle[i]) if (r.R) f(r);
    if (c.p->geared) for (int k = i; k < m.gears; k += THREADS) f(m.gear[k]);
    ONCE if (c.p->reel && c.biased && m.reel.R) f(m.reel);
}

D float reduce(Shared &s, float x, bool maximum) {
    auto merge = [&](float a, float b) { return maximum ? fmaxf(a,b) : a+b; };
    const int i = threadIdx.x;
    for (int d = WARP>>1; d; d >>= 1) x = merge(x,__shfl_down_sync(~0u,x,d));
    if (!(i&(WARP-1))) s.tell[i>>WARP_SHIFT][0] = x;
    sync128();
    if (!i) for (int k = 1; k < WARPS; ++k) x = merge(x,s.tell[k][0]);
    return x;
}
}

__device__ void shaft_contacts_dev(Shared &s, const Soft &o, Raw *raw, const Params &P) {
    shaft_contacts(s,o,raw,P);
}

__device__ void mech_pre_build(WholeCtx &c) {
    const int i = threadIdx.x;
    if (i < c.p->nchain) chain_rows(c,i);
    if (i < needles(c)) needle_rows(c,i);
    ONCE {
        if (c.p->geared) gear_rows(c);
        if (c.p->nfeature) force_rows(c);
        if (c.p->reel) ext_add_edge(c.s->ext,c.p->reel,c.p->reel);
    }
}

__device__ void mech_linearize(WholeCtx &c, bool slopes, float share, bool first) {
    MechanismState &m = c.s->whole->mech;
    const int i = threadIdx.x;
    if (c.p->nchain) for (int parity = 0; parity < 2; ++parity) {
        const int k = 2*i+parity;
        if (k < c.p->nchain) for (auto &r : m.pins[k]) assemble(c,r,slopes,share,first);
        sync128();
    }
    if (i < needles(c)) for (auto &r : m.needle[i]) if (r.R) assemble(c,r,slopes,share,first);
    if (c.p->geared) {
        // Evaluate each gear law and unique off-diagonal block in parallel, then accumulate shared driver diagonals in gear order.
        Whole &W = *c.s->whole;
        for (int k = i; k < m.gears; k += THREADS) {
            MechanismRow &r = m.gear[k];
            if (!r.R) { r.ta.x = r.ta.y = 0; continue; }
            if (first) { if (c.retry) r.lam = r.old; else r.old = r.lam; }
            float K = 0;
            const float j = (slopes ? law(r,speed(c,r,false),c.biased,share,K) : r.lam)-r.old;
            r.ta.x = j; r.ta.y = K;
            if (K && !W.still[r.a] && !W.still[r.b]) {
                const float ab = r.force.x*K*r.force.y;
                const int kab = W.where[r.a][r.b], kba = W.where[r.b][r.a];
                if (kab >= 0) W.block[kab][0] += ab;
                if (kba >= 0) W.block[kba][0] += ab;
            }
        }
        sync128();
        ONCE for (int k = 0; k < m.gears; ++k) {
            const MechanismRow &r = m.gear[k];
            if (!r.R) continue;
            const float j = r.ta.x, K = r.ta.y;
            const int a = r.a, b = r.b;
            const float ja = r.force.x, jb = r.force.y;
            if (W.still[a]) W.held[a] += ja*j; else { W.r[a][0] += ja*j; if (K) { const int ka = W.where[a][a]; if (ka >= 0) W.block[ka][0] += ja*K*ja; } }
            if (W.still[b]) W.held[b] += jb*j; else { W.r[b][0] += jb*j; if (K) { const int kb = W.where[b][b]; if (kb >= 0) W.block[kb][0] += jb*K*jb; } }
        }
    }
    ONCE if (c.p->reel && c.biased && m.reel.R) assemble(c,m.reel,slopes,share,first);
    if (c.p->nfeature && c.biased) {
        sync128();
        forces(c,slopes,false,0);
    }
}

__device__ void mech_steep(WholeCtx &c, float alpha, float share) {
    float x = 0;
    visit(c,[&](MechanismRow &r) {
        float K;
        const float d = speed(c,r,true);
        x -= d*(law(r,speed(c,r,false)+alpha*d,c.biased,share,K)-r.old);
    });
    if (c.p->nfeature && c.biased) x = forces(c,false,true,alpha,x);
    x = reduce(*c.s,x,false);
    ONCE c.s->ext->line_dir_deriv += x;
}

__device__ void mech_advance(WholeCtx &c, float alpha, float share, bool take) {
    // The unified solver has already advanced W.x and W.gone by alpha.
    float miss = 0;
    visit(c,[&](MechanismRow &r) {
        float K;
        const float j = law(r,speed(c,r,false),c.biased,share,K);
        miss = fmaxf(miss,fabsf(j-r.lam)*r.R*(r.elastic ? 1.f : share));
        if (take) r.lam = j;
    });
    miss = reduce(*c.s,miss,true);
    ONCE c.s->ext->max_res = fmaxf(c.s->ext->max_res,miss);
}

__device__ void mech_post_substep(WholeCtx &c) {
    const int i = threadIdx.x;
    if (i < needles(c)) {
        Hole &hole = c.soft->holes[c.en*needles(c)+i];
        for (int k = 0; k < 6; ++k) hole.j[k] = c.s->whole->mech.needle[i][k].lam;
    }
}
