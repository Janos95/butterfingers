// A law supplies its current force and optional resisting slopes. Speed is
// positive along the applied force axis (closing for a pair).
struct Force {
    V x, y, axis;
    float distance, force, stiffness, damping, speed;
    bool joint;
};

struct PairForce : Force {
    Pose a, b;
    const Kin &ka, &kb;
    D PairForce(const WholeCtx &c, const EffectData &r) : Force{}, a(c.s->pose[r.a]), b(c.s->pose[r.b]),
        ka(c.s->kin[r.a]), kb(c.s->kin[r.b]) {}

    D float closing(V from, V to) const {
        return dot(unit(to-from),spin(ka,from-ka.x)-spin(kb,to-kb.x));
    }

    D void pull(V from, V to, float newtons, float k = 0, float d = 0, float min_gap = 0) {
        x = from; y = to; axis = y-x; distance = fmaxf(len(axis),min_gap);
        force = newtons; stiffness = k; damping = d;
        if (k) speed = closing(x,y);
    }
};

struct BodyForce : Force {
    Pose pose;
    const Kin &kin;
    D BodyForce(const WholeCtx &c, const EffectData &r) : Force{}, pose(c.s->pose[r.a]), kin(c.s->kin[r.a]) {}
    D V velocity(V at) const { return spin(kin,at-kin.x); }

    D void push(V at, V direction, float newtons, float k = 0, float d = 0) {
        x = at; axis = direction; distance = len(axis);
        force = newtons; stiffness = k; damping = d;
        if (k) speed = dot(unit(axis),velocity(at));
    }
};

struct JointForce : Force {
    float position;
    D JointForce(const WholeCtx &c, const EffectData &r) : Force{}, position(c.e->dyn[r.a].angle) {
        const Body &m = c.body[r.a];
        const Kin &v = c.s->kin[r.a];
        speed = m.on ? joint_speed(*c.s,c.e->tie[m.tie-1],c.e->tie+m.root-1)
                     : dot(m.axis,m.kind == SLIDE ? v.v : v.w);
    }

    D void apply(float effort, float k = 0, float d = 0) {
        joint = true; force = effort; stiffness = k; damping = d;
    }
};

#include "../build/feature_laws.h"

D ForceRow &force_row(const WholeCtx &c, int i) {
    return c.p->rows[size_t(c.en)*c.p->nfeature+i];
}

// Once per substep. A constant load can be projected as an impulse directly.
// F already includes damping at the starting speed. For a velocity change v,
// j(v) = h F - h^2 k speed - (h^2 k + h d) J v.
D void force_rows(WholeCtx &c) {
    Shared &s = *c.s;
    for (int i = 0; i < c.p->nfeature; ++i) {
        const EffectData &r = c.p->features[i];
        ForceRow &row = force_row(c,i);
        row.n = 0;
        const Force f = evaluate(c,r);
        if (!isfinite(f.force) || !isfinite(f.stiffness) || !isfinite(f.damping) ||
            f.stiffness < 0 || f.damping < 0) {
            s.overflow |= OWNER_BAD_BIT; continue;
        }
        row.slope = c.h*(c.h*f.stiffness+f.damping);
        if (!f.force && !row.slope) continue;
        row.impulse = c.h*(f.force-c.h*f.stiffness*f.speed);
        if (f.joint) {
            row.n = 1; row.mover[0] = r.a;
            for (int k = 0; k < 6; ++k) row.J[0][k] = k == 0;
            ext_add_edge(s.ext,r.a,r.a);
            continue;
        }
        if (!f.distance) continue;
        const V u = f.axis*((row.slope ? 1.f : row.impulse)/f.distance);
        if (!row.slope) row.impulse = 1.f;
        auto project = [&](int id, V at, V axis) {
            Part parts[DEEP_CHAIN];
            const int n = body_wrench_to_gen(s,c.body,*c.e,*c.p,id,at,axis,v3(0),parts,row.J+row.n);
            if (n < 0) { s.overflow |= OWNER_BAD_BIT; return; }
            for (int j = 0; j < n; ++j) row.mover[row.n++] = parts[j].mover;
        };
        project(r.a,f.x,u);
        if (r.b) project(r.b,f.y,-u);
        for (int j = 0; j < row.n; ++j)
            for (int k = row.slope ? 0 : j; k <= j; ++k)
                ext_add_edge(s.ext,row.mover[j],row.mover[k]);
    }
}

D float closing(const ForceRow &r, const float v[][6]) {
    float x = 0;
    for (int j = 0; j < r.n; ++j)
        for (int k = 0; k < 6; ++k) x += r.J[j][k]*v[r.mover[j]][k];
    return x;
}

// One thread owns each mover's residual, block row and line-search sum.
// The same impulse gives the Newton right hand side, the final residual
// and the work along a trial step. Its negative derivative is J^T (h^2 k + h d) J.
D float forces(WholeCtx &c, bool slopes, bool line, float alpha, float work = 0) {
    Whole &W = *c.s->whole;
    if (threadIdx.x >= c.nb) return work;
    for (int i = 0; i < c.p->nfeature; ++i) {
        const ForceRow &r = force_row(c,i);
        if (!r.n) continue;
        for (int u = 0; u < r.n; ++u) {
            const int a = r.mover[u];
            if ((a & (THREADS-1)) != int(threadIdx.x)) continue;
            float j = r.impulse;
            if (r.slope) {
                j -= r.slope*closing(r,W.x);
                if (line) j -= alpha*r.slope*closing(r,W.d);
            }
            if (line) {
                for (int k = 0; k < W.free[a]; ++k) work -= W.d[a][k]*(r.J[u][k]*j);
                continue;
            }
            if (W.still[a]) { W.held[a] += r.J[u][0]*j; continue; }
            for (int k = 0; k < W.free[a]; ++k) W.r[a][k] += r.J[u][k]*j;
            if (!slopes || !r.slope) continue;
            for (int v = 0; v < r.n; ++v) {
                const int b = r.mover[v], block = W.where[a][b];
                if (block < 0 || W.still[b]) continue;
                for (int k = 0; k < W.free[a]; ++k) for (int l = 0; l < W.free[b]; ++l)
                    W.block[block][6*k+l] += r.J[u][k]*r.slope*r.J[v][l];
            }
        }
    }
    return work;
}
