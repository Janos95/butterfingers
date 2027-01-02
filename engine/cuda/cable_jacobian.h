// Velocity coordinates are shared with the rest of the system. Two free
// nodes fill a block. A glued node has no independent velocity or mass.
namespace {
static_assert(CABLE_MOVERS == WHOLE_MAX_MOVER && DEEP_CHAIN <= MAX_TIE);
static_assert(MAX_CROW <= OWNER_MAX_CABLE && 2*MAX_NODE <= OWNER_MAX_MIXED);

D int mixed_start(const WholeCtx &a) { return 2*a.cord->n+a.cable->nrow; }
D int term_count(const WholeCtx &a) { return mixed_start(a)+(a.biased ? a.cable->nmixed : 0); }
D const MixedRow &mixed_at(const WholeCtx &a, int k) { return a.cable->mixed[a.cable->mixed_id[k-mixed_start(a)]]; }

D void point_jacobian(WholeCtx &a, CablePoint &p, int b, V at) {
    Part parts[DEEP_CHAIN];
    p.n = chain(a.body, *a.p, a.nb, b, parts);
    if (p.n < 0) { atomicOr(&a.s->overflow, OWNER_BAD_BIT); return; }
    int offset = 0;
    for (int j = 0; j < p.n; ++j) {
        p.mover[j] = parts[j].mover;
        p.offset[j] = uint8_t(offset);
        const int n = coordinates(a.body, *a.p, parts[j].mover);
        for (int i = 0; i < n; ++i) {
            V spin;
            p.jac[offset++] = column(*a.s, a.body, *a.e, *a.p, parts[j], i, at, spin);
        }
    }
}

D V jacobian(const CablePoint &p, int q, int j) {
    if (p.mover[q] < MAX_BODY) return p.jac[p.offset[q]+j];
    const int k = j-p.offset[q];
    return v3(k == 0,k == 1,k == 2);
}

// J_p^T: sum repeated uses of a mover BEFORE forming J^T K J. This
// includes the two halves of one packed block, a shared glued fixture,
// and the common hand and gap of opposing jaws.
D void rows(const CableEnv &c, const CableTerm &t, int mover, int n, V *out) {
    for (int j = 0; j < 6; ++j) out[j] = v3(0);
    for (int l = 0; l < t.count; ++l) {
        const CablePoint &p = c.point[t.point[l]];
        for (int q = 0; q < p.n; ++q) if (p.mover[q] == mover) {
            #pragma unroll
            for (int j = 0; j < 6; ++j) if (j < n) out[j] += jacobian(p,q,j)*t.weight[l];
        }
    }
}
D V change(const Whole &w, const CableEnv &c, const CableTerm &t, const float dx[][6]) {
    V u = v3(0);
    for (int l = 0; l < t.count; ++l) {
        const CablePoint &p = c.point[t.point[l]];
        V v = v3(0);
        for (int q = 0; q < p.n; ++q) {
            const int m = p.mover[q];
            if (m >= MAX_BODY) {
                const float *x = dx[m]+p.offset[q];
                v = v3(x[0],x[1],x[2]);
            } else for (int i = 0; i < w.free[m]; ++i) v += jacobian(p,q,i)*dx[m][i];
        }
        u += v*t.weight[l];
    }
    return u;
}

D void stencil(WholeCtx &a, int k) {
    const Cord &C = *a.cord;
    CableEnv &c = *a.cable;
    CableTerm &t = c.term[k];
    t.count = 0;
    auto add = [&](int i, float w) {
        if (w != 0) { t.point[t.count] = short(i); t.weight[t.count++] = w; }
    };
    auto span = [&](int i, float x, float sign) { add(i, sign*(1-x)); add(i+1, sign*x); };
    if (k < C.n) {
        if (C.rest[k] > 0 && (C.glue[k] < 0 || C.glue[k+1] < 0)) { add(k,-1); add(k+1,1); }
    } else if (k < 2*C.n) {
        const int i = k-C.n;
        if (i && i+1 < C.n && C.stiff[i] > 0) {
            // Difference of unit tangents, scaled by the local mean rest length.
            float h = .5f*(C.rest[i-1]+C.rest[i]);
            float l = C.profile ? h/C.rest[i-1] : 1, r = C.profile ? h/C.rest[i] : 1;
            add(i-1,l); add(i,-l-r); add(i+1,r);
        }
    } else if (k < mixed_start(a)) {
        const int j = k-2*C.n;
        const CRow &r = c.row[j];
        span(r.i, r.s, 1);
        if (r.j < 0) add(C.n+j,-1);
        else span(r.j,r.t,-1);
    } else {
        span(c.mixed_id[k-mixed_start(a)]/2, mixed_at(a,k).s, 1);
    }
    for (int l = 0; l < t.count; ++l) {
        const int i = t.point[l];
        t.packed[l] = i < C.n && C.glue[i] < 0 ? c.packed[i] : -1;
        const CablePoint &p = c.point[i];
        for (int q = 0; q < p.n; ++q) atomicOr(&c.incident[p.mover[q]][k/32], 1u<<(k%32));
    }
}
}

__device__ __noinline__ void cord_pre_build(WholeCtx &a) {
    if (!a.cord) return;
    const int tid = threadIdx.x;
    const Cord &C = *a.cord;
    CableEnv &c = *a.cable;
    WholeExtTable &ext = *a.s->ext;
    ONCE {
        int n = 0;
        for (int i = 0; i < C.n; ++i) if (C.glue[i] < 0) {
            c.packed[i] = short(n);
            ext.extra_mass[n/2][n%2] = C.mass[i];
            ++n;
        }
        if (n%2) ext.extra_mass[n/2][1] = ext.extra_mass[n/2][0];
        ext.nextra = (n+1)/2;
        if (c.nmixed) ext.use_pcg = true;
    }
    sync128();
    for (int i = tid; i < ext.nextra; i += THREADS)
        for (int j = 0; j < 6; ++j) ext.extra_least[i][j] = ext.extra_mass[i][j/3];
    const int nt = 2*C.n+c.nrow+c.nmixed, words = (nt+31)/32;
    for (int q = tid; q < CABLE_MOVERS*words; q += THREADS) c.incident[q/words][q%words] = 0;
    for (int i = tid; i < C.n; i += THREADS) {
        CablePoint &p = c.point[i];
        if (C.glue[i] >= 0) point_jacobian(a,p,C.glue[i],a.cs->x[i]);
        else {
            p.n = 1; p.mover[0] = MAX_BODY+c.packed[i]/2;
            p.offset[0] = 3*(c.packed[i]%2);
        }
    }
    for (int i = tid; i < c.nrow; i += THREADS) {
        const CRow &r = c.row[i];
        if (r.j < 0) point_jacobian(a,c.point[C.n+i],r.b,a.s->kin[r.b].x+r.r);
    }
    sync128();
    for (int k = tid; k < nt; k += THREADS) stencil(a,k);
    sync128();
    // One edge per interacting pair, regardless of how many points meet.
    for (int i = tid; i < MAX_BODY+ext.nextra; i += THREADS) {
        if (i >= a.nb && i < MAX_BODY) continue;
        unsigned near[(CABLE_MOVERS+31)/32] = {};
        for (int b = 0; b < words; ++b) for (unsigned z = c.incident[i][b]; z; z &= z-1) {
            const CableTerm &t = c.term[32*b+__ffs(z)-1];
            for (int l = 0; l < t.count; ++l) {
                const CablePoint &p = c.point[t.point[l]];
                for (int q = 0; q < p.n; ++q) {
                    const int j = p.mover[q];
                    if (j <= i) near[j/32] |= 1u<<(j%32);
                }
            }
        }
        for (int b = 0; b <= i/32; ++b) for (unsigned z = near[b]; z; z &= z-1)
            ext_add_edge(&ext, i, 32*b+__ffs(z)-1);
    }
    sync128();
}
