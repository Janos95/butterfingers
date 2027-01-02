// Mixed scenes only. One closest face per node, and a separate test
// along the span for thin obstacles between nodes. Both sides use the
// same interpolation for velocity and impulse (equal and opposite).
__device__ __noinline__ bool mixed_search(const SoftHere H, const Cord &C, const CableShared &cs,
                                         CableEnv &c, float h) {
    const Soft &o = H.o;
    bool found = false;
    for (int i = threadIdx.x; i < C.n; i += THREADS) {
        MixedRow node{}, span{};
        const V p = cs.x[i], d = C.rest[i] > 0 ? cs.x[i+1]-p : v3(0);
        const float a = len2(d);
        const float ahead = .0005f+h*len(cs.v[i]);
        node.sep = span.sep = ahead;
        node.tri = span.tri = -1;
        for (int f = 0; f < o.ntri; ++f) {
            const STri &t = o.tri[f];
            const Stuff &m = o.stuff[t.stuff];
            const float radius = C.bound(i)+m.half;
            const V x = v3(H.x()[t.v[0]]);
            if (len2(x-p) > sq(radius+ahead+2*o.wide+C.rest[i])) continue;
            const V y = v3(H.x()[t.v[1]]), z = v3(H.x()[t.v[2]]);
            const V gap = vmax(vmin(x,vmin(y,z))-vmax(p,p+d), vmin(p,p+d)-vmax(x,vmax(y,z)));
            if (fmaxf(gap.x, fmaxf(gap.y,gap.z)) > radius+ahead) continue;
            auto keep = [&](MixedRow &r, V delta, float u, const float *w) {
                float l = len(delta), contact = C.at_radius(i,u)+m.half;
                if (!(l > 1e-8f && l-contact < r.sep)) return;
                r.tri = f; r.sep = l-contact; r.n = delta/l; r.s = u;
                r.mu = sqrtf(m.mu*C.mu);
                for (int j = 0; j < 3; j++) r.w[j] = w[j];
            };
            V q; float w[3];
            nearest(x, y-x, z-x, p, q, w);
            keep(node, p-q, 0, w);
            if (a < 1e-16f) continue;
            V v[] = {x, y, z};
            for (int j = 0; j < 3; j++) {
                int k = (j+1)%3;
                const V b = v[k]-v[j], r = p-v[j];
                float e = len2(b), g = dot(d,r), l = dot(b,r), ab = dot(d,b), det = a*e-ab*ab;
                if (e < 1e-16f) continue;
                float u = det > 1e-6f*a*e ? clamp((ab*l-g*e)/det, 0, 1) : 0;
                float t0 = clamp((ab*u+l)/e, 0, 1);
                u = (ab*t0-g)/a;
                if (u <= 0 || u >= 1) continue;
                float shares[3] = {};
                shares[j] = 1-t0; shares[k] = t0;
                keep(span, r+d*u-b*t0, u, shares);
            }
        }
        c.mixed[2*i] = node;
        c.mixed[2*i+1] = span;
        found |= node.tri >= 0 || span.tri >= 0;
    }
    if (!meet_or(found)) return false;
    // Compact the IDs, retaining the original node/span index for geometry.
    ONCE {
        int n = 0;
        for (int k = 0; k < 2*C.n; ++k)
            if (c.mixed[k].tri >= 0) c.mixed_id[n++] = short(k);
        c.nmixed = n;
    }
    meet();
    return true;
}

// The rigid/cable corner Jc^T K Jc is already in Whole. Add both cross
// terms and the triangle corner of (Jc - Js)^T K (Jc - Js) in PCG.
// Gather per destination so overlapping triangles and mounts sum in a
// fixed order. Preserve the auxiliary mass/flag component in float4.
namespace {
D void mixed_gather(WholeCtx &a, float4 *out, bool product) {
    const Soft &o = *a.soft;
    const CableEnv &c = *a.cable;
    for (int v = threadIdx.x; v < o.n; v += THREADS) {
        V f = v3(0);
        for (int k = mixed_start(a); k < term_count(a); ++k) {
            const MixedRow &r = mixed_at(a,k);
            const STri &tri = o.tri[r.tri];
            for (int l = 0; l < 3; ++l) if (tri.v[l] == v) {
                const CableTerm &t = c.term[k];
                f -= (product ? t.du : t.impulse)*r.w[l];
            }
        }
        out[v] = f4(v3(out[v])+f,out[v].w);
    }
    sync128();
}
}

__device__ __noinline__ void mixed_residual_dev(WholeCtx &a, float4 *r, bool, float, bool) {
    if (a.biased && a.cable && a.cable->nmixed) mixed_gather(a,r,false);
}

__device__ __noinline__ void mixed_product_dev(WholeCtx &a, const V *look, float4 *q) {
    if (!a.biased || !a.cable || !a.cable->nmixed) return;
    CableEnv &c = *a.cable;
    Whole &w = *a.s->whole;
    const int start = mixed_start(a), end = term_count(a);
    for (int k = start+threadIdx.x; k < end; k += THREADS) {
        const MixedRow &r = mixed_at(a,k);
        const STri &tri = a.soft->tri[r.tri];
        V soft = v3(0);
        for (int l = 0; l < 3; ++l) soft += look[tri.v[l]]*r.w[l];
        CableTerm &t = c.term[k];
        // du is scratch until cord_coupled_step sets the line direction.
        t.du = t.tangent*(change(w,c,t,w.pcgV[1])-soft);
        c.mixed[c.mixed_id[k-start]].j = t.tangent*soft;
    }
    sync128();
    for (int b = threadIdx.x; b < w.n; b += THREADS) {
        const int m = w.who[b];
        if (w.still[m]) continue;
        for (int k = start; k < end; ++k) if (c.incident[m][k/32] & (1u<<(k%32))) {
            const V f = mixed_at(a,k).j;
            V jt[6]; rows(c,c.term[k],m,w.free[m],jt);
            for (int i = 0; i < w.free[m]; ++i) w.pcgV[2][m][i] -= dot(jt[i],f);
        }
    }
    mixed_gather(a,q,true);
}
