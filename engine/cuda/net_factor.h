// Hold the factor fixed during each CG recurrence. Include the diagonal
// of all contacts. The product retains every cross term and body motion.
D M3 *net_storage(const SoftHere &H) {
    return reinterpret_cast<M3 *>(mesh_slip(H)+H.o.rows+H.o.n);
}
__device__ __noinline__ bool net_factor(const SoftHere &H, float h) {
    const Soft &o = H.o;
    const NetPlan &p = o.net;
    const float4 *base = H.of(o.own, 2*o.n), *block = H.of(o.block, 96*o.slice[(o.n+31)/32]);
    const SHingeNow *hn = H.of(o.h, o.nhinge);
    const int tid = threadIdx.x;
    M3 *L = net_storage(H);
    bool bad = false;
    for (int l = 0; l < p.levels; l++) {
        const int4 s = p.stage[l];
        for (int k = s.z+tid; k < s.w; k += THREADS) {
            const NetBlock b = p.block[k], end = p.block[k+1];
            const int i = b.row, j = p.block[b.pivot].row;
            M3 A = {};
            const bool root = o.parent && (o.parent[i] > 0 || o.parent[j] > 0);
            if (root) {
                if (i == j) A.a.x = A.b.y = A.c.z = 1;
            } else {
                if (i == j) {
                    const float4 x = base[2*i], y = base[2*i+1];
                    A = {{x.x,x.y,x.z},{x.y,x.w,y.x},{x.z,y.x,y.y}};
                    if (o.npatch && o.pof[i] >= 0) {
                        const float4 *pl = H.of(o.pload, 4*o.n)+2*(o.n+i);
                        const float4 p0 = pl[0], p1 = pl[1];
                        A = A+M3{{p0.x,p0.y,p0.z},{p0.y,p0.w,p1.x},{p0.z,p1.x,p1.y}};
                    }
                }
                // Include diagonal (i==j) of all non-plain active contacts and damped off-diagonal
                // (i!=j) of 2-node edge contacts (a[0],a[1]); a 2x2 damped rank-1 block stays SPD.
                const int *first = H.of(o.link, o.n+1), *list = H.of(o.links, 6*o.rows);
                const int *live = H.of(o.live, o.rows+1);
                const float4 *press = H.of(o.press, 4*o.rows);
                for (int u = first[i]; u < first[i+1]; u++) {
                    const int key = list[u];
                    if (key & PLAIN) continue;
                    const int at = live[key>>3];
                    if (at < 0) continue;
                    const int g = key&7;
                    const float4 p = press[at], q = press[o.rows+at], r = press[2*o.rows+at];
                    const float wi = g == 0 ? q.y : g == 1 ? q.z : g == 2 ? q.w : g == 3 ? -r.x : g == 4 ? -r.y : -r.z;
                    float ww = i == j ? wi*wi : 0.f;
                    if (i != j && g < 2) {
                        const float4 z = press[3*o.rows+at];
                        const int k0 = __float_as_int(z.x), k1 = __float_as_int(z.y);
                        if (short(k1) < 0 && (g == 0 ? (k0>>16) : short(k0)) == j)
                            ww = .99f*wi*(g == 0 ? q.z : q.y);
                    }
                    if (ww == 0) continue;
                    A = A+outer(v3(p), p.w*ww)-outer(v3(mesh_slip(H)[at]), ww);
                    A.a.x += q.x*ww;
                    A.b.y += q.x*ww;
                    A.c.z += q.x*ww;
                }
                for (int u = b.source; u < end.source; u++) {
                    const int3 src = p.source[u];
                    if (src.x < 0) {
                        const float4 *at = block+(-1-src.x);
                        const float4 x = at[0], y = at[32], z = at[64];
                        A = A+M3{{x.x,x.y,x.z},{x.w,y.x,y.y},{y.z,y.w,z.x}};
                    } else {
                        const SHinge &g = o.hinge[src.x/4];
                        float w = src.z < 0 ? g.k : g.by[src.z];
                        w *= answers(o.stuff[o.hinge[src.y/4].stuff], h);
                        A = A+outer(hn[src.x/4].g[src.x%4]*w, hn[src.y/4].g[src.y%4]);
                    }
                }
                for (int u = b.product; u < end.product; u++) {
                    const int2 e = p.product[u];
                    A = A-L[e.x]*flip(L[e.y]);
                }
            }
            if (i == j) {
                // Store the inverse of the lower triangular diagonal block.
                float a = rsqrtf(A.a.x), x = A.b.x*a, y = A.c.x*a;
                float b = rsqrtf(A.b.y-x*x), z = (A.c.y-x*y)*b;
                float c = rsqrtf(A.c.z-y*y-z*z), d = -b*x*a;
                bad |= !isfinite(a+b+c);
                A = {{a,0,0},{d,b,0},{-c*(y*a+z*d),-c*z*b,c}};
            }
            L[k] = A;
        }
        meet();
        for (int k = s.z+tid; k < s.w; k += THREADS) {
            const int diag = p.block[k].pivot;
            if (k != diag) L[k] = L[k]*flip(L[diag]);
        }
        meet();
    }
    // A rounded pivot can lose definiteness. Keep the original block
    // preconditioner in that case and test against exactly the same norm.
    const bool ok = !meet_or(bad);
    if (ok && p.nin) {
        M3 *Lf = L+p.nblock;
        for (int u = tid; u < p.nin; u += THREADS) Lf[u] = L[p.incoming[u].y];
        meet();
    }
    return ok;
}

template<bool back, int want>
D void net_level(const NetPlan &p, const M3 *L, const M3 *Lf, const float4 *r, V *y, int4 s) {
    constexpr int lanes = WARP < want ? WARP : want;
    const int lane = threadIdx.x&(lanes-1);
    const unsigned mask = lanes == WARP ? ~0u : ((1u<<lanes)-1u)<<(threadIdx.x&(WARP-lanes));
    for (int k = s.x+threadIdx.x/lanes; k < s.y; k += THREADS/lanes) {
        const int4 b = p.node[k];
        const M3 d = L[b.y];
        const V rhs = back ? y[b.x] : v3(r[b.x]);
        const int start = back ? b.y+1 : b.w;
        const int end = back ? b.z : p.node[k+1].w;
        V f = {};
        for (int u = start+lane; u < end; u += lanes) {
            const int2 a = back ? int2{p.block[u].row, u} : p.incoming[u];
            const M3 m = !back && Lf ? Lf[u] : L[a.y];
            f += (back ? flip(m) : m)*y[a.x];
        }
        for (int j = lanes/2; j; j /= 2) {
            f.x += __shfl_xor_sync(mask, f.x, j, lanes);
            f.y += __shfl_xor_sync(mask, f.y, j, lanes);
            f.z += __shfl_xor_sync(mask, f.z, j, lanes);
        }
        if (!lane) y[b.x] = (back ? flip(d) : d)*(rhs-f);
    }
}
template<bool back>
D void net_sweep(const NetPlan &p, const M3 *L, const M3 *Lf, const float4 *r, V *y) {
    bool in_warp = false;
    for (int stage = 0; stage < p.levels; stage++) {
        const int4 s = p.stage[back ? p.levels-1-stage : stage];
        const int w = s.y-s.x;
        if (w == 1) {
            if (threadIdx.x < WARP) {
                net_level<back, 32>(p, L, Lf, r, y, s);
                __syncwarp();
            }
            in_warp = true;
        } else {
            if (in_warp) { meet(); in_warp = false; }
            if (w <= 4) net_level<back, 32>(p, L, Lf, r, y, s);
            else if (w <= 8) net_level<back, 16>(p, L, Lf, r, y, s);
            else net_level<back, 8>(p, L, Lf, r, y, s);
            meet();
        }
    }
    if (in_warp) meet();
}
__device__ __noinline__ float net_answer(SoftShared &c, const SoftHere &H, const float4 *r, float4 *q, Whole &W, int nr) {
    const int n = H.o.n;
    V *y = 2*n <= MAX_SOFT ? c.look+n : reinterpret_cast<V *>(mesh_slip(H)+H.o.rows);
    NetPlan p = H.o.net;
    // For narrow nets, stage and row indices fit after the two active
    // vectors. Avoid dependent global reads at every substitution level.
    if (2*n*sizeof(V)+(p.levels+n+2)*sizeof(int4) <= sizeof(c.look)) {
        int4 *stages = reinterpret_cast<int4 *>((reinterpret_cast<size_t>(c.look+2*n)+15)&~size_t(15));
        int4 *nodes = stages+p.levels;
        for (int i = threadIdx.x; i < p.levels; i += THREADS) stages[i] = p.stage[i];
        for (int i = threadIdx.x; i <= n; i += THREADS) nodes[i] = p.node[i];
        meet();
        p.stage = stages;
        p.node = nodes;
    }
    const M3 *L = net_storage(H), *Lf = p.nin ? L+p.nblock : nullptr;
    net_sweep<false>(p, L, Lf, r, y);
    net_sweep<true>(p, L, Lf, r, y);
    float sum[1] = {};
    for (int i = threadIdx.x; i < n; i += THREADS) {
        q[i] = f4(y[i]);
        sum[0] += dot(y[i], v3(r[i]));
    }
    for (int k = threadIdx.x; k < nr; k += THREADS) {
        const int m = W.who[k];
        for (int j = 0; j < 6; j++) sum[0] += W.pcgV[0][m][j]*W.d[m][j];
    }
    add_up(c, sum, 1);
    return sum[0];
}
