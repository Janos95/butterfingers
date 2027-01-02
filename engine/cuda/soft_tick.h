// The part of a tick that moves what bends. Compiled once in soft_solve.cu.

constexpr float REACH = .015f;                           // m: the farthest that contact is looked for beyond the surface: 6 m/s until the next time
constexpr float THROUGH = .3f;                           // of half a thickness: a sheet that has come through another is pulled back if it is no farther; else it stays where it is
constexpr unsigned CUT = 1u<<31;                         // key of a row of an edge that goes through another part of a sheet; its scale is 0
constexpr float OFF = 1e-4f;                             // so little does an edge prefer to touch in its middle, that it does not jump to and fro
constexpr float EASE = .2f;                              // m/s: how fast an overlap that was not there before is let out: it must not become a blow
constexpr int PCG_GUARD = 2048;                          // numerical failure guard, never a successful exit

D void soft_keep(const Soft &o, int en, V *to) { const D3 *x = SoftHere{o, size_t(en)}.x(); for (int i = threadIdx.x; i < o.n; i += THREADS) to[i] = v3(float(x[i].x), float(x[i].y), float(x[i].z)); }      // where its nodes are, for the record of a tick

D void add_up(SoftShared &c, float *x, int n) {          // of all threads, always in the same order
    const int lane = threadIdx.x&31, warp = threadIdx.x>>5;
    for (int k = 0; k < n; k++) {
        float y = x[k];
        for (int o = 1; o < 32; o <<= 1) { const float z = __shfl_up_sync(0xffffffff, y, o); if (lane >= o) y += z; }
        if (lane == 31) c.red[warp][k] = y;
    }
    meet();
    for (int k = 0; k < n; k++) { x[k] = 0; for (int w = 0; w < THREADS/32; w++) x[k] += c.red[w][k]; }
    meet();
}
D void least(SoftShared &c, float *x, int n) {
    const int lane = threadIdx.x&31, warp = threadIdx.x>>5;
    for (int k = 0; k < n; k++) {
        float y = x[k];
        for (int o = 1; o < 32; o <<= 1) { const float z = __shfl_up_sync(0xffffffff, y, o); if (lane >= o) y = fminf(y, z); }
        if (lane == 31) c.red[warp][k] = y;
    }
    meet();
    for (int k = 0; k < n; k++) for (int w = 0; w < THREADS/32; w++) x[k] = w ? fminf(x[k], c.red[w][k]) : c.red[w][k];
    meet();
}
D int starts(SoftShared &c, int *a, int n) {             // numbers become places in a list; gives their sum
    const int part = (n+THREADS-1)/THREADS, from = min(threadIdx.x*part, unsigned(n)), to = min(from+part, n);
    int sum = 0;
    for (int i = from; i < to; i++) sum += a[i];
    c.scan[threadIdx.x] = sum;
    meet();
    if (!threadIdx.x) { int t = 0; for (int i = 0; i < THREADS; i++) { const int k = c.scan[i]; c.scan[i] = t; t += k; } c.scan[THREADS] = t; }
    meet();
    int at = c.scan[threadIdx.x];
    for (int i = from; i < to; i++) { const int k = a[i]; a[i] = at; at += k; }
    const int all = c.scan[THREADS];
    meet();
    return all;
}

constexpr int PLAIN = 1<<30;                             // in a node's list of contacts: one between this node alone and something that nothing moves. It is part of the node's own block
D V sym(const float4 *k, V p) { const float4 a = k[0], b = k[1]; return v3(a.x*p.x+a.y*p.y+a.z*p.z, a.y*p.x+a.w*p.y+b.x*p.z, a.z*p.x+b.x*p.y+b.y*p.z); }
D void put6(float4 *to, const float *k, float w = 0) { to[0] = make_float4(k[0], k[1], k[2], k[3]); to[1] = make_float4(k[4], k[5], w, 0); }
// Material Hessian of the strip in the orthonormal current basis.
// L L' = C^-1. Transform both the tangent vectors and the shape
// derivatives by L, with 1/sqrt(det C) on the vectors only.
D void strip_basis(V &u, V &v, float &a, float &b, float &c, float &d) {
    const float l = rsqrtf(fmaxf(dot(u,u), 1e-8f)), f = dot(u,v)*l*l;
    v -= u*f;
    const float r = rsqrtf(fmaxf(dot(v,v), 1e-8f));
    u = u*(l*l*r); v = v*(l*r*r);
    b = (b-a*f)*r; a *= l; d = (d-c*f)*r; c *= l;
}

// Only a single-node contact with a fixed obstacle can be folded into
// that node's own 3x3 block. Every other contact participates in A*p.
D bool plain(const Shared &s, const SRow &r) {
    return r.a[1] < 0 && r.body >= 0 && s.bkind[r.body] == STATIC;
}

// ---- Search (nearest() is in soft_shared.h)
// Does an edge go through a triangle? Then p on the edge and q on the triangle are the places that have to change sides, the least way out if it is under `most`: one of its ends goes back, or the edge goes back over a rim
// where the sheet ends or folds (open: whether edge k of the triangle is one, seen along d; 2: that is the only way, whatever is nearer). It tells the right side without knowing what was before.
__device__ __noinline__ bool pierces_way(const Soft &o, const V *was, const V *normal, int i0, int i1, const int *v, V p0, V p1, V a, V e1, V e2, float most, V &p, V &q, float *wb, float &u) {
    const V d1 = p1-p0;
    float best = most*most; bool found = false; const float l1 = len2(d1);
    for (int e = 0; e < 2; e++) {
        V z; float b[3]; const V y = e ? p1 : p0; nearest(a, e1, e2, y, z, b);
        const float l = len2(y-z);
        if (l < best && l > 1e-14f) { best = l; p = y; q = z; u = e; for (int j = 0; j < 3; j++) wb[j] = b[j]; found = true; }
    }
    auto rim = [&](int e) { return o.near_first[e+1]-o.near_first[e] > o.tri_first[e+1]-o.tri_first[e]; };
    for (int k = 0; k < 3; k++) {
        const V b = k == 2 ? a+e1 : a, d2 = k == 0 ? e1 : k == 1 ? e2 : e2-e1, t = p0-b;
        const float l2 = len2(d2), n = dot(d1, d2), c = dot(d1, t), f = dot(d2, t), den = l1*l2-n*n;
        if (den < 1e-4f*l1*l2) continue;
        const float w = (l1*f-n*c)/den, z = (n*f-c*l2)/den;
        if (w <= 0 || w >= 1 || z <= 0 || z >= 1) continue;
        const V x = p0+d1*z, y = b+d2*w; float l = len2(x-y);
        int way = 0;
        if (l < most*most && l > 1e-14f) {
            const int vi = v[k == 2], vj = v[k ? 2 : 1]; const V up = normal[vi]+normal[vj], d = x-y;
            for (int tt = o.tri_first[vi]; tt < o.tri_first[vi+1]; tt++) {
                const STri &ty = o.tri[o.tri_of[tt]>>2]; int has = 0;
                for (int e : ty.v) has |= e == vj ? 1 : e == i0 || e == i1 ? 2 : 0;
                if (has == 3) { way = 2; break; }
            }
            if (!way) way = int((rim(vi) && rim(vj)) || sq(dot(d, up)) > .25f*len2(d)*len2(up));
        }
        if (way == 2) l -= 1;
        if (!way || l >= best) continue;
        best = l; p = x; q = y; u = z; found = true;
        wb[0] = k == 2 ? 0 : 1-w; wb[1] = k == 0 ? w : k == 1 ? 0 : 1-w; wb[2] = k == 0 ? 0 : w;
    }
    return found;
}
D bool pierces_hit(V p0, V p1, V a, V e1, V e2, V m, float s0, float s1) {
    if (!(s0*s1 < 0)) return false;
    const V h = p0+(p1-p0)*(s0/(s0-s1))-a; const float mm = len2(m), h1 = dot(cross(h, e2), m), h2 = dot(cross(e1, h), m);
    return h1 > 0 && h2 > 0 && h1+h2 < mm;
}
// Closest places of an edge p0 to p1 of a net, u along it, and a triangle. The middle, unless an edge of the triangle comes nearer: two nets that bend touch where their edges cross, between all nodes and middles.
D V between(V p0, V p1, V a, V e1, V e2, V &q, float *wb, float &u, float lim_mid2 = 1e30f) {
    V p = (p0+p1)*.5f; u = .5f;
    nearest(a, e1, e2, p, q, wb);
    float best = len2(p-q);
    if (best > lim_mid2) return p;
    const V d1 = p1-p0; const float l1 = len2(d1);
    for (int k = 0; k < 3; k++) {
        const V b = k == 2 ? a+e1 : a, d2 = k == 0 ? e1 : k == 1 ? e2 : e2-e1, t = p0-b;
        const float l2 = len2(d2), m = dot(d1, d2), c = dot(d1, t), f = dot(d2, t), den = l1*l2-m*m;
        if (den < 1e-2f*l1*l2) continue;                 // side by side: the middles find each other
        const float w = (l1*f-m*c)/den, z = (m*f-c*l2)/den;
        if (w <= 0 || w >= 1 || z <= .02f || z >= .98f) continue;
        const V x = p0+d1*z, y = b+d2*w; const float l = len2(x-y)+OFF*l1*sq(z-.5f);
        if (l >= best) continue;
        best = l; p = x; q = y; u = z;
        wb[0] = k == 2 ? 0 : 1-w; wb[1] = k == 0 ? w : k == 1 ? 0 : 1-w; wb[2] = k == 0 ? 0 : w;
    }
    return p;
}
__device__ __noinline__ bool soft_inside(const World &w, int root, V p) { return inside(w, root, p); }
// A straight piece of the sheet across sharp edges of a body: where they are under 5 degrees the points of the sheet find it flat enough.
__device__ __noinline__ int rims(const World &w, const Soft &o, int root, V p0, V p1, float far, Touch *out, float *where, float *part) {
    if (!o.sharp_node[root]) return 0;
    const Node &rn = w.node[root];
    const V lo = vmin(p0, p1), hi = vmax(p0, p1);
    bool in_box = false;
    for (int g = 0; g < 4; g++) if (rn.count[g] >= 0) {
        in_box |= !(rn.lo[0][g] > hi.x+1e-5f || rn.hi[0][g] < lo.x-1e-5f ||
                    rn.lo[1][g] > hi.y+1e-5f || rn.hi[1][g] < lo.y-1e-5f ||
                    rn.lo[2][g] > hi.z+1e-5f || rn.hi[2][g] < lo.z-1e-5f);
    }
    // Only a segment intersecting the body's root AABB can produce sep < 0; check inside() lazily only on negative-sep sharp edges.
    int stack[STACK], top = 0, m = 0;
    float r = in_box ? fmaxf(far, DEPTH) : far;
    const float min_sep = in_box ? -DEPTH : 0.f;
    const V d1 = p1-p0, at = (p0+p1)*.5f, a = v3(fabsf(d1.x), fabsf(d1.y), fabsf(d1.z))*.5f; const float l1 = len2(d1);
    stack[top++] = root;
    while (top) {
        const int id = stack[--top]; const Node &k = w.node[id]; const uint8_t nm = o.sharp_node[id];
        for (int g = 0; g < 4; g++) {
            if (!(nm&(1u<<g))) continue;
            // Is there a plane between the box and the piece, across an axis or along the piece and an axis?
            const V b = v3(k.hi[0][g]-k.lo[0][g], k.hi[1][g]-k.lo[1][g], k.hi[2][g]-k.lo[2][g])*.5f+v3(r), t = v3(k.hi[0][g]+k.lo[0][g], k.hi[1][g]+k.lo[1][g], k.hi[2][g]+k.lo[2][g])*.5f-at;
            if (fabsf(t.x) > a.x+b.x || fabsf(t.y) > a.y+b.y || fabsf(t.z) > a.z+b.z) continue;
            const V x = cross(d1, t)*.5f;
            if (fabsf(x.x) > a.z*b.y+a.y*b.z || fabsf(x.y) > a.z*b.x+a.x*b.z || fabsf(x.z) > a.y*b.x+a.x*b.y) continue;
            if (!k.count[g]) { if (top < STACK) stack[top++] = k.child[g]; continue; }
            for (int f = k.child[g], z = f+k.count[g]; f < z; f++) {
                const uint8_t st = o.sharp_tri[f];
                if (!st) continue;
                for (int u = 0; u < 3; u++) if (st&(1u<<u)) {
                const Edge &y = w.edge[w.feat[f].e[u]];
                const V d2 = y.b-y.a, t0 = y.a-p0; V n = cross(d1, d2);
                const float nn = len2(n), l2 = len2(d2);
                if (nn < 1e-3f*l1*l2) continue;
                const float d12 = dot(d1, d2), a1 = dot(d1, t0), a2 = dot(d2, t0), u1 = (a1*l2-a2*d12)/nn, u2 = (a1*d12-a2*l1)/nn;
                if (u1 <= 0 || u1 >= 1 || u2 < 0 || u2 > 1) continue;
                const float sn = dot(t0, n);
                if (sn*sn > nn*r*r) continue;
                const V my = y.n0+y.n1;
                const float inv_n = rsqrtf(nn)*(dot(n, my) < 0 ? -1.f : 1.f);
                const float sep = -sn*inv_n;
                if (sep > far || sep < min_sep) continue;
                if (m == 2 && sep >= fmaxf(out[0].sep, out[1].sep)) continue;
                n = n*inv_n;
                // Between its two faces an edge is met as a whole. Turned further, the piece comes to lie on a face, but it is thick and soft: the edge lets go over .15 rad.
                const float l = len(my), c0 = fminf(.5f*l, 1.f), cn = fminf(dot(n, my)/l, 1.f);
                if (cn <= c0*.98877108f - sqrtf(fmaxf(0.f, 1.f-c0*c0))*.14943813f - 1e-5f) continue;
                const float much = 1-(acosf(cn)-acosf(c0))/.15f;
                if (much <= 0) continue;
                if (sep < 0 && !soft_inside(w, root, p0+d1*u1)) continue;
                int j = 0;
                while (j < m && !(fabsf(where[j]-u1)*sqrtf(l1) < .001f && dot(out[j].n, n) > .8f)) j++;
                if (j == m) { if (m < 2) m++; else { j = out[0].sep > out[1].sep ? 0 : 1; if (out[j].sep <= sep) continue; } }
                else if (out[j].sep <= sep) continue;
                out[j] = {y.a+d2*u2, n, sep}; where[j] = u1; part[j] = fminf(much, 1);
                if (m == 2) {
                    const float top_sep = fmaxf(fmaxf(out[0].sep, out[1].sep), 0.f)+1e-6f;
                    r = in_box ? fmaxf(fminf(far, top_sep), DEPTH) : fminf(far, top_sep);
                }
            }
            }
        }
    }
    return m;
}
D int cell_hash(int x, int y, int z) { return ((x*73856093)^(y*19349663)^(z*83492791))&(CELLS-1); }
D int cell_of(V p) {
    return cell_hash(int(floorf(p.x)), int(floorf(p.y)), int(floorf(p.z)));
}

D SRow &spot_begin(const Soft &o, const V *was, const SSpot &q, const Stuff &m, SRow *out, int &k, unsigned key, V nn) {
    const bool node = q.v[1] < 0; const int i0 = q.v[0];
    SRow &r = out[k++];
    r = {}; r.a[0] = i0; r.a[1] = node ? -1 : q.v[1]; r.a[2] = -1; r.wa[0] = node ? 1 : .5f; r.wa[1] = node ? 0 : .5f; r.area = q.area; r.key = key; r.n = nn; r.scale = 1; r.body = -1;
    if (m.core == -2) {
        // Lump one third of each facing triangle's projected area at this vertex.
        float area = 0;
        for (int j = o.tri_first[i0]; j < o.tri_first[i0+1]; j++) {
            const STri &t = o.tri[o.tri_of[j]>>2];
            V a = was[t.v[0]];
            area += fmaxf(0, -dot(nn, cross(was[t.v[1]]-a, was[t.v[2]]-a)));
        }
        r.area = area/6;
    }
    for (int &b : r.b) b = -1;
    return r;
}
D bool spot_shared(const SSpotNow *seen, const SRow *raw, const SSpot &q, int b, int mate, V nn) {
    if (q.v[1] < 0) return false;
    for (int e : {q.v[0], q.v[1]}) {
        bool there = false;
        for (int j = 0; j < seen[e].n; j++) { const SRow &r = raw[e*SPOT_ROWS+j]; there |= r.body == b && r.mate == mate && dot(r.n, nn) > .98f; }
        if (!there) return false;
    }
    return true;
}
D float spot_stuck(const SSpotNow *seen, const SRow *raw, const SRow *mine, int nold, const SSpot &q, int b, int mate, V nn, float over) {
    for (int j = 0; j < nold; j++) if (mate ? mine[j].mate && dot(mine[j].n, nn) > .5f : mine[j].body == b) return 0.f;
    if (q.v[1] >= 0) for (int e : {q.v[0], q.v[1]}) for (int j = 0; j < seen[e].n; j++) { const SRow &r = raw[e*SPOT_ROWS+j]; if (r.body == b && r.mate == mate && dot(r.n, nn) > .5f) return r.give; }
    return fmaxf(over, 0);
}
D void spot_keep(const SSpotNow *seen, const SRow *raw, const SRow *mine, int nold, const SSpot &q, const Stuff &m, const Body *body, int b, SRow &r, V lb, float sep) {
    r.body = b; r.lb = lb; r.give = spot_stuck(seen, raw, mine, nold, q, b, 0, r.n, -sep); r.mu = sqrtf(m.mu*body[b].mu);
    float best = .8f;
    for (int j = 0; j < nold; j++) if (mine[j].body == b && mine[j].key == r.key) { const float d = dot(mine[j].n, r.n); if (d > best) { best = d; r.hold = mine[j].hold; r.jn = mine[j].jn; r.give = mine[j].give; } }
}
D bool wrong_v(const int *rb, V rn, const int *ob, V on) {
    bool same = false; for (int k = 0; k < 3; k++) same |= rb[k] == ob[0] || rb[k] == ob[1] || rb[k] == ob[2];
    return same && dot(rn, on) < -.3f;
}
D int warp_claim(int *ctr) { int base = !(threadIdx.x&31) ? atomicAdd(ctr, 32) : 0; return __shfl_sync(0xffffffff, base, 0); }
template<bool is_rim>
__device__ __noinline__ void soft_rigid_work(const Shared &s, SoftShared &c, const Soft &o, const World &w, const Body *body, const V *was, const int *first, const SRow *old, const SRow *raw, const SSpotNow *seen, const int *work, int cap, int nmov, int nsta, SRow *scratch, int *head, int *next_hit, float reach, float tick, bool fresh) {
    const int tot = nmov+nsta, lane = threadIdx.x&31;
    for (int base; (base = warp_claim(&c.scan[is_rim ? 5 : 6])) < tot;) {
        const int idx = base+lane;
        if (idx >= tot) continue;
        const int pair = idx < nmov ? work[idx] : work[cap-1-(idx-nmov)];
        const int i = pair>>8, bj = pair&255, b = c.close[bj];
        const BodyMesh &M = w.body[b]; const Pose &T = s.pose[b];
        const SSpot &q = o.spot[i];
        const int i0 = q.v[0], i1 = q.v[1] < 0 ? i0 : q.v[1];
        const Stuff &m = o.stuff[o.node[i0].stuff];
        const float far = m.half+fminf(reach+tick*s.quick[b], REACH);
        Touch z[3]; float where[2], part[2];
        int nt;
        if constexpr (is_rim) nt = rims(w, o, M.root, inv(T, was[i0]), inv(T, was[i1]), far, z, where, part);
        else { const V at = inv(T, (was[i0]+was[i1])*.5f); nt = m.core < 0 ? touching<true>(w, M.root, at, 0, far, z) : touching(w, M.root, at, m.half, far-m.half, z); }
        if (!nt) continue;
        const SRow *mine = old+first[i]; const int nold = fresh ? 0 : first[i+1]-first[i];
        for (int j = 0; j < nt; j++) {
            const V nn = rot(T.q, z[j].n);
            if (!is_rim && spot_shared(seen, raw, q, b, 0, nn)) continue;
            const int pos = atomicAdd(&c.scan[4], 1);
            if (pos >= o.rows) break;
            int slot = pos;
            SRow &r = spot_begin(o, was, q, m, scratch, slot, is_rim ? 1 : 0, nn);
            if constexpr (is_rim) { r.wa[0] = 1-where[j]; r.wa[1] = where[j]; r.area *= part[j]; }
            spot_keep(seen, raw, mine, nold, q, m, body, b, r, z[j].q, is_rim ? z[j].sep-m.half : z[j].sep);
            r.sep = float(bj*8+(is_rim ? 4 : 0)+j);
            next_hit[pos] = atomicExch(&head[i], pos);
        }
    }
}
template<class F> D void around_tris(const Soft &o, const int *cell, const int *listed, const unsigned *centres, V low, float grain, float per, V p, float far, const unsigned *kin, F &&use) {
    const V from = p-low-v3(.5f*grain); far += grain;
    constexpr int MANY = 16;
    const int ix = int(floorf(p.x*per)), iy = int(floorf(p.y*per)), iz = int(floorf(p.z*per));
    int found[MANY], m = 0, k = 0, i = 0, end = 0;
    while (k < 27 || i < end) {
        while (m < MANY && (k < 27 || i < end)) {
            if (i >= end) { const int q = cell_hash(ix+k%3-1, iy+k/3%3-1, iz+k/9-1); i = q ? cell[q-1] : 0; end = cell[q]; k++; continue; }
            const unsigned y = centres[i];
            if (len2(v3(float(y&1023), float(y>>10&1023), float(y>>20))*grain-from) < far*far) found[m++] = i;
            i++;
        }
        int left = 0;
        for (int j = 0; j < m; j++) { const int f = listed[found[j]]; if (!kin || !(kin[f>>5]>>(f&31)&1)) found[left++] = f; }
        for (int j = 0; j < left; j++) use(found[j], o.tri[found[j]]);
        m = 0;
    }
}
__device__ __noinline__ void soft_self_spot(SoftShared &c, const Soft &o, const V *was, const V *normal, const int *cell, const int *listed, const unsigned *centres, const int *first, const SRow *old, SRow *raw, SSpotNow *seen, V low, float grain, float per, float thick, float ahead, bool fresh, bool sheets, int lim_spot) {
    auto around = [&](V p, float far, const unsigned *kin, auto &&use) { around_tris(o, cell, listed, centres, low, grain, per, p, far, kin, use); };
    auto rim = [&](int e) { return o.near_first[e+1]-o.near_first[e] > o.tri_first[e+1]-o.tri_first[e]; };
    for (int i; (i = atomicAdd(&c.next, 1)) < lim_spot;) {
        const SSpot &q = o.spot[i]; const bool node = q.v[1] < 0;
        const int i0 = q.v[0], i1 = node ? i0 : q.v[1];
        const Stuff &m = o.stuff[o.node[i0].stuff];
        const V p0 = was[i0], p1 = was[i1], p = (p0+p1)*.5f;
        SRow *out = raw+i*SPOT_ROWS; SSpotNow &here = seen[i];
        here.cut = 0;
        if (!q.area || !(len2(p) < 1e12f)) { here.n = 0; continue; }
        const SRow *mine = old+first[i]; const int nold = fresh ? 0 : first[i+1]-first[i];
        int k = here.n;
        const float half_area = q.area*.5f, edge_l = node ? 0.f : len(p1-p0)*.5f;
        auto beside = [&](const SRow &r, V d) {
            if (m.press <= 0 || m.core < 0) return false;
            const V a = was[r.b[0]], up = unit(cross(was[r.b[1]]-a, was[r.b[2]]-a));
            if (len2(d-up*dot(d, up)) <= 1e-10f) return false;
            bool border = true;
            int corner = 0, count = 0;
            for (int e = 0; e < 3; e++) if (r.wb[e] > 1e-5f) {
                count++;
                border &= rim(r.b[e]);
                if (r.wb[e] > r.wb[corner]) corner = e;
            }
            if (border) return true;
            if (!node || count == 3) return false;
            const V contact = p-d;
            for (int j = o.tri_first[r.b[corner]]; j < o.tri_first[r.b[corner]+1]; j++) {
                const STri &t = o.tri[o.tri_of[j]>>2];
                bool adjacent = true;
                for (int e = 0; e < 3; e++) if (r.wb[e] > 1e-5f)
                    adjacent &= r.b[e] == t.v[0] || r.b[e] == t.v[1] || r.b[e] == t.v[2];
                if (adjacent) for (int v : t.v)
                    if (v != r.b[0] && v != r.b[1] && v != r.b[2] && dot(d, was[v]-contact) > 0) return true;
            }
            return false;
        };
        if (!sheets) {
            const auto *kin = o.kin+size_t(i)*o.kins;
            for (int j = 0; j < nold && k < SPOT_ROWS; j++) if (mine[j].mate) {
                SRow &r = out[k++]; r = mine[j];
                bool cut = false;
                auto to = [&](const STri &y, V &qq, float *wb, float &u) {
                    const V b = was[y.v[0]], e1 = was[y.v[1]]-b, e2 = was[y.v[2]]-b; u = 0;
                    if (!node) {
                        V at;
                        if (m.core >= 0) {
                            const V mt = cross(e1, e2);
                            if (pierces_hit(p0, p1, b, e1, e2, mt, dot(p0-b, mt), dot(p1-b, mt))
                                && pierces_way(o, was, normal, i0, i1, y.v, p0, p1, b, e1, e2, ahead, at, qq, wb, u)) { cut = true; return at; }
                        }
                        cut = false;
                        return between(p0, p1, b, e1, e2, qq, wb, u);
                    }
                    nearest(b, e1, e2, p, qq, wb); return p;
                };
                float u; STri t; for (int e = 0; e < 3; e++) t.v[e] = r.b[e];
                V qq, at = to(t, qq, r.wb, u);
                if (fminf(fminf(r.wb[0], r.wb[1]), r.wb[2]) <= 0) {
                    const int z = r.wb[0] > r.wb[1] ? r.wb[0] > r.wb[2] ? 0 : 2 : r.wb[1] > r.wb[2] ? 1 : 2, corner = r.b[z];
                    float close = (cut ? -1.f : 0.f)+len2(at-qq)-1e-12f;
                    bool was_cut = cut;
                    for (int tt = o.tri_first[corner]; tt < o.tri_first[corner+1]; tt++) {
                        const int f = o.tri_of[tt]>>2;
                        const STri &y = o.tri[f];
                        if (y.v[0] == i0 || y.v[1] == i0 || y.v[2] == i0 || y.v[0] == i1 || y.v[1] == i1 || y.v[2] == i1) continue;
                        const bool is_kin = kin[f>>5]>>(f&31)&1;
                        if (is_kin && node) continue;
                        V zz; float wb[3], w; const V x = to(y, zz, wb, w);
                        if (is_kin && !cut) continue;
                        const float l = (cut ? -1.f : 0.f)+len2(x-zz);
                        if (l >= close) continue;
                        close = l; was_cut = cut; qq = zz; at = x; u = w;
                        for (int e = 0; e < 3; e++) { r.b[e] = y.v[e]; r.wb[e] = wb[e]; }
                    }
                    cut = was_cut;
                }
                r.wa[0] = 1-u; r.wa[1] = u;
                const V d = at-qq; const float l = len(d);
                const bool was_cut_row = r.key == CUT;
                r.key = cut ? CUT : 0;
                if (cut) { r.area = half_area; r.n = d/-l; r.scale = r.mu = r.give = 0; r.hold = v3(0); here.cut = -1; atomicAdd(&c.cut, 1); continue; }
                if (was_cut_row) { r.area = 0; continue; }
                r.area = beside(r, d) ? 0 : half_area;
                if (l < 1e-6f) continue;
                const bool through = r.jn > 0 && dot(d, r.n) < 0, back = l < THROUGH*m.half;
                r.n = through && back ? d/-l : d/l;
                if (through && !back) { r.hold = v3(0); r.jn = 0; r.give = m.half/r.scale-l; }
            }
            here.n = k;
            continue;
        }
        const V own = node ? normal[i0] : unit(normal[i0]+normal[i1]);
        struct Best { V n; float u, wb[3]; } best[5]; float close[5] = {1e9f, 1e9f, 1e9f, 1e9f, -1e9f}; int which[5] = {-1, -1, -1, -1, -1};
        V first_way[2]; bool any[2] = {}, wedge = false;
        uint16_t cand[16]; int ncand = 0;
        const auto *kin = o.kin+size_t(i)*o.kins;
        const V elo = node ? p : vmin(p0, p1), ehi = node ? p : vmax(p0, p1);
        auto check_tri = [&](int more, int f, const STri &t) {
            if (!more) { for (int e : t.v) if (e == i0 || e == i1) return; }
            const bool is_kin = !node && !more && !o.kin_shared_only && m.core >= 0 && (kin[f>>5]>>(f&31)&1);
            V qq; float wb[3];
            const V a = was[t.v[0]], b_v = was[t.v[1]], c_v = was[t.v[2]];
            const V tlo = vmin(vmin(a, b_v), c_v), thi = vmax(vmax(a, b_v), c_v);
            float u = 0; V at = p;
            if (!node && !more && m.core >= 0 && !(elo.x > thi.x || ehi.x < tlo.x || elo.y > thi.y || ehi.y < tlo.y || elo.z > thi.z || ehi.z < tlo.z)) {
                const V e1 = b_v-a, e2 = c_v-a, mt = cross(e1, e2);
                if (pierces_hit(p0, p1, a, e1, e2, mt, dot(p0-a, mt), dot(p1-a, mt))
                    && pierces_way(o, was, normal, i0, i1, t.v, p0, p1, a, e1, e2, ahead, at, qq, wb, u)) {
                    const float l = -len(at-qq);
                    if (l < close[4] || (l == close[4] && f >= which[4])) return;
                    close[4] = l; which[4] = f;
                    Best &r = best[4]; r.u = u; r.n = (at-qq)/l;
                    for (int j = 0; j < 3; j++) r.wb[j] = wb[j];
                    return;
                }
            }
            if (is_kin) return;
            const Stuff &z = o.stuff[t.stuff];
            const float lim = m.half+z.half+ahead;
            if (!more) {
                const V gap = vmax(v3(0), vmax(elo-thi, tlo-ehi));
                if (len2(gap) > lim*lim) return;
            }
            const V e1 = b_v-a, e2 = c_v-a;
            if (node) nearest(a, e1, e2, p, qq, wb); else at = between(p0, p1, a, e1, e2, qq, wb, u, sq(lim+edge_l+1e-6f));
            V d = at-qq; float l = len(d);
            if (l > lim) return;
            if (!more) { if (o.ntri <= 65535 && ncand < 16) cand[ncand] = uint16_t(f); ncand++; }
            V nn = l > 1e-6f ? d/l : unit(cross(e1, e2));
            for (int j = 0; j < nold; j++) if (mine[j].mate && mine[j].jn > 0) {
                const SRow &r = mine[j];
                bool there = false; for (int e : t.v) there |= e == r.b[0] || e == r.b[1] || e == r.b[2];
                if (there && dot(r.n, nn) < -.3f && l < THROUGH*m.half) { nn = -nn; l = -l; break; }
            }
            const int own_side = dot(nn, own) > 0 ? 0 : 1, side = own_side+more;
            if (!more) { if (!any[own_side]) { any[own_side] = true; first_way[own_side] = nn; } else wedge |= dot(nn, first_way[own_side]) < .87f; }
            else if (dot(nn, best[own_side].n) > .5f) return;
            if (l > close[side] || (l == close[side] && f >= which[side])) return;
            close[side] = l; which[side] = f;
            Best &r = best[side]; r.u = u; r.n = nn;
            for (int j = 0; j < 3; j++) r.wb[j] = wb[j];
        };
        around(p, o.wide+2*thick+ahead, node || m.core < 0 || o.kin_shared_only ? kin : nullptr, [&](int f, const STri &t) { check_tri(0, f, t); });
        if (wedge) {
            if (o.ntri <= 65535 && ncand <= 16) { for (int ci = 0; ci < ncand; ci++) check_tri(2, cand[ci], o.tri[cand[ci]]); }
            else around(p, o.wide+2*thick+ahead, kin, [&](int f, const STri &t) { check_tri(2, f, t); });
        }
        auto wanted = [&](int side) {
            if (node) return true;
            const bool mid = best[side].u == .5f;
            if (m.press < 0 || m.core < 0) return !(mid && spot_shared(seen, raw, q, -1, 1, best[side].n));
            if (mid) return false;
            float least = 1e9f; bool had = false;
            for (int e : {i0, i1}) for (int j = 0; j < seen[e].n; j++) {
                const SRow &r = raw[e*SPOT_ROWS+j];
                if (!r.mate || dot(r.n, best[side].n) < .5f) continue;
                V qq = v3(0); for (int z = 0; z < 3; z++) qq += was[r.b[z]]*r.wb[z];
                least = fminf(least, dot(was[e]-qq, r.n));
            }
            for (int j = 0; j < nold; j++) had |= mine[j].mate && mine[j].jn > 0 && dot(mine[j].n, best[side].n) > .7f;
            return close[side] < least-(had ? 0 : .1f*m.half);
        };
        const bool cut = which[4] >= 0;
        if (cut) { here.cut = which[4]+1; atomicAdd(&c.cut, 1); if (best[4].u == 0 || 1-best[4].u == 0) atomicMax(&seen[best[4].u == 0 ? i0 : i1].cut, i); }
        auto emit = [&](int side) {
            if (which[side] < 0 || k >= SPOT_ROWS || (side < 4 && ((cut && wrong_v(o.tri[which[side]].v, best[side].n, o.tri[which[4]].v, best[4].n)) || !wanted(side)))) return;
            const STri &bt = o.tri[which[side]];
            SRow &r = spot_begin(o, was, q, m, out, k, side == 4 ? CUT : 0, best[side].n); r.wa[0] = 1-best[side].u; r.wa[1] = best[side].u;
            r.mu = m.mu; r.mate = 1; r.scale = side == 4 ? 0 : (m.half > 0 ? m.half/(m.half+o.stuff[bt.stuff].half) : 1);
            for (int j = 0; j < 3; j++) { r.b[j] = bt.v[j]; r.wb[j] = best[side].wb[j]; }
            r.area = side < 4 && beside(r, best[side].n*close[side]) ? 0 : half_area;
            if (side == 4) { r.mu = 0; return; }
            r.give = spot_stuck(seen, raw, mine, nold, q, -1, 1, r.n, m.half/r.scale-close[side]);
            float d = .7f;
            for (int j = 0; j < nold; j++) if (mine[j].mate && dot(mine[j].n, r.n) > d) { d = dot(mine[j].n, r.n); r.hold = mine[j].hold; r.jn = mine[j].jn; r.give = mine[j].give; }
        };
        if (cut) emit(4);
        for (int side = 0; side < 4; side++) emit(side);
        here.n = k;
    }
}

#include "glue.h"
__device__ __noinline__ void soft_search(Shared &s, SoftShared &c, const Soft &o, int en, const World &w, const Body *body, const Params &P, float h, int refinement) {
    const SoftHere H{o, size_t(en)};
    const int tid = threadIdx.x, nb = w.nb, n = o.n;
    SEnv &E = H.env(); D3 *x = H.x(); const float4 *v = H.v(); V *was = H.of(o.was, n), *normal = H.of(o.normal, n);
    // Nothing has moved: everything touches where it did.
    meet();
    ONCE { c.fast = 0; c.next = 0; c.near = 0; c.go = E.fresh; }
    meet();
    float way = 0, quick = 0;
    for (int i = tid; i < n; i += THREADS) { way = fmaxf(way, len(v3(x[i])-was[i])); quick = fmaxf(quick, len(v3(v[i]))); }
    for (int b = tid; b < nb; b += THREADS) if (s.bkind[b] != STATIC && s.bkind[b] != CABLE && w.body[b].root >= 0) {
        const Pose &a = s.pose[b], &z = E.seen[b]; const Q q = a.q*conj(z.q);
        way = fmaxf(way, len(a*w.body[b].c-z*w.body[b].c)+2*len(v3(q.x, q.y, q.z))*w.body[b].r);
    }
    if (!(way < 2e-5f)) c.go = true;
    atomicMax(&c.fast, int(fminf(quick, 100.f)*1e6f));
    meet();
    if (!c.go) return;
    const bool fresh = E.fresh;
    float mean[3] = {0, 0, 0}, off = 0;                  // how fast its parts move against each other
    for (int i = tid; i < n; i += THREADS) { mean[0] += v[i].x; mean[1] += v[i].y; mean[2] += v[i].z; }
    add_up(c, mean, 3);
    for (int i = tid; i < n; i += THREADS) off = fmaxf(off, len(v3(v[i])-v3(mean[0], mean[1], mean[2])*(1.f/n)));
    atomicMax(&c.near, int(fminf(off, 100.f)*1e6f));
    meet();
    const float loose = c.near*1e-6f;
    meet();
    ONCE { c.near = 0; c.cut = 0; }
    const float fast = c.fast*1e-6f, tick = 1.2f*P.dt/(P.searches*refinement);
    float thick = 0; for (int i = 0; i < o.nstuff; i++) thick = fmaxf(thick, o.stuff[i].half);
    // A tube rechecks neighbours after at most half a wall radius of
    // relative travel. Keep at least one wall plus the usual motion margin.
    const float used = 2*tick*loose, ahead = fminf(fmaxf(o.tube ? 2*thick : .006f, used), REACH)+.0005f;       // contact between parts of a sheet is found so long before
    const float size = o.wide+2*thick+ahead+.002f;     // two parts of a sheet may touch if the middle of the one triangle is so close; the grid's cells
    for (int i = tid; i < n; i += THREADS) was[i] = v3(x[i]);
    for (int b = tid; b < nb; b += THREADS) E.seen[b] = s.pose[b];
    ONCE {
        c.net_status = 0;
        // A strip keeps only the nearest triangle on each side. The
        // broad-phase margin may span several triangles in a knot.
        float reuse = ahead;
        for (int i = 0; i < o.nstuff; i++) if (o.stuff[i].press < 0) reuse = fminf(reuse, .5f*o.stuff[i].half);
        // Large banks can translate together. Reuse signed face pairs
        // only over very small relative travel, never across a reset.
        if (o.paired) reuse = 2e-5f;
        c.sheets = c.grid = (o.paired && !o.work) || fresh || E.left < used;
        E.left = (c.sheets ? reuse : E.left)-used;
    }
    meet();
    const bool sheets = c.sheets;
    // Middles in 1/1023 of the box around all: a word for each, exact enough to tell what is near.
    float edge[6] = {1e6f, 1e6f, 1e6f, 1e6f, 1e6f, 1e6f};
    for (int i = tid; i < n; i += THREADS) { const V p = was[i]; edge[0] = fminf(edge[0], p.x); edge[1] = fminf(edge[1], p.y); edge[2] = fminf(edge[2], p.z); edge[3] = fminf(edge[3], -p.x); edge[4] = fminf(edge[4], -p.y); edge[5] = fminf(edge[5], -p.z); }
    least(c, edge, 6);
    const V low = v3(edge[0], edge[1], edge[2]); const float grain = fmaxf(fmaxf(-edge[3]-low.x, -edge[4]-low.y), fmaxf(-edge[5]-low.z, 1e-3f))*(1/1023.f);
    ONCE {                                               // the bodies that any part of a sheet can be close to; most of the arm never is
        const V half = (v3(-edge[3], -edge[4], -edge[5])-low)*.5f, mid = low+half;
        c.nclose = 0;
        for (int b = 0; b < nb; b++) {
            const BodyMesh &M = w.body[b];
            if (M.root < 0 || s.bkind[b] == CABLE) continue;
            const V d = s.pose[b]*M.c-mid; const float far = M.r+thick+REACH;
            if (!b || len2(v3(fmaxf(fabsf(d.x)-half.x, 0), fmaxf(fabsf(d.y)-half.y, 0), fmaxf(fabsf(d.z)-half.z, 0))) < far*far) c.close[c.nclose++] = short(b);
        }
    }
    const V high = v3(-edge[3], -edge[4], -edge[5]);
    auto reaches = [&](int b) { return fminf(.0005f+tick*(fast+s.quick[b]), REACH); };
    auto caught = [&](int i, V &p) {                     // is this sharp corner of a rigid thing among the sheets?
        const int b = o.corner[i].body;
        p = s.pose[b]*w.vert[o.corner[i].vert].p;
        const float r = thick+reaches(b);
        return p.x > low.x-r && p.y > low.y-r && p.z > low.z-r && p.x < high.x+r && p.y < high.y+r && p.z < high.z+r;
    };
    for (int i = tid; i < o.ncorner; i += THREADS) { V p; if (caught(i, p)) c.grid = true; }
    meet();
    int *cell = c.cell, *listed = H.of(o.listed, o.ntri);
    unsigned *centres = o.work ? reinterpret_cast<unsigned *>(H.of(o.work,n)) : c.at;
    const float per = 1/size;
    if (c.grid) {
        auto mid = [&](const STri &t) { return (was[t.v[0]]+was[t.v[1]]+was[t.v[2]])*(1/3.f); };
        for (int i = tid; i <= CELLS; i += THREADS) cell[i] = 0;
        meet();
        for (int f = tid; f < o.ntri; f += THREADS) atomicAdd(cell+cell_of(mid(o.tri[f])*per), 1);
        meet();
        starts(c, cell, CELLS+1);
        for (int f = tid; f < o.ntri; f += THREADS) {    // afterwards a cell ends where it began, and the one before it is its beginning
            const STri &t = o.tri[f]; const V m = mid(t), q = (m-low)*(1/grain); const int k = atomicAdd(cell+cell_of(m*per), 1);
            listed[k] = f; centres[k] = unsigned(q.x)|unsigned(q.y)<<10|unsigned(q.z)<<20;
        }
    }
    if (sheets) for (int i = tid; i < n; i += THREADS) {
        V m = v3(0);
        for (int k = o.tri_first[i]; k < o.tri_first[i+1]; k++) { const STri &t = o.tri[o.tri_of[k]>>2]; m += cross(was[t.v[1]]-was[t.v[0]], was[t.v[2]]-was[t.v[0]]); }
        normal[i] = unit(m);
    }
    meet();
    // Triangles within `far` of a place, but none that is kin to the spot (Soft.kin; null: all): calls back with each, some twice. First all that are near are found, then all are
    // looked up, then all are used: so the 32 threads that walk together wait for the memory together.
    auto around = [&](V p, float far, const unsigned *kin, auto &&use) { around_tris(o, cell, listed, centres, low, grain, per, p, far, kin, use); };
    const int *first = H.first(); const SRow *old = H.rows(E.flip);
    SRow *raw = H.of(o.raw, o.nspot*SPOT_ROWS+NEAR_CORNERS);
    SSpotNow *seen = H.of(o.seen, o.nspot);
    auto wrong = [](const SRow &r, const SRow &out) { return wrong_v(r.b, r.n, out.b, out.n); };
    int *work = H.of(o.links, 6*o.rows);
    const int cap = 2*o.rows;
    int *rim_work = work+cap, *head = work+4*o.rows, *next_hit = head+o.nspot;
    SRow *scratch = H.rows(E.flip^1);
    const float reach = .0005f+tick*fast;
    for (int pass = 0; pass < (o.paired ? 1 : 2); pass++) {
        const int start = pass ? n : 0, lim = pass ? o.nspot : n;
        for (int i = start+tid; i < lim; i += THREADS) {
            seen[i].n = 0; seen[i].cut = 0; head[i] = -1;
            if (fresh) seen[i].with[0] = seen[i].with[1] = -1;
        }
        // Compact active (spot, body) pairs across close bodies in batches of 16, moving bodies first for warp coherence.
        for (int j0 = 0; j0 < max(c.nclose, 1); j0 += 16) {
            const int j1 = min(j0+16, c.nclose);
            ONCE { for (int q = 0; q < 7; q++) c.scan[q] = 0; c.next = start; }
            meet();
            for (int i = start+tid; i < lim; i += THREADS) {
                const SSpot &q = o.spot[i];
                const int i0 = q.v[0], i1 = pass ? q.v[1] : i0;
                const V p0 = was[i0], p1 = was[i1], p = (p0+p1)*.5f;
                if (!q.area || !(len2(p) < 1e12f)) continue;
                const Stuff &m = o.stuff[o.node[i0].stuff];
                const float l = pass ? len(p1-p0)*.5f : 0.f;
                SSpotNow &here = seen[i];
                const SRow *mine = old+first[i]; const int nold = fresh ? 0 : first[i+1]-first[i];
                SRow *out = raw+i*SPOT_ROWS; int k = here.n;
                bool used = here.cut != 0;
                for (int j = j0; j < j1; j++) {
                    const int b = c.close[j]; const BodyMesh &M = w.body[b];
                    if (o.parent && b && o.parent[i0] == b && o.parent[i1] == b) continue;
                    const float far = m.half+fminf(reach+tick*s.quick[b], REACH);
                    const Pose &T = s.pose[b]; const V at = inv(T, p);
                    const bool has_rim = pass && o.sharp_node[M.root];
                    if (!b) {
                        const float way = len(p-here.seen);
                        if (!fresh && here.clear > way+far+l) continue;
                        if (!fresh && here.clear <= 0 && way < 1e-4f) {
                            for (int rj = 0; rj < nold && k < SPOT_ROWS; rj++) if (!mine[rj].mate && !mine[rj].body) { out[k] = mine[rj]; out[k].sep = float(j*8); k++; }
                            continue;
                        }
                        here.seen = p; here.clear = !near(w, M.root, at, .04f) ? .04f : !near(w, M.root, at, .02f) ? .02f : !near(w, M.root, at, .01f) ? .01f : 0;
                        if (here.clear > far+l) continue;
                        here.clear = 0;
                        const int s0 = atomicAdd(&c.scan[1], 1); if (s0 < cap) work[cap-1-s0] = (i<<8)|j;
                        if (has_rim) { const int s1 = atomicAdd(&c.scan[3], 1); if (s1 < cap) rim_work[cap-1-s1] = (i<<8)|j; }
                    } else {
                        if (!(len2(at-M.c) < sq(M.r+far+l))) continue;
                        int z = here.with[1] == b;
                        if (!o.foundation && !fresh && here.with[z] == b && len2(at-here.there[z]) < 1e-8f) {
                            for (int rj = 0; rj < nold && k < SPOT_ROWS; rj++) if (mine[rj].body == b) { out[k] = mine[rj]; out[k].sep = float(j*8); k++; }
                            continue;
                        }
                        z = here.with[0] != b && (here.with[1] == b || used); used = true;
                        here.with[z] = b; here.there[z] = at;
                        const float tfar = m.core < 0 ? fmaxf(far, DEPTH) : far;
                        const float bt2 = sq(tfar), br2 = sq(tfar+l);
                        const Node &rn = w.node[M.root];
                        bool near_t = false, near_r = false;
                        for (int g = 0; g < 4; g++) if (rn.count[g] >= 0) {
                            const float d2 = outside(rn, g, at);
                            if (d2 < bt2) near_t = true;
                            if (has_rim && d2 < br2) near_r = true;
                        }
                        if (near_t) { const int s0 = atomicAdd(&c.scan[0], 1); if (s0 < cap) work[s0] = (i<<8)|j; }
                        if (near_r) { const int s1 = atomicAdd(&c.scan[2], 1); if (s1 < cap) rim_work[s1] = (i<<8)|j; }
                    }
                }
                here.n = k; here.cut = j1 < c.nclose ? used : 0;
            }
            meet();
            const int nmt = min(c.scan[0], cap), nst = min(c.scan[1], cap-nmt);
            const int nmr = min(c.scan[2], cap), nsr = min(c.scan[3], cap-nmr);
            if (nmr+nsr) soft_rigid_work<true>(s, c, o, w, body, was, first, old, raw, seen, rim_work, cap, nmr, nsr, scratch, head, next_hit, reach, tick, fresh);
            if (nmt+nst) soft_rigid_work<false>(s, c, o, w, body, was, first, old, raw, seen, work, cap, nmt, nst, scratch, head, next_hit, reach, tick, fresh);
            if (j1 == c.nclose && !o.paired) soft_self_spot(c, o, was, normal, cell, listed, centres, first, old, raw, seen, low, grain, per, thick, ahead, fresh, sheets, lim);
            meet();
            // Scatter only the spots with new rigid hits, keeping rigid rows before self rows in exact close-body order.
            if (c.scan[4]) {
                for (int i = start+tid; i < lim; i += THREADS) if (head[i] >= 0) {
                    int ids[16], nh = 0;
                    for (int p = head[i]; p >= 0 && nh < 16; p = next_hit[p]) ids[nh++] = p;
                    head[i] = -1;
                    for (int a = 1; a < nh; a++) {
                        const int key = ids[a]; const float ks = scratch[key].sep; int b = a;
                        while (b > 0 && scratch[ids[b-1]].sep > ks) { ids[b] = ids[b-1]; b--; }
                        ids[b] = key;
                    }
                    SRow *out = raw+i*SPOT_ROWS;
                    const int ntot = seen[i].n;
                    int nrig = 0;
                    while (nrig < ntot && !out[nrig].mate) nrig++;
                    const int nself = ntot-nrig, new_nrig = max(nrig, min(nrig+nh, SPOT_ROWS-2)), keep_self = min(nself, SPOT_ROWS-new_nrig);
                    for (int q = keep_self-1; q >= 0; q--) out[new_nrig+q] = out[nrig+q];
                    int k = nrig;
                    for (int a = 0; a < nh; a++) {
                        const SRow &nr = scratch[ids[a]];
                        int pos = k;
                        while (pos > 0 && out[pos-1].sep > nr.sep) pos--;
                        if (pos >= SPOT_ROWS-2) continue;
                        for (int q = min(k, SPOT_ROWS-3); q > pos; q--) out[q] = out[q-1];
                        out[pos] = nr;
                        if (k < SPOT_ROWS-2) k++;
                    }
                    seen[i].n = k+keep_self;
                }
                meet();
            }
        }
    }
    ONCE { c.next = n; c.near = 0; }
    meet();
    // A vertex on the rim of a flat punch can slide off its mate under
    // an arbitrarily small lateral shift. Integrate pressure inside the
    // triangle instead, using both surfaces with half weight each.
    if (o.paired) {
        for (int i; (i = atomicAdd(&c.next, 1)) < o.nspot;) {
            if (!sheets) {
                seen[i].n = first[i+1]-first[i];
                if (seen[i].n) raw[i*SPOT_ROWS] = old[first[i]];
                continue;
            }
            const STri &t = o.tri[i-n];
            const V a = was[t.v[0]], b = was[t.v[1]], d = was[t.v[2]];
            const V p = (a+b+d)*(1.f/3), area = cross(b-a,d-a);
            const int part = o.ranges[t.v[0]].x;
            seen[i].n = 0;
            SRow r{};
            int which = -1;
            float best = ahead*ahead;
            around(p,o.wide+ahead,o.kin+size_t(t.v[0])*o.kins,[&](int f, const STri &z) {
                if (o.ranges[z.v[0]].x == part) return;
                const V x0 = was[z.v[0]], e1 = was[z.v[1]]-x0, e2 = was[z.v[2]]-x0;
                V q;
                float w[3];
                nearest(x0,e1,e2,p,q,w);
                const float l = len2(p-q);
                if (l > best || (l == best && f >= which)) return;
                best = l; which = f;
                r.n = unit(cross(e1,e2));
                for (int j = 0; j < 3; j++) { r.b[j] = z.v[j]; r.wb[j] = w[j]; }
            });
            if (which < 0 || dot(r.n,area) >= 0) continue;
            const STri &z = o.tri[which];
            const float gap = dot(p-was[z.v[0]],r.n);
            if (best > sq(gap)+1e-12f) continue; // outside the opposing patch
            r.body = -1; r.mate = 1; r.scale = 1;
            r.area = -.25f*dot(r.n,area);
            r.mu = sqrtf(o.stuff[t.stuff].mu*o.stuff[z.stuff].mu);
            for (int j = 0; j < 3; j++) { r.a[j] = t.v[j]; r.wa[j] = 1.f/3; }
            r.give = fmaxf(0,-gap);
            if (!fresh && first[i] < first[i+1]) {
                const SRow &prev = old[first[i]];
                if (dot(prev.n,r.n) > .7f && o.ranges[prev.b[0]].x == o.ranges[z.v[0]].x) {
                    r.hold = prev.hold; r.jn = prev.jn; r.give = prev.give;
                }
            }
            raw[i*SPOT_ROWS] = r;
            seen[i].n = 1;
        }
        meet();
    }
    // A node that has gone through a sheet finds it on the wrong side: there only the edge brings it back.
    const bool cut = c.cut > 0;
    if (cut && sheets) for (int i = tid; i < n; i += THREADS) if (const int e = seen[i].cut) for (int j = 0; j < seen[e].n; j++) {
        const SRow &out = raw[e*SPOT_ROWS+j];
        if (out.key == CUT) for (int k = 0; k < seen[i].n; k++) if (SRow &r = raw[i*SPOT_ROWS+k]; r.mate && wrong(r, out)) r.area = 0;
    }
    // Sharp corners of rigid things against the triangles.
    SRow *last = raw+o.nspot*SPOT_ROWS;
    for (int i = tid; i < o.ncorner; i += THREADS) {
        V p;
        if (!caught(i, p)) continue;
        const int b = o.corner[i].body; const Vert &y = w.vert[o.corner[i].vert];
        const Pose &T = s.pose[b]; const V up = rot(T.q, y.n); const float reach = reaches(b);
        SRow r{}; int which = -1; float close = 1e9f;
        around(p, fminf(o.wide+thick+reach, size-.002f), nullptr, [&](int f, const STri &t) {
            V q; float wb[3];
            const V a = was[t.v[0]], e1 = was[t.v[1]]-a, e2 = was[t.v[2]]-a;
            if (!nearest(a, e1, e2, p, q, wb)) return;
            V nn = unit(cross(e1, e2)); if (dot(nn, up) < 0) nn = -nn;
            const float sep = dot(q-p, nn), l = fabsf(sep);
            if (dot(nn, up) < .3f || sep > o.stuff[t.stuff].half+reach || sep < -DEPTH || l > close || (l == close && f >= which)) return;
            if (sep < 0 && !soft_inside(w, w.body[b].root, inv(T, q))) return;
            close = l; which = f; r.n = nn; r.area = t.area*.5f;
            for (int j = 0; j < 3; j++) { r.a[j] = t.v[j]; r.wa[j] = wb[j]; }
        });
        if (which < 0) continue;
        const int k = atomicAdd(&c.near, 1);
        if (k >= NEAR_CORNERS) { s.overflow |= 32; atomicMax(o.full+1, k+1); continue; }
        r.body = b; r.mu = sqrtf(o.stuff[o.node[r.a[0]].stuff].mu*body[b].mu); r.lb = y.p; r.key = 2+i; r.scale = 1; for (int &j : r.b) j = -1;
        if (!fresh) for (int j = first[o.nspot]; j < E.nrow; j++) if (old[j].key == r.key && dot(old[j].n, r.n) > .7f) { r.hold = old[j].hold; r.jn = old[j].jn; }
        last[k] = r;
    }
    meet();
    // One list, always in the same order.
    int *to = H.first(); SRow *now = H.rows(E.flip^1);
    for (int i = tid; i < o.nspot; i += THREADS) to[i] = seen[i].n;
    ONCE to[o.nspot] = 0;
    meet();
    const int all = starts(c, to, o.nspot+1), extra = min(c.near, NEAR_CORNERS);
    bool any_mate = false;
    for (int i = tid; i < o.nspot; i += THREADS) for (int j = 0; j < seen[i].n; j++) if (to[i]+j < o.rows) {
        const SRow &row_j = raw[i*SPOT_ROWS+j];
        any_mate |= row_j.mate != 0;
        now[to[i]+j] = row_j;
    }
    const bool has_mate = meet_or(any_mate);
    for (int i = tid; i < extra; i += THREADS) {
        int rank = 0;
        for (int j = 0; j < extra; j++) rank += last[j].key < last[i].key;
        if (all+rank < o.rows) now[all+rank] = last[i];
    }
    meet();
    if (all > o.rows) for (int i = tid; i <= o.nspot; i += THREADS) to[i] = min(to[i], o.rows);
    const int held = o.glue ? glue_rows(s, c, H, to, now, min(all+extra, o.rows), h) : 0;
    int *link = H.of(o.link, n+1), *links = H.of(o.links, 6*o.rows);
    for (int i = tid; i <= n; i += THREADS) link[i] = 0;
    ONCE { E.nrow = min(all+extra+held, o.rows); if (all+extra+held > o.rows) { s.overflow |= 32; atomicMax(o.full, all+extra+held); } if (sheets && !o.paired && !has_mate) E.left = ahead-used; if (cut) { E.left = 0; if (o.ccd_cap) H.of(o.ccd_pairs, o.ccd_cap)[0].y = 0; } if (fresh && o.ccd_cap) H.of(o.ccd_pairs, o.ccd_cap)[0].y = 0; E.flip ^= 1; E.fresh = 0; }
    meet();
    const int nrow = E.nrow;
    auto each = [&](auto &&use) { for (int i = tid; i < nrow; i += THREADS) for (int j = 0; j < 6; j++) { const int k = j < 3 ? now[i].a[j] : now[i].b[j-3]; if (k >= 0) use(k, 8*i+j+(plain(s, now[i]) ? PLAIN : 0)); } };
    each([&](int k, int) { atomicAdd(link+k, 1); });
    meet();
    starts(c, link, n+1);
    meet();
    int *fill = H.of(o.fill, n);
    for (int i = tid; i < n; i += THREADS) fill[i] = link[i];
    meet();
    each([&](int k, int code) { links[atomicAdd(fill+k, 1)] = code; });
    meet();
    for (int i = tid; i < n; i += THREADS) for (int j = link[i]+1; j < link[i+1]; j++) { const int k = links[j]; int q = j; for (; q > link[i] && links[q-1] > k; q--) links[q] = links[q-1]; links[q] = k; }
    meet();
}

// ---- Forces at the beginning of a substep
#include "elastic.h"
#include "reel.h"
D int opposite_triangle(const Soft &o, int i) {
    const SHinge &g = o.hinge[o.tri[i].hinge[2]];
    return (g.tri[0]>>2) == i ? g.tri[1]>>2 : g.tri[0]>>2;
}
D double transverse(const STri &t, const D3 *x) {
    const D3 a = x[t.v[0]], b = x[t.v[1]], z = x[t.v[2]];
    const double e[3] = {b.x-a.x,b.y-a.y,b.z-a.z}, f[3] = {z.x-a.x,z.y-a.y,z.z-a.z};
    double shear = 0;
    for (int k = 0; k < 3; k++) shear += (e[k]*t.inv[0]+f[k]*t.inv[2])*(e[k]*t.inv[1]+f[k]*t.inv[3]);
    return shear;
}
// The two axial edges of a braid panel have opposite first-order shear
// under pure bending. Use their mean strain (selective reduced integration)
// on the rectangular rest panel. Frictional cloth retains its per-face memory.
D void stretched(const STri &t, const Stuff &m, const D3 *x, SRub *rub, float h, STriNow &q, const STri *mate = nullptr) {
    const D3 a = x[t.v[0]], b = x[t.v[1]], z = x[t.v[2]];
    const double e1[3] = {b.x-a.x, b.y-a.y, b.z-a.z}, e2[3] = {z.x-a.x, z.y-a.y, z.z-a.z}, i0 = t.inv[0], i1 = t.inv[1], i2 = t.inv[2], i3 = t.inv[3];
    double u[3], y[3], uu = -1, yy = -1, uy = 0;
    for (int k = 0; k < 3; k++) { u[k] = e1[k]*i0+e2[k]*i2; y[k] = e1[k]*i1+e2[k]*i3; uu += u[k]*u[k]; yy += y[k]*y[k]; uy += u[k]*y[k]; }
    q.u = v3(float(u[0]), float(u[1]), float(u[2])); q.v = v3(float(y[0]), float(y[1]), float(y[2]));
    const float eu = .5f*float(uu), ev = .5f*float(yy), es = float(mate ? .5*(uy+transverse(*mate, x)) : uy);
    float s0 = m.along*eu+m.both*ev, s1 = m.both*eu+m.across*ev, s2 = m.shear*(1+m.lock*es*es)*es;
    q.shear = m.shear*(1+3*m.lock*es*es/(1+m.stuck));
    // Reduced shear uses one mean strain across a panel. Each triangle
    // therefore supplies half the panel area to its gradient and tangent.
    // On a curved tube the two rest areas differ. Weighting the two rows
    // separately would give non-reciprocal cross terms in the CG product.
    if (mate && t.area != mate->area) {
        const float scale = .5f*(t.area+mate->area)/t.area;
        s2 *= scale;
        q.shear *= scale;
    }
    if (rub && m.stuck > 0) {
        SRub &z = *rub;
        s0 += rubs(m.stuck*m.along, m.rub[0], eu, z.s[0]); s1 += rubs(m.stuck*m.across, m.rub[1], ev, z.s[1]);
        s2 += rubs(m.stuck*m.shear, m.rub[2]*(1+m.grow*fabsf(es)), es, z.s[2]);
    }
    if (m.press == -1) {
        // Incompressible strip. S = Gt (I - C^-1 / det C).
        const double det = fmax((1+uu)*(1+yy)-uy*uy, 1e-8), a = m.shear/(det*det);
        s0 = float(a*(det*det-1-yy)); s1 = float(a*(det*det-1-uu)); s2 = float(a*uy);
    }
    q.bu = (q.u*s0+q.v*s2)*(t.area*h); q.bv = (q.u*s2+q.v*s1)*(t.area*h);
    // A pulled sheet resists being moved sideways; of a pushed one that part is left out, so that the system stays solvable.
    const float mean = .5f*(s0+s1), half = .5f*(s0-s1), l = sqrtf(half*half+s2*s2), hi = fmaxf(mean+l, 0), lo = fmaxf(mean-l, 0), up = .5f*(hi+lo), k = l > 1e-20f ? .5f*(hi-lo)/l : 0;
    q.s[0] = up+k*half; q.s[1] = k*s2; q.s[2] = up-k*half;
}
// A hinge as it is bent there, beyond `rest`, and how that changes with its corners.
D void opened(const SHinge &g, const D3 *x, float rest, SHingeNow &q) {
    const D3 a = x[g.v[0]];
    const V d = x[g.v[1]]-a, y = x[g.v[2]]-a, z = x[g.v[3]]-a, n1 = cross(d, y), n2 = cross(z, d); const float l = fmaxf(len(d), .5f*g.width), l2 = l*l, least = sq(.5f*g.high);      // of a squashed triangle the angle would turn without end
    const float angle = atan2f(dot(cross(n1, n2), d)/l, dot(n1, n2));
    const V p = n1*(l/fmaxf(len2(n1), least)), r = n2*(l/fmaxf(len2(n2), least));
    const float f = dot(y, d)/l2, f2 = dot(z, d)/l2;
    q.g[0] = p*(1-f)+r*(1-f2); q.g[1] = p*f+r*f2; q.g[2] = -p; q.g[3] = -r;
    q.bent = angle-rest;
    if (q.bent > 3.1415927f) q.bent -= 6.2831853f; else if (q.bent < -3.1415927f) q.bent += 6.2831853f;            // folded flat upon itself, and a little over:
    q.rub = q.bent;                                          // friction goes by the angle itself: by one that shrinks again it would push where it should hold
    q.bent *= fminf(1, (3.1415927f-fabsf(q.bent))*4);        // there it lets go, for nobody knows which way it came
}
// Gradient of the sum of the two shear strains at a cell corner.
// Corner 1 occurs once. Corners 0 and 2 occur twice, in opposite order.
D V shear_corner(const Soft &o, const STriNow *tn, int i, int z) {
    auto grad = [&](int f, int j) {
        const float *a = o.tri[f].inv;
        const V u = tn[f].u, v = tn[f].v;
        return j ? u*a[2*j-1]+v*a[2*j-2] : -u*(a[1]+a[3])-v*(a[0]+a[2]);
    };
    V g = grad(i, z);
    return z == 1 ? g : g+grad(opposite_triangle(o, i), 2-z);
}
// What a movement of corner w of a triangle does to its corner z, by rows.
D void pull_of(const STri &t, const STriNow &y, const Stuff &m, int z, int w, float h, V *r) {
    const float a = z == 0 ? -(t.inv[0]+t.inv[2]) : t.inv[2*z-2], b = z == 0 ? -(t.inv[1]+t.inv[3]) : t.inv[2*z-1], c = w == 0 ? -(t.inv[0]+t.inv[2]) : t.inv[2*w-2], d = w == 0 ? -(t.inv[1]+t.inv[3]) : t.inv[2*w-1];
    const float hh = h*h, hs = hh*(1+m.stuck)+h*m.slow, A = t.area*hs;
    V U = y.u, Y = y.v;
    float aa = a, bb = b, cc = c, dd = d;
    if (m.press == -1) strip_basis(U, Y, aa, bb, cc, dd);
    const V g0 = U*cc, g1 = Y*dd, g2 = (U*dd+Y*cc)*(A*y.shear), s0 = (g0*m.along+g1*m.both)*A, s1 = (g0*m.both+g1*m.across)*A, l0 = U*aa, l1 = Y*bb, l2 = U*bb+Y*aa;
    r[0] = s0*l0.x+s1*l1.x+g2*l2.x; r[1] = s0*l0.y+s1*l1.y+g2*l2.y; r[2] = s0*l0.z+s1*l1.z+g2*l2.z;
    const float e = t.area*hh*(a*c*y.s[0]+(a*d+b*c)*y.s[1]+b*d*y.s[2]);
    r[0].x += e; r[1].y += e; r[2].z += e;
}
#include "shell.h"
#include "patch.h"
// A contact as the solver sees it, five times four numbers; those of all contacts lie one kind after the other.
struct Face { Meet m; float wa[3], wb[3]; int a[3], b[3], body, stuff; };
D Face face(const float4 *at, int rows) {
    const float4 p = at[0], q = at[rows], r = at[2*rows], t = at[3*rows], z = at[4*rows];
    const int k0 = __float_as_int(z.x), k1 = __float_as_int(z.y), k2 = __float_as_int(z.z), w = __float_as_int(z.w);
    return {{v3(p), v3(t), p.w, q.w, r.w, t.w}, {q.x, q.y, q.z}, {r.x, r.y, r.z}, {short(k0), k0>>16, short(k1)}, {k1>>16, short(k2), k2>>16}, short(w), w>>16};
}
D float two(int a, int b) { return __int_as_float((a&65535)|b<<16); }
D void put_face(float4 *at, int rows, const SRow &r, int stuff) {
    at[0] = f4(r.n, r.sep+r.give); at[rows] = make_float4(r.wa[0], r.wa[1], r.wa[2], r.area); at[2*rows] = make_float4(r.wb[0], r.wb[1], r.wb[2], r.scale); at[3*rows] = f4(r.side, r.mu);
    at[4*rows] = make_float4(two(r.a[0], r.a[1]), two(r.a[2], r.b[0]), two(r.b[1], r.b[2]), two(r.body, stuff));
}
__device__ __noinline__ void soft_begin(Shared &s, SoftShared &c, const Soft &o, int en, const World &w, const Body *body, EnvView &e, const Params &P, float h) {
    const SoftHere H{o, size_t(en)};
    const int tid = threadIdx.x, n = o.n;
    SEnv &E = H.env(); D3 *x = H.x(); V *normal = H.of(o.normal, n); float4 *v = H.v(), *imp = H.imp(), *force = H.of(o.force, n), *block = H.of(o.block, 96*o.slice[(n+31)/32]);
    STriNow *tn = H.of(o.t, o.ntri); SHingeNow *hn = H.of(o.h, o.nhinge); float *rest = H.of(o.rest, o.nhinge); SRub *rub = H.of(o.rub, o.ntri);
    float4 *base = H.of(o.base, 2*n); SRow *row = H.rows(E.flip); const int nrow = E.nrow;
    ONCE {
        c.payout = P.reel ? payout(e,P) : 1.f;
        c.pieces = false;
        c.patch_dirty = false;
        if (c.net_status < 0) c.net_status = 0;
    }
    meet();
    if (o.nwall) shell_ready(c, o, en, h, P.dt/P.substeps);
    if (o.nb && !o.foundation) for (int i = tid; i < o.nb; i += THREADS) {
        V *local = H.of(o.local, o.stride()*o.nb)+o.stride()*i;
        const Brick &b = o.brick[i];
        H.of(o.frame, o.nb)[i] = brick_frame(b, x, local);
        if (b.rubber_volume) rubber_frame(b, o.stuff[o.node[b.v[0]].stuff], local, o.ring);
    }
    for (int i = tid; i < o.ntri; i += THREADS) {
        const STri t = unwound(o.tri[i],c.payout); const Stuff &m = o.stuff[t.stuff]; STriNow &q = tn[i];
        if (m.core < 0) continue;  // exterior face only
        stretched(t, m, x, rub+i, h, q, m.press == -3 && !m.stuck ? o.tri+opposite_triangle(o, i) : nullptr);
    }
    for (int i = tid; i < o.nhinge; i += THREADS) {
        const SHinge &g = o.hinge[i]; SHingeNow &q = hn[i];
        opened(g, x, rest[i], q);
    }
    for (int i = tid; i < nrow; i += THREADS) {
        SRow &r = row[i];
        if (r.mate == BOND) { glue_off(s, x, r); put_face(H.of(o.face, 5*o.rows)+i, o.rows, r, o.node[r.a[0]].stuff); continue; }
        V p = v3(0); const D3 zero = x[r.a[0]];          // everything is measured from the first node
        for (int j = 1; j < 3; j++) if (r.a[j] >= 0) p += (x[r.a[j]]-zero)*r.wa[j];
        if (r.body >= 0) { const Pose &T = s.pose[r.body]; const V at = T*r.lb; r.sep = dot(p-(d3(at)-zero), r.n); r.side = rot(T.q, r.hold); r.arm = at-s.kin[r.body].x; }
        else { for (int j = 0; j < 3; j++) p -= (x[r.b[j]]-zero)*r.wb[j]; r.sep = dot(p, r.n); r.side = r.hold; }
        // For a solid approaching its own carrier the two impulses are
        // internal. Apply them at the same material point. Using the
        // projected face across a finite search gap introduces a couple
        // and slip even for a rigid rotation of the entire assembly.
        if (r.body > 0 && o.parent && o.nb && abs(o.parent[r.a[0]]) == r.body && o.ranges[r.a[0]].y)
            r.arm = (zero-d3(s.kin[r.body].x))+p;
        r.side = r.side-r.n*dot(r.side, r.n);
        put_face(H.of(o.face, 5*o.rows)+i, o.rows, r, o.node[r.a[0]].stuff);
    }
    meet();
    for (int i = tid; i < o.ntri; i += THREADS) {        // the threads that rub when the sheet is bent: like `rubs`, in all directions together
        const STri &t = o.tri[i]; const Stuff &m = o.stuff[t.stuff];
        tn[i].m = v3(0);
        if (m.stuck <= 0) continue;
        V k = v3(0);
        for (int j = 0; j < 3; j++) if (t.hinge[j] >= 0) k += t.by[j]*(hn[t.hinge[j]].rub+rest[t.hinge[j]]);
        V f = v3(0);
        for (int j = 0; j < 2; j++) {
            float *at = rub[i].k[j];
            if (!(at[0] == at[0])) { at[0] = k.x; at[1] = k.y; at[2] = k.z; }
            const V e = k-v3(at[0], at[1], at[2]), g = v3(m.bend[0]*e.x+m.bend[3]*e.y, m.bend[3]*e.x+m.bend[1]*e.y, m.bend[2]*e.z)*(m.stuck*group(j));
            const float l = sqrtf(g.x*g.x+g.y*g.y+2*g.z*g.z), b = m.fold*group(1-j), c = l > b ? b/l : 1;
            if (c < 1) { at[0] = k.x-e.x*c; at[1] = k.y-e.y*c; at[2] = k.z-e.z*c; }
            f += g*c;
        }
        tn[i].m = f*t.area;
    }
    meet();
    for (int i = tid; i < o.nhinge; i += THREADS) {
        const SHinge &g = o.hinge[i];
        hn[i].rub = (hn[i].rub ? hn[i].bent/hn[i].rub : 1)*(dot(o.tri[g.tri[0]>>2].by[g.tri[0]&3], tn[g.tri[0]>>2].m)+dot(o.tri[g.tri[1]>>2].by[g.tri[1]&3], tn[g.tri[1]>>2].m));
    }
    for (int i = tid; i < n; i += THREADS) {
        const SNode &q = o.node[i]; const Stuff &m = o.stuff[q.stuff];
        const V now = q.mass > PINNED ? v3(0) : v3(v[i]);
        imp[i] = f4(q.mass > PINNED ? v3(0) : P.gravity*(-h*q.mass*c.payout));     // the solver starts from the speeds that were: in a sheet at rest nothing is left to do
        v[i] = f4(now);
        V up = v3(0), f = v3(0); float k[6] = {};
        if (o.foundation) {
            // One column per vertex. The second half is its bonded back.
            if (i < n/2) {
                V axis = o.anchor[i]-o.anchor[i+n/2];
                const float w = q.area/len(axis);
                axis = unit(axis);
                k[0] = k[3] = k[5] = w*m.shear;
                add_outer(k, axis, axis, w*(m.firm-m.shear));
                f = sym(k, x[i]-o.anchor[i])*h;
                for (float &a : k) a *= h*(h+m.slow);
            }
            put6(base+2*i, k);
            force[i] = f4(f);
            continue;
        }
        if (m.core < 0) {
            put6(base+2*i, k);
            force[i] = f4(brick_force<true>(o, H.of(o.frame, o.nb), i, H.of(o.local, o.stride()*o.nb), nullptr, h));
            continue;
        }
        for (int j = o.tri_first[i]; j < o.tri_first[i+1]; j++) {
            const int z = o.tri_of[j]&3; const STri t = unwound(o.tri[o.tri_of[j]>>2],c.payout); const STriNow &y = tn[o.tri_of[j]>>2];
            const Stuff &m = o.stuff[t.stuff];           // of the triangle, as in pull_of: with the node's own the two do not cancel where two cloths meet, and the sheet sticks to empty space
            const float hh = h*h, hs = hh*(1+m.stuck)+h*m.slow;       // as if no thread slipped in this substep: at worst it holds a little too well for a moment
            const float a = z == 0 ? -(t.inv[0]+t.inv[2]) : t.inv[2*z-2], b = z == 0 ? -(t.inv[1]+t.inv[3]) : t.inv[2*z-1];
            V U = y.u, Y = y.v;
            float aa = a, bb = b, cc = 0, dd = 0;
            if (m.press == -1) strip_basis(U, Y, aa, bb, cc, dd);
            const V g0 = U*aa, g1 = Y*bb, g2 = U*bb+Y*aa; const float A = t.area*hs;
            add_outer(k, g0, g0, A*m.along); add_outer(k, g1, g1, A*m.across); add_outer(k, g0, g1, 2*A*m.both);
            if (m.press == -3 && !m.stuck) {
                const V g = shear_corner(o, tn, o.tri_of[j]>>2, z);
                add_outer(k, g, g, A*y.shear*(z == 1 ? .5f : .25f));
            } else add_outer(k, g2, g2, A*y.shear);
            const float d = t.area*hh*(a*a*y.s[0]+2*a*b*y.s[1]+b*b*y.s[2]);
            k[0] += d; k[3] += d; k[5] += d;
            up += cross(y.u, y.v)*t.area; f += y.bu*a+y.bv*b;
        }
        if (o.npatch) { put6(H.of(o.pload, 4*n)+2*(n+i), k); if (o.pof[i] >= 0) for (float &y : k) y = 0; }            // see `pulled`
        normal[i] = unit(up);
        add_outer(k, normal[i], normal[i], .5f*m.air*q.area*fabsf(dot(now, normal[i]))*h);        // the air, across the sheet only
        if (o.nwall && o.seat[2*i] >= 0) for (float &y : k) y = 0;                              // see `pulled`
        put6(base+2*i, k);
        force[i] = f4(f);
        // How it is pulled along when a neighbour moves.
        for (int j = o.near_first[i]; j < o.near_first[i+1]; j++) {
            V r0 = v3(0), r1 = v3(0), r2 = v3(0);
            for (int l : o.near[j].tri) if (l != -1) {
                int f = l < 0 ? (-2-l)>>4 : l>>4, z = l < 0 ? 1 : l>>2&3, w = l < 0 ? 1 : l&3;
                const STri t = unwound(o.tri[f],c.payout); V r[3] = {};
                if (m.press == -3 && !m.stuck) {
                    STriNow y = tn[f]; y.shear = 0;
                    if (l >= 0) pull_of(t, y, m, z, w, h, r);
                    const V u = shear_corner(o, tn, f, z);
                    const V v = shear_corner(o, tn, l < 0 ? opposite_triangle(o, f) : f, w)*
                        ((h*h*(1+m.stuck)+h*m.slow)*t.area*tn[f].shear*(z == 1 || w == 1 ? .5f : .25f));
                    r[0] += v*u.x; r[1] += v*u.y; r[2] += v*u.z;
                } else pull_of(t, tn[f], o.stuff[t.stuff], z, w, h, r);
                r0 += r[0]; r1 += r[1]; r2 += r[2];
            }
            float4 *to = block+96*(o.slice[i/32]+j-o.near_first[i])+i%32;
            to[0] = f4(r0, r1.x); to[32] = make_float4(r1.y, r1.z, r2.x, r2.y); to[64] = make_float4(r2.z, __int_as_float(o.near[j].node), 0, 0);
        }
    }
    meet();
    if (P.reel) reel_prepare(s,c,H,e,P,h);
}

// ---- Solving: m dv = what the forces at the end of the substep do, linearised; conjugate gradients, one 3x3 block per node as preconditioner. The contacts are looked at again in every round of the substep.
template<class T> D V apart(const SRow &r, const T *p) { V u = v3(0); for (int j = 0; j < 3; j++) { if (r.a[j] >= 0) u += v3(p[r.a[j]])*r.wa[j]; if (r.b[j] >= 0) u -= v3(p[r.b[j]])*r.wb[j]; } return u; }
template<class T> D V apart(const Face &r, const T *p) { V u = v3(0); for (int j = 0; j < 3; j++) { if (r.a[j] >= 0) u += v3(p[r.a[j]])*r.wa[j]; if (r.b[j] >= 0) u -= v3(p[r.b[j]])*r.wb[j]; } return u; }
// Active contacts in the product have a packed normal, tangent and
// interpolation weights. Their other side sees the same relative velocity.
D V touch(const V *look, const Twist *speed, const float4 *y, int rows, const SRow *row, V radial) {
    const float4 p = y[0], q = y[rows], r = y[2*rows], z = y[3*rows];
    const int k0 = __float_as_int(z.x), k1 = __float_as_int(z.y), k2 = __float_as_int(z.z);
    const int a[3] = {short(k0), k0>>16, short(k1)}, b[3] = {k1>>16, short(k2), k2>>16};
    const float wa[3] = {q.y, q.z, q.w}, wb[3] = {r.x, r.y, r.z};
    V u = v3(0); const V n = v3(p);
    #pragma unroll
    for (int j = 0; j < 3; j++) { if (a[j] >= 0) u += look[a[j]]*wa[j]; if (b[j] >= 0) u -= look[b[j]]*wb[j]; }
    const int body = short(__float_as_int(z.w));
    if (body > 0) u -= point_delta(speed[body], row[__float_as_int(r.w)].arm);
    return n*(p.w*dot(u, n))+u*q.x-radial*dot(u, radial);
}
// The contacts a node has a part in, `count` of them, are fetched four at a time. The lists of a slice of 32 nodes begin at `list`; first the first of each node, then the second of those that have one, and so on.
D V pushed(const SHard *list, const float4 *felt, int count, V f) {
    const unsigned before = (1u<<(threadIdx.x&31))-1;
    for (int k = 0;; k += 4) {
        SHard y[4]; float4 z[4]; unsigned any = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const unsigned who = __ballot_sync(0xffffffff, k+j < count);
            if (!j) any = who;
            if (k+j < count) y[j] = list[__popc(who&before)];
            list += __popc(who);
        }
        if (!any) return f;
        #pragma unroll
        for (int j = 0; j < 4; j++) if (k+j < count) z[j] = felt[y[j].at];
        #pragma unroll
        for (int j = 0; j < 4; j++) if (k+j < count) f += v3(z[j])*y[j].w;
    }
}
// What the hinges do against speeds in c.look, and with FIRST against how they are bent already.
template<bool FIRST>
D void bend(SoftShared &c, const SoftHere &H, float h) {
    const Soft &o = H.o; SHingeNow *hn = H.of(o.h, o.nhinge); const V *p = o.work ? H.of(o.work,o.n) : c.look;
    // Store the angle increments after the active portion of the search
    // direction when they fit.
    float *angle = !o.nb && o.nhinge <= 3*(MAX_SOFT-o.n) ? reinterpret_cast<float *>(c.look+o.n) : nullptr;
    for (int i = threadIdx.x; i < o.nhinge; i += THREADS) {
        const SHinge &g = o.hinge[i]; SHingeNow &y = hn[i];
        (angle ? angle[i] : y.t) = answers(o.stuff[g.stuff], h)*(dot(y.g[0], p[g.v[0]])+dot(y.g[1], p[g.v[1]])+dot(y.g[2], p[g.v[2]])+dot(y.g[3], p[g.v[3]]))+(FIRST ? h*y.bent : 0);
    }
    meet();
    for (int i = threadIdx.x; i < o.nhinge; i += THREADS) {
        const SHinge &g = o.hinge[i]; float m = g.k*(angle ? angle[i] : hn[i].t)+(FIRST ? h*hn[i].rub : 0);
        for (int j = 0; j < 4; j++) if (g.near[j] >= 0) m += g.by[j]*(angle ? angle[g.near[j]] : hn[g.near[j]].t);
        hn[i].m = m;
    }
    meet();
}
D V hinged(const Soft &o, const SHingeNow *hn, int i) {
    V f = v3(0);
    #pragma unroll 4
    for (int j = o.hinge_first[i]; j < o.hinge_first[i+1]; j++) { const SHingeNow &y = hn[o.hinge_of[j]>>2]; f += y.g[o.hinge_of[j]&3]*y.m; }
    return f;
}
// What the 32 threads that walk together need lies side by side: node after node of a slice of 32, then their next neighbours. Four are fetched at once: a round waits for the memory more than it reckons.
D V pulled(const Soft &o, const V *look, const float4 *block, int i) {             // by the stretched net around a node
    V f = v3(0);
    if (o.nb && o.bf[i] < o.bf[i+1]) return f;
    const bool wall = (o.nwall && o.seat[2*i] >= 0) || (o.npatch && o.pof[i] >= 0);       // a wall, or paper, is so stiff that only differences of speeds may be used: rounding would brake it as a whole
    const V own = wall ? look[i] : v3(0);
    const int from = o.slice[i/32], m = o.slice[i/32+1]-from;
    const float4 *at = block+96*from+i%32;
    for (int j = 0; j < m; j += 4) {
        float4 a[4], b[4], d[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) if (j+k < m) { const float4 *z = at+96*(j+k); a[k] = z[0]; b[k] = z[32]; d[k] = z[64]; }
        #pragma unroll
        for (int k = 0; k < 4; k++) if (j+k < m) {
            const V p = look[__float_as_int(d[k].y)]-own;
            f += v3(a[k].x*p.x+a[k].y*p.y+a[k].z*p.z, a[k].w*p.x+b[k].x*p.y+b[k].y*p.z, b[k].z*p.x+b[k].w*p.y+d[k].x*p.z);
        }
    }
    return f;
}

#include "schur.h"

// ---- Per-substep CCD velocity filter (VF + EE over [0, h] + 10 um proximity guard + Union-Find rigid impact zones, covering all vertex-disjoint pairs including kin)
struct CcdHit { int idx[4]; float w[4]; V n; float gap; unsigned key0, key1; };
constexpr float CCD_EPS = 1e-5f, CCD_PAD = 2e-5f;        // 10 um safety cushion, 20 um AABB test pad
// cell_hash is defined above with cell_of.
D int cell_hash_unused() { return 0; }
D D3 ccd_sub(V a, V b) { return {double(a.x)-double(b.x), double(a.y)-double(b.y), double(a.z)-double(b.z)}; }
D D3 ccd_cross(D3 a, D3 b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
D double ccd_dot(D3 a, D3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
D int ccd_roots(double c0, double c1, double c2, double c3, double *out) {
    auto eval = [&](double t) { return ((c3*t+c2)*t+c1)*t+c0; };
    double br[4] = {0.0, 1.0, 1.0, 1.0};
    int nb = 1;
    if (fabs(c3) > 1e-30) {
        const double a = 3*c3, b = 2*c2, disc = b*b-4*a*c1;
        if (disc > 0) {
            const double s = sqrt(disc);
            double r1 = (-b-s)/(2*a), r2 = (-b+s)/(2*a);
            if (r1 > r2) { double tmp = r1; r1 = r2; r2 = tmp; }
            if (r1 > 0 && r1 < 1) br[nb++] = r1;
            if (r2 > 0 && r2 < 1 && r2 > br[nb-1]) br[nb++] = r2;
        }
    } else if (fabs(c2) > 1e-30) {
        const double r = -c1/(2*c2);
        if (r > 0 && r < 1) br[nb++] = r;
    }
    br[nb++] = 1.0;
    int nr = 0;
    for (int i = 0; i < nb-1; i++) {
        double lo = br[i], hi = br[i+1], flo = eval(lo), fhi = eval(hi);
        if (fabs(flo) <= 1e-24) { if (!nr || lo > out[nr-1]+1e-9) out[nr++] = lo; continue; }
        if ((flo > 0) == (fhi > 0)) {
            if (fabs(fhi) <= 1e-24 && i == nb-2) out[nr++] = hi;
            continue;
        }
        for (int k = 0; k < 24; k++) {
            const double mid = .5*(lo+hi), fmid = eval(mid);
            if ((flo > 0) == (fmid > 0)) { lo = mid; flo = fmid; } else { hi = mid; fhi = fmid; }
        }
        const double r = .5*(lo+hi);
        if (!nr || r > out[nr-1]+1e-9) out[nr++] = r;
    }
    return nr;
}
D float ccd_seg(V a0, V a1, V b0, V b1, float &u, float &w) {
    const V d1 = a1-a0, d2 = b1-b0, r = a0-b0;
    const float a = len2(d1), e = len2(d2), f = dot(d2, r);
    if (a <= 1e-16f && e <= 1e-16f) { u = w = 0; return len2(r); }
    if (a <= 1e-16f) { u = 0; w = fminf(fmaxf(f/e, 0.f), 1.f); }
    else {
        const float c = dot(d1, r);
        if (e <= 1e-16f) { w = 0; u = fminf(fmaxf(-c/a, 0.f), 1.f); }
        else {
            const float b = dot(d1, d2), den = a*e-b*b;
            u = den > 1e-16f*a*e ? fminf(fmaxf((b*f-c*e)/den, 0.f), 1.f) : 0.f;
            w = (b*u+f)/e;
            if (w < 0.f) { w = 0.f; u = fminf(fmaxf(-c/a, 0.f), 1.f); }
            else if (w > 1.f) { w = 1.f; u = fminf(fmaxf((b-c)/a, 0.f), 1.f); }
        }
    }
    return len2((a0+d1*u)-(b0+d2*w));
}
D float ccd_box_gap(V a0, V a1, V b0, V b1) {
    return fmaxf(fmaxf(fmaxf(a0.x-b1.x, b0.x-a1.x), fmaxf(a0.y-b1.y, b0.y-a1.y)), fmaxf(a0.z-b1.z, b0.z-a1.z));
}
D V ccd_min(V a, V b) { return v3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
D V ccd_max(V a, V b) { return v3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
D bool ccd_vf(int p, int a, int b, int c, const V *x0, const V *dp, CcdHit &hit) {
    const V p0 = x0[p], a0 = x0[a], b0 = x0[b], c0 = x0[c];
    const V d_p = dp[p], d_a = dp[a], d_b = dp[b], d_c = dp[c];
    const D3 u0 = ccd_sub(p0, a0), du = ccd_sub(d_p, d_a), v0 = ccd_sub(b0, a0), dv = ccd_sub(d_b, d_a), w0 = ccd_sub(c0, a0), dw = ccd_sub(d_c, d_a);
    const D3 vw0 = ccd_cross(v0, w0), dv_w0 = ccd_cross(dv, w0), v0_dw = ccd_cross(v0, dw), dvw = ccd_cross(dv, dw);
    const D3 mix = {dv_w0.x+v0_dw.x, dv_w0.y+v0_dw.y, dv_w0.z+v0_dw.z};
    const double k0 = ccd_dot(u0, vw0);
    double roots[3];
    const int nr = ccd_roots(k0, ccd_dot(du, vw0)+ccd_dot(u0, mix), ccd_dot(du, mix)+ccd_dot(u0, dvw), ccd_dot(du, dvw), roots);
    for (int r = 0; r < nr; r++) {
        const float t = float(roots[r]);
        const V pt = p0+d_p*t, at = a0+d_a*t, bt = b0+d_b*t, ct = c0+d_c*t;
        V qt; float wb[3];
        nearest(at, bt-at, ct-at, pt, qt, wb);
        if (len2(pt-qt) > 4e-10f) continue;
        const V nt = cross(bt-at, ct-at); const float n2 = len2(nt);
        if (n2 < 1e-18f) continue;
        V n = nt*rsqrtf(n2);
        const V vrel = d_p-(d_a*wb[0]+d_b*wb[1]+d_c*wb[2]);
        if (k0 < -1e-22) n = -n;
        else if (k0 <= 1e-22 && dot(vrel, n) > 0) n = -n;
        const float vn = dot(vrel, n);
        if (vn >= -1e-9f) continue;
        hit.idx[0] = p; hit.idx[1] = a; hit.idx[2] = b; hit.idx[3] = c;
        hit.w[0] = 1.f; hit.w[1] = -wb[0]; hit.w[2] = -wb[1]; hit.w[3] = -wb[2];
        hit.n = n; hit.gap = fmaxf(-t*vn, 0.f);
        hit.key0 = (unsigned(p)<<12)|unsigned(a);
        hit.key1 = (unsigned(b)<<12)|unsigned(c);
        return true;
    }
    // 10 um proximity guard at t = 1: prevents squeezing down to float-noise distance
    const V p1 = p0+d_p, a1 = a0+d_a, b1 = b0+d_b, c1 = c0+d_c;
    V q1; float wb1[3];
    nearest(a1, b1-a1, c1-a1, p1, q1, wb1);
    if (len2(p1-q1) < CCD_EPS*CCD_EPS) {
        V q0; float wb0[3];
        nearest(a0, b0-a0, c0-a0, p0, q0, wb0);
        const V d0 = p0-q0; const float g0 = len(d0);
        const V vrel = d_p-(d_a*wb0[0]+d_b*wb0[1]+d_c*wb0[2]);
        V n;
        if (g0 > 1e-9f) n = d0*(1.f/g0);
        else {
            const V n0 = cross(b0-a0, c0-a0); const float n2 = len2(n0);
            if (n2 < 1e-18f) return false;
            n = n0*rsqrtf(n2);
            if (dot(vrel, n) > 0) n = -n;
        }
        const float vn = dot(vrel, n);
        if (vn < -1e-9f && g0+vn < CCD_EPS) {
            hit.idx[0] = p; hit.idx[1] = a; hit.idx[2] = b; hit.idx[3] = c;
            hit.w[0] = 1.f; hit.w[1] = -wb0[0]; hit.w[2] = -wb0[1]; hit.w[3] = -wb0[2];
            hit.n = n; hit.gap = g0;
            hit.key0 = (unsigned(p)<<12)|unsigned(a);
            hit.key1 = (unsigned(b)<<12)|unsigned(c);
            return true;
        }
    }
    return false;
}
D bool ccd_ee(int p0i, int p1i, int q0i, int q1i, const V *x0, const V *dp, CcdHit &hit) {
    const V p0 = x0[p0i], p1 = x0[p1i], q0 = x0[q0i], q1 = x0[q1i];
    const V dp0 = dp[p0i], dp1 = dp[p1i], dq0 = dp[q0i], dq1 = dp[q1i];
    const D3 u0 = ccd_sub(p1, p0), du = ccd_sub(dp1, dp0), v0 = ccd_sub(q0, p0), dv = ccd_sub(dq0, dp0), w0 = ccd_sub(q1, p0), dw = ccd_sub(dq1, dp0);
    const D3 vw0 = ccd_cross(v0, w0), dv_w0 = ccd_cross(dv, w0), v0_dw = ccd_cross(v0, dw), dvw = ccd_cross(dv, dw);
    const D3 mix = {dv_w0.x+v0_dw.x, dv_w0.y+v0_dw.y, dv_w0.z+v0_dw.z};
    const double k0 = ccd_dot(u0, vw0);
    double roots[3];
    const int nr = ccd_roots(k0, ccd_dot(du, vw0)+ccd_dot(u0, mix), ccd_dot(du, mix)+ccd_dot(u0, dvw), ccd_dot(du, dvw), roots);
    for (int r = 0; r < nr; r++) {
        const float t = float(roots[r]);
        const V A0 = p0+dp0*t, A1 = p1+dp1*t, B0 = q0+dq0*t, B1 = q1+dq1*t;
        float u, w;
        if (ccd_seg(A0, A1, B0, B1, u, w) > 4e-10f) continue;
        const V vrel = (dp0*(1-u)+dp1*u)-(dq0*(1-w)+dq1*w);
        V n = cross(A1-A0, B1-B0);
        if (len2(n) > 1e-16f) n = unit(n);
        else if (len2(vrel) > 1e-16f) n = -unit(vrel);
        else continue;
        if (dot(vrel, n) > 0) n = -n;
        const float vn = dot(vrel, n);
        if (vn >= -1e-9f) continue;
        hit.idx[0] = p0i; hit.idx[1] = p1i; hit.idx[2] = q0i; hit.idx[3] = q1i;
        hit.w[0] = 1-u; hit.w[1] = u; hit.w[2] = -(1-w); hit.w[3] = -w;
        hit.n = n; hit.gap = fmaxf(-t*vn, 0.f);
        hit.key0 = (1u<<31)|(unsigned(p0i)<<12)|unsigned(p1i);
        hit.key1 = (unsigned(q0i)<<12)|unsigned(q1i);
        return true;
    }
    // 10 um proximity guard at t = 1
    float u1, w1;
    if (ccd_seg(p0+dp0, p1+dp1, q0+dq0, q1+dq1, u1, w1) < CCD_EPS*CCD_EPS) {
        float u0s, w0s;
        const float d02 = ccd_seg(p0, p1, q0, q1, u0s, w0s);
        const V d0 = (p0*(1-u0s)+p1*u0s)-(q0*(1-w0s)+q1*w0s);
        const float g0 = sqrtf(d02);
        const V vrel = (dp0*(1-u0s)+dp1*u0s)-(dq0*(1-w0s)+dq1*w0s);
        V n;
        if (g0 > 1e-9f) n = d0*(1.f/g0);
        else {
            const V n0 = cross(p1-p0, q1-q0);
            if (len2(n0) > 1e-16f) n = unit(n0);
            else if (len2(vrel) > 1e-16f) n = -unit(vrel);
            else return false;
            if (dot(vrel, n) > 0) n = -n;
        }
        const float vn = dot(vrel, n);
        if (vn < -1e-9f && g0+vn < CCD_EPS) {
            hit.idx[0] = p0i; hit.idx[1] = p1i; hit.idx[2] = q0i; hit.idx[3] = q1i;
            hit.w[0] = 1-u0s; hit.w[1] = u0s; hit.w[2] = -(1-w0s); hit.w[3] = -w0s;
            hit.n = n; hit.gap = g0;
            hit.key0 = (1u<<31)|(unsigned(p0i)<<12)|unsigned(p1i);
            hit.key1 = (unsigned(q0i)<<12)|unsigned(q1i);
            return true;
        }
    }
    return false;
}
__device__ __noinline__ void soft_ccd(SoftShared &c, const SoftHere &H, SEnv &E, const D3 *x, float4 *v, float h) {
    const Soft &o = H.o;
    if (!o.ccd_cap) return;
    const int tid = threadIdx.x, n = o.n;
    // Galilean-invariant relative motion over [0, h]
    float mean[3] = {0, 0, 0};
    for (int i = tid; i < n; i += THREADS) { mean[0] += v[i].x; mean[1] += v[i].y; mean[2] += v[i].z; }
    add_up(c, mean, 3);
    const V vmean = v3(mean[0], mean[1], mean[2])*(1.f/n);
    const D3 org = x[0];
    V *x0 = reinterpret_cast<V *>(H.of(o.r, n)), *dp = reinterpret_cast<V *>(H.of(o.q, n));
    ONCE c.fast = 0;
    meet();
    float vmax = 0;
    for (int i = tid; i < n; i += THREADS) {
        const V dv = v3(v[i])-vmean;
        dp[i] = dv*h;
        x0[i] = v3(float(x[i].x-org.x), float(x[i].y-org.y), float(x[i].z-org.z));
        vmax = fmaxf(vmax, len(dv));
    }
    atomicMax(&c.fast, int(fminf(vmax, 100.f)*1e6f));
    meet();
    const float init_move = (c.fast*1e-6f)*h;
    if (init_move < 1e-6f) return;                       // sheet at rest or translating rigidly
    int4 *pairs_buf = H.of(o.ccd_pairs, o.ccd_cap);
    int4 *pairs = pairs_buf+1;
    const int cap = o.ccd_cap-1;
    const int4 hdr = pairs_buf[0];
    meet();
    float margin = __int_as_float(hdr.y)-2.f*init_move;
    int npairs = hdr.x;
    const SSpotNow *seen = H.of(o.seen, o.nspot);
    // Persistent broad-phase VF/EE pair cache: rebuilt only when margin <= 0 (typically once every 15-40 substeps)
    if (margin <= 0.f || hdr.z != 0) {
        constexpr float BROAD = .004f;                   // 4 mm Verlet pair-cache horizon
        const float tri_r = 1.25f*o.wide;
        int *cell = c.cell, *listed = H.of(o.listed, o.ntri);
        float4 *tlo = H.of(o.face, 5*o.rows), *thi = tlo+o.ntri;
        auto mid = [&](const STri &t) { return (x0[t.v[0]]+x0[t.v[1]]+x0[t.v[2]])*(1/3.f); };
        float bmargin = fmaxf(BROAD, 2.f*init_move+.001f);
        bool any_cut = false;
        for (int attempt = 0; attempt < 2; attempt++) {
            const float csize = fmaxf(1.6f*tri_r+2.f*init_move+bmargin, .025f), per = 1.f/csize;
            const float pad = tri_r+init_move+bmargin;
            for (int i = tid; i <= CELLS; i += THREADS) cell[i] = 0;
            meet();
            for (int f = tid; f < o.ntri; f += THREADS) atomicAdd(cell+cell_of(mid(o.tri[f])*per), 1);
            meet();
            starts(c, cell, CELLS+1);
            for (int f = tid; f < o.ntri; f += THREADS) {
                const int k = atomicAdd(cell+cell_of(mid(o.tri[f])*per), 1);
                listed[k] = f;
            }
            meet();
            for (int k = tid; k < o.ntri; k += THREADS) {
                const STri &t = o.tri[listed[k]];
                const int a = t.v[0], b = t.v[1], cc = t.v[2];
                tlo[k] = f4(ccd_min(ccd_min(ccd_min(x0[a], x0[a]+dp[a]), ccd_min(x0[b], x0[b]+dp[b])), ccd_min(x0[cc], x0[cc]+dp[cc])));
                thi[k] = f4(ccd_max(ccd_max(ccd_max(x0[a], x0[a]+dp[a]), ccd_max(x0[b], x0[b]+dp[b])), ccd_max(x0[cc], x0[cc]+dp[cc])));
            }
            ONCE c.near = 0;
            meet();
            // Collect VF pairs within bmargin
            for (int i = tid; i < n; i += THREADS) {
                int skip_f = -1;
                if (seen[i].cut >= n) {
                    any_cut = true;
                    const int sc = seen[seen[i].cut].cut;
                    if (sc < 0) continue;
                    skip_f = sc-1;
                }
                const V p0 = x0[i], d_p = dp[i];
                if (!(len2(p0) < 1e10f && len2(d_p) < 1e4f)) continue;
                const V plo = ccd_min(p0, p0+d_p), phi = ccd_max(p0, p0+d_p);
                const int x0c = int(floorf((plo.x-pad)*per)), x1c = int(floorf((phi.x+pad)*per));
                const int y0c = int(floorf((plo.y-pad)*per)), y1c = int(floorf((phi.y+pad)*per));
                const int z0c = int(floorf((plo.z-pad)*per)), z1c = int(floorf((phi.z+pad)*per));
                if (x1c-x0c > 8 || y1c-y0c > 8 || z1c-z0c > 8) continue;
                for (int iz = z0c; iz <= z1c; iz++) for (int iy = y0c; iy <= y1c; iy++) for (int ix = x0c; ix <= x1c; ix++) {
                    const int q = cell_hash(ix, iy, iz);
                    for (int k = q ? cell[q-1] : 0, end = cell[q]; k < end; k++) {
                        if (ccd_box_gap(plo, phi, v3(tlo[k]), v3(thi[k])) > bmargin) continue;
                        const int f = listed[k];
                        if (f == skip_f) continue;
                        const STri &t = o.tri[f];
                        if (t.v[0] == i || t.v[1] == i || t.v[2] == i) continue;
                        const int slot = atomicAdd(&c.near, 1);
                        if (slot < cap) pairs[slot] = make_int4(i, t.v[0], t.v[1], ~t.v[2]);
                    }
                }
            }
            // Collect EE pairs within bmargin (each interior edge visited once, canonical p < q)
            for (int i = n+tid; i < o.nspot; i += THREADS) {
                const int sc = seen[i].cut;
                if (sc != 0) any_cut = true;
                if (sc < 0) continue;
                const int skip_f = sc > 0 ? sc-1 : -1;
                const SSpot &sq = o.spot[i];
                if (sq.v[1] < 0) continue;
                const int p0i = min(sq.v[0], sq.v[1]), p1i = max(sq.v[0], sq.v[1]);
                const V p0 = x0[p0i], p1 = x0[p1i], dp0 = dp[p0i], dp1 = dp[p1i];
                if (!(len2(p0) < 1e10f && len2(p1) < 1e10f && len2(dp0) < 1e4f && len2(dp1) < 1e4f)) continue;
                const V plo = ccd_min(ccd_min(p0, p0+dp0), ccd_min(p1, p1+dp1)), phi = ccd_max(ccd_max(p0, p0+dp0), ccd_max(p1, p1+dp1));
                const int x0c = int(floorf((plo.x-pad)*per)), x1c = int(floorf((phi.x+pad)*per));
                const int y0c = int(floorf((plo.y-pad)*per)), y1c = int(floorf((phi.y+pad)*per));
                const int z0c = int(floorf((plo.z-pad)*per)), z1c = int(floorf((phi.z+pad)*per));
                if (x1c-x0c > 8 || y1c-y0c > 8 || z1c-z0c > 8) continue;
                for (int iz = z0c; iz <= z1c; iz++) for (int iy = y0c; iy <= y1c; iy++) for (int ix = x0c; ix <= x1c; ix++) {
                    const int q = cell_hash(ix, iy, iz);
                    for (int k = q ? cell[q-1] : 0, end = cell[q]; k < end; k++) {
                        if (ccd_box_gap(plo, phi, v3(tlo[k]), v3(thi[k])) > bmargin) continue;
                        const int f = listed[k];
                        if (f == skip_f) continue;
                        const STri &t = o.tri[f];
                        for (int e = 0; e < 3; e++) {
                            const int a = t.v[e], b = t.v[e == 2 ? 0 : e+1];
                            if (skip_f < 0 && t.hinge[e] >= 0 && a > b) continue;
                            if (a == p0i || a == p1i || b == p0i || b == p1i) continue;
                            const int q0i = min(a, b), q1i = max(a, b);
                            if (p0i > q0i || (p0i == q0i && p1i >= q1i)) continue;
                            const V q0 = x0[q0i], q1 = x0[q1i], dq0 = dp[q0i], dq1 = dp[q1i];
                            const V qlo = ccd_min(ccd_min(q0, q0+dq0), ccd_min(q1, q1+dq1)), qhi = ccd_max(ccd_max(q0, q0+dq0), ccd_max(q1, q1+dq1));
                            if (ccd_box_gap(plo, phi, qlo, qhi) > bmargin) continue;
                            const int slot = atomicAdd(&c.near, 1);
                            if (slot < cap) pairs[slot] = make_int4(p0i, p1i, q0i, q1i);
                        }
                    }
                }
            }
            meet();
            if (c.near <= cap || attempt == 1) {
                npairs = min(c.near, cap);
                margin = (attempt == 0 && c.near <= cap) ? fmaxf(bmargin-2.f*init_move, 0.f) : 0.f;
                break;
            }
            // Cache overflowed at 4 mm: retry once with tight single-substep margin
            bmargin = 2.f*init_move+2e-4f;
        }
        const bool had_cut = meet_or(any_cut);
        ONCE { pairs_buf[0] = make_int4(npairs, __float_as_int(had_cut ? 0.f : margin), int(had_cut), 0); }
        meet();
    } else {
        ONCE { pairs_buf[0].y = __float_as_int(margin); }
        meet();
    }
    if (!npairs) return;
    // Ultra-fast flat coalesced narrow phase over cached VF/EE pairs (with Union-Find rigid impact zones)
    CcdHit *hits = reinterpret_cast<CcdHit *>(H.of(o.raw, o.nspot*SPOT_ROWS+NEAR_CORNERS));
    const int max_ccd = min(2048, int((size_t(o.nspot*SPOT_ROWS+NEAR_CORNERS)*sizeof(SRow))/sizeof(CcdHit)));
    int *uf = H.of(o.fill, n), *dirty = H.of(o.busy, n);
    float4 *zone_v = H.of(o.force, n);
    for (int i = tid; i < n; i += THREADS) dirty[i] = 0;
    constexpr int IMP_PASS = 8, MAX_PASS = 24;
    float move_max = init_move;
    bool any_hit = false;
    meet();
    for (int pass = 0; pass < MAX_PASS; pass++) {
        float pass_vmax = 0;
        if (pass > 0) {
            for (int i = tid; i < n; i += THREADS) {
                const V dv = v3(v[i])-vmean;
                dp[i] = dv*h;
                pass_vmax = fmaxf(pass_vmax, len(dv));
            }
        }
        ONCE { c.near = 0; if (pass > 0) c.fast = 0; }
        meet();
        if (pass > 0) {
            atomicMax(&c.fast, int(fminf(pass_vmax, 100.f)*1e6f));
            meet();
            move_max = fmaxf(move_max, (c.fast*1e-6f)*h);
        }
        for (int idx = tid; idx < npairs; idx += THREADS) {
            const int4 pr = pairs[idx];
            const bool is_vf = pr.w < 0;
            const int i0 = pr.x, i1 = pr.y, i2 = pr.z, i3 = is_vf ? ~pr.w : pr.w;
            if (pass > 0 && dirty[i0] != pass && dirty[i1] != pass && dirty[i2] != pass && dirty[i3] != pass) continue;
            const V x_0 = x0[i0], d_0 = dp[i0], x_1 = x0[i1], d_1 = dp[i1];
            const V x_2 = x0[i2], d_2 = dp[i2], x_3 = x0[i3], d_3 = dp[i3];
            V alo, ahi, blo, bhi;
            if (is_vf) {
                alo = ccd_min(x_0, x_0+d_0); ahi = ccd_max(x_0, x_0+d_0);
                blo = ccd_min(ccd_min(ccd_min(x_1, x_1+d_1), ccd_min(x_2, x_2+d_2)), ccd_min(x_3, x_3+d_3));
                bhi = ccd_max(ccd_max(ccd_max(x_1, x_1+d_1), ccd_max(x_2, x_2+d_2)), ccd_max(x_3, x_3+d_3));
            } else {
                alo = ccd_min(ccd_min(x_0, x_0+d_0), ccd_min(x_1, x_1+d_1));
                ahi = ccd_max(ccd_max(x_0, x_0+d_0), ccd_max(x_1, x_1+d_1));
                blo = ccd_min(ccd_min(x_2, x_2+d_2), ccd_min(x_3, x_3+d_3));
                bhi = ccd_max(ccd_max(x_2, x_2+d_2), ccd_max(x_3, x_3+d_3));
            }
            if (ccd_box_gap(alo, ahi, blo, bhi) > CCD_PAD) continue;
            CcdHit hit;
            if (is_vf ? ccd_vf(i0, i1, i2, i3, x0, dp, hit) : ccd_ee(i0, i1, i2, i3, x0, dp, hit)) {
                const int slot = atomicAdd(&c.near, 1);
                if (slot < max_ccd) hits[slot] = hit;
            }
        }
        meet();
        const int nhit = min(c.near, max_ccd);
        if (!nhit) break;
        ONCE {
            // Deterministic Shell sort by (key0, key1)
            for (int gap = nhit>>1; gap > 0; gap >>= 1) for (int i = gap; i < nhit; i++) {
                const CcdHit cur = hits[i]; int j = i;
                for (; j >= gap && (hits[j-gap].key0 > cur.key0 || (hits[j-gap].key0 == cur.key0 && hits[j-gap].key1 > cur.key1)); j -= gap) hits[j] = hits[j-gap];
                hits[j] = cur;
            }
            bool changed = false;
            if (pass < IMP_PASS) {
                for (int k = 0; k < nhit; k++) {
                    if (k && hits[k].key0 == hits[k-1].key0 && hits[k].key1 == hits[k-1].key1) continue;
                    const CcdHit &z = hits[k];
                    V vr = v3(0);
                    for (int j = 0; j < 4; j++) vr += v3(v[z.idx[j]])*z.w[j];
                    const float vn = dot(vr, z.n);
                    const float target = z.gap > CCD_EPS ? -.5f*(z.gap-CCD_EPS)/h : (CCD_EPS-z.gap)/h;
                    if (vn >= target) continue;
                    float im[4], denom = 0;
                    for (int j = 0; j < 4; j++) {
                        const int id = z.idx[j];
                        im[j] = (o.node[id].mass > PINNED || (o.parent && o.parent[id] > 0)) ? 0.f : 1.f/o.node[id].mass;
                        denom += z.w[j]*z.w[j]*im[j];
                    }
                    if (denom <= 1e-16f) continue;
                    const float imp_n = (target-vn)/denom;
                    for (int j = 0; j < 4; j++) if (im[j] > 0) {
                        const int id = z.idx[j];
                        v[id] = f4(v3(v[id])+z.n*(im[j]*z.w[j]*imp_n));
                        dirty[id] = pass+1;
                    }
                    changed = true;
                }
            } else {
                // Connected-component Union-Find rigid impact zones (zero relative velocity inside each colliding component)
                if (pass == IMP_PASS) for (int i = 0; i < n; i++) uf[i] = -1;
                auto uf_find = [&](int a) {
                    int r = a;
                    while (uf[r] != r) r = uf[r];
                    while (uf[a] != r) { const int nxt = uf[a]; uf[a] = r; a = nxt; }
                    return r;
                };
                for (int k = 0; k < nhit; k++) {
                    if (k && hits[k].key0 == hits[k-1].key0 && hits[k].key1 == hits[k-1].key1) continue;
                    const CcdHit &z = hits[k];
                    for (int j = 0; j < 4; j++) if (uf[z.idx[j]] < 0) uf[z.idx[j]] = z.idx[j];
                    int r0 = uf_find(z.idx[0]);
                    for (int j = 1; j < 4; j++) {
                        const int rj = uf_find(z.idx[j]);
                        if (rj != r0) { if (r0 < rj) uf[rj] = r0; else { uf[r0] = rj; r0 = rj; } }
                    }
                }
                for (int i = 0; i < n; i++) if (uf[i] >= 0) zone_v[i] = make_float4(0, 0, 0, 0);
                for (int i = 0; i < n; i++) if (uf[i] >= 0) {
                    const int r = uf_find(i);
                    const bool pin = o.node[i].mass > PINNED || (o.parent && o.parent[i] > 0);
                    if (pin) {
                        if (zone_v[r].w >= 0.f) zone_v[r] = make_float4(v[i].x, v[i].y, v[i].z, -1.f);
                        else { zone_v[r].x += v[i].x; zone_v[r].y += v[i].y; zone_v[r].z += v[i].z; zone_v[r].w -= 1.f; }
                    } else if (zone_v[r].w >= 0.f) {
                        const float m = o.node[i].mass;
                        zone_v[r].x += v[i].x*m; zone_v[r].y += v[i].y*m; zone_v[r].z += v[i].z*m; zone_v[r].w += m;
                    }
                }
                for (int i = 0; i < n; i++) if (uf[i] >= 0) {
                    if (o.node[i].mass > PINNED || (o.parent && o.parent[i] > 0)) continue;
                    const int r = uf_find(i);
                    const float denom = fabsf(zone_v[r].w);
                    if (denom > 0.f) {
                        const V vn = v3(zone_v[r].x/denom, zone_v[r].y/denom, zone_v[r].z/denom);
                        if (len2(vn-v3(v[i])) > 1e-16f) { v[i] = f4(vn); dirty[i] = pass+1; }
                    }
                }
                changed = true;
            }
            c.go = changed;
        }
        meet();
        if (!c.go) break;
        any_hit = true;
    }
    if (any_hit) {
        ONCE { pairs_buf[0].y = __float_as_int(fmaxf(__int_as_float(pairs_buf[0].y)-2.f*move_max, 0.f)); c.net_status = 0; }
    }
    meet();
}

// ---- The end of a substep: places, and what friction and folds keep in mind
__device__ __noinline__ void soft_move(Shared &s, SoftShared &c, const Soft &o, int en, EnvView &e, const Params &P, float h) {
    const SoftHere H{o, size_t(en)};
    const int tid = threadIdx.x;
    SEnv &E = H.env(); D3 *x = H.x(); float4 *v = H.v(); SRow *row = H.rows(E.flip); float *rest = H.of(o.rest, o.nhinge); SHingeNow *hn = H.of(o.h, o.nhinge);
    float sum[1] = {0}, deep = 0;
    ONCE c.fast = 0;
    meet();
    for (int i = tid; i < E.nrow; i += THREADS) {
        SRow &r = row[i];
        const Stuff &m = o.stuff[o.node[r.a[0]].stuff];
        V u = apart(r, v); if (r.body > 0) u -= at_v(s, e, r.body, r.arm);
        // The hand advances in float, the nodes in double. Accumulating
        // sub-ulp hand translations in friction would drag the held part
        // several mm during a long pause even with a stationary hand.
        if (r.body > 0 && s.bkind[r.body] == GRIPPER) {
            const int g = s.bhand[r.body];
            const V start = e.dyn[P.hand[g]].x;
            const V travel = (start+s.hv[g]*h)-start;
            u += s.hv[g]-travel/h;
        }
        r.j = meet(m, {r.n, r.side, r.sep+r.give, r.area, r.scale, r.mu}, u, h, r.jn, r.kn, r.kt);
        if (r.mate == BOND) continue;
        r.give = fmaxf(r.give-EASE*h, 0);
        const V t = r.n*dot(r.j, r.n)-r.j;               // how hard it is held sideways: that far it has been drawn
        r.hold = r.jn > 0 ? t/(h*r.area*m.side) : v3(0);
        if (r.body >= 0) r.hold = irot(s.pose[r.body].q, r.hold);
        if (r.body > 0 && s.bkind[r.body] == GRIPPER) sum[0] += r.jn/h;
        deep = fmaxf(deep, fmaxf(m.core, 0.f)-r.sep*r.scale);
    }
    if (o.glue) { meet(); glue_ends(H, row, E.nrow, h); meet(); }
    for (int i = tid; i < o.nhinge; i += THREADS) {
        const SHinge &g = o.hinge[i]; const float most = o.stuff[g.stuff].yield*g.k*g.high/g.width;       // the angle over a triangle that is curved so much
        if (most <= 0) continue;
        float m = g.k*hn[i].bent;
        for (int j = 0; j < 4; j++) if (g.near[j] >= 0) m += g.by[j]*hn[g.near[j]].bent;
        if (fabsf(m) > most) rest[i] += (m-copysignf(most, m))/g.k;
    }
    atomicMax(&c.fast, int(fminf(deep, 1.f)*1e7f));
    add_up(c, sum, 1);
    ONCE { e.diag->v[PINCH] = fmaxf(e.diag->v[PINCH], sum[0]); e.diag->v[CABLE_DEEP] = fminf(e.diag->v[CABLE_DEEP], -c.fast*1e-7f); }
    meet();
    soft_ccd(c, H, E, x, v, h);
    for (int i = tid; i < o.n; i += THREADS) if (!o.nb || o.node[i].mass <= PINNED) x[i] = x[i]+v3(v[i])*h;
}
