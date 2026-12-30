// The part of a tick that moves grains. Included by loose.cu's copy of physics.cu, inside its nameless namespace; called by all CREW threads of a copy together.
#include "loose_tick.h"

constexpr float PULL = .001f;                            // s: damping of a contact: it pushes as it would so much later
constexpr float BLOW = .05f;                             // m/s: slower ones do not bounce
constexpr float STILL = 1e-5f;                          // m: what moves less touches where it did
constexpr float YIELD = .01f;                            // rad: so far it leans before it rolls
constexpr int GROUNDS = 100;                             // of the conjugate gradients, at most, each time

using Some = Loose;
struct LooseShared : Crew {
    int ncand; unsigned moved; uint8_t stir[MAX_GRAIN];
    union { float4 at[MAX_GRAIN]; struct { V pv[MAX_GRAIN], pw[MAX_GRAIN]; }; };                    // for the search: where they are; of the solver: which way it goes
};
struct Here {                                            // this copy's share of everything
    const Loose &o; const size_t en;
    D GEnv &env() const { return o.env[en]; }
    template<class T> D T *of(T *all, int n) const { return all+en*n; }
    D Grain *grain() const { return of(o.grain, o.n); }
    D GRow *rows(int flip) const { return o.row+(2*en+flip)*o.rows; }
    D const Shape &shape(int i) const { return o.shape[o.kind[i]]; }
};

// ---- Shapes
// Nearest place on a core. what: 0 a face, 1 an edge, 2 a point. n: from there to p. Gives the distance, below 0 inside.
D float core_near(const Shape &s, V p, V &q, V &n, int &what) {
    if (s.n < 3) {
        float t = 0;
        if (s.n == 2) { const V d = s.p[1]-s.p[0]; t = clamp(dot(p-s.p[0], d)/len2(d), 0, 1); }
        q = s.n == 2 ? lerp(s.p[0], s.p[1], t) : s.p[0]; what = t > 0 && t < 1 ? 1 : 2;
        const float l = len(p-q); n = l > 1e-9f ? (p-q)/l : v3(0, 0, 1);
        return l;
    }
    float most = -1e9f; int deep = 0;
    for (int i = 0; i < s.nf; i++) { const float d = dot(s.up[i], p-s.p[s.f[i][0]]); if (d > most) { most = d; deep = i; } }
    if (most <= 1e-8f) { n = s.up[deep]; q = p-n*most; what = 0; return most; }
    float best = 1e30f;
    for (int i = 0; i < s.nf; i++) {
        const V a = s.p[s.f[i][0]];
        if (dot(s.up[i], p-a) <= 0) continue;
        int z; const Tri t{a, 0, s.p[s.f[i][1]]-a, 0, s.p[s.f[i][2]]-a, 0};
        const V x = corner(t, p, z); const float d = len2(p-x);
        if (d < best) { best = d; q = x; what = !z ? 0 : z < 4 ? 2 : 1; }
    }
    best = sqrtf(best); n = (p-q)/best;
    return best;
}
// Is point k of the core the one that reaches farthest along d, or one of them (within 4 degrees)? So a flat piece stands on all its corners.
D bool leads(const Shape &s, int k, V d) {
    for (int i = 0; i < s.n; i++) if (i != k) { const V e = s.p[i]-s.p[k]; const float x = dot(e, d); if (x > 0 && x*x > .005f*len2(e)) return false; }
    return true;
}
D bool ridge(const Shape &s, int e, V d) { return dot(d, s.in0[e]) <= 1e-4f && dot(d, s.in1[e]) <= 1e-4f; }     // the same for an edge
struct Spots {                                           // the deepest places found so far
    GSpot *out; int n;
    D void add(V la, V lb, V n_, float sep, unsigned key, float off = 0) {
        for (int i = 0; i < n; i++) if (dot(out[i].n, n_) > .9f && len2(out[i].la-la) < 1e-9f && len2(out[i].lb-lb) < 1e-9f) { if (sep < out[i].sep) out[i] = {la, lb, n_, sep, off, key}; return; }
        int k = n;
        if (n < SPOTS) n++;
        else { k = 0; for (int i = 1; i < SPOTS; i++) if (out[i].sep > out[k].sep) k = i; if (out[k].sep <= sep) return; }
        out[k] = {la, lb, n_, sep, off, key};
    }
};
D void grain_grain(const Shape &A, Q qa, const Shape &B, Q qb, V d, float reach, Spots &to) {       // d: from the middle of a to that of b
    const float skin = A.r+B.r, far = skin+reach;
    if (A.n == 1 && B.n == 1) { const float l = len(d); if (l < far) to.add(A.p[0], B.p[0], l > 1e-9f ? -d/l : v3(0, 0, 1), l-skin, 1); return; }
    const Q ab = conj(qb)*qa, ba = conj(ab);             // from the frame of a to that of b, and back
    const V da = irot(qa, d), db = irot(qb, -d);
    V q, n; int what;
    for (int k = 0; k < A.n; k++) {
        const float l = core_near(B, db+rot(ab, A.p[k]), q, n, what);
        if (l < far && leads(A, k, -rot(ba, n))) to.add(A.p[k], q, rot(qb, n), l-skin, (k<<8|255)<<1|(what == 2));
    }
    for (int k = 0; k < B.n; k++) {
        const float l = core_near(A, da+rot(ba, B.p[k]), q, n, what);
        if (what < 2 && l < far && leads(B, k, -rot(ab, n))) to.add(q, B.p[k], rot(qa, -n), l-skin, (255<<8|k)<<1);
    }
    if (!A.ne || !B.ne) return;
    V b[CORE];
    for (int k = 0; k < B.n; k++) b[k] = da+rot(ba, B.p[k]);
    float apart = 1;                                     // how far a plane along one of their faces is from both: below 0, the two overlap, and edges count if they are what holds them apart
    auto overlap = [&] {
        float most = -1e9f;
        for (int i = 0; i < B.nf; i++) { float l = 1e9f; for (int k = 0; k < A.n; k++) l = fminf(l, dot(B.up[i], db+rot(ab, A.p[k])-B.p[B.f[i][0]])); most = fmaxf(most, l); }
        for (int i = 0; i < A.nf; i++) { float l = 1e9f; for (int k = 0; k < B.n; k++) l = fminf(l, dot(A.up[i], b[k]-A.p[A.f[i][0]])); most = fmaxf(most, l); }
        return fminf(most, 0)-.02f*skin;
    };
    for (int j = 0; j < B.ne; j++) {
        const V z = b[B.e[j][0]], v = b[B.e[j][1]]-z, h0 = rot(ba, B.in0[j]), h1 = rot(ba, B.in1[j]); const float vv = len2(v);
        for (int i = 0; i < A.ne; i++) {
            const V p = A.p[A.e[i][0]], u = A.p[A.e[i][1]]-p, r = p-z;
            n = cross(u, v); const float nn = len2(n), uu = len2(u);
            if (nn < .003f*uu*vv) continue;
            const float uv = dot(u, v), ur = dot(u, r), vr = dot(v, r), s = uv*vr-vv*ur, t = uu*vr-uv*ur;
            if (s <= 0 || s >= nn || t <= 0 || t >= nn) continue;
            n = n*rsqrtf(nn);
            float l = dot(r, n); if (l < 0) { l = -l; n = -n; }
            if (l >= far) continue;
            for (int turn = 0; turn < 2; turn++, l = -l, n = -n) if (ridge(A, i, -n) && dot(n, h0) <= 1e-4f && dot(n, h1) <= 1e-4f) {
                if (l <= 0 && apart > 0) apart = overlap();
                if (l > 0 || l > apart) { to.add(p+u*(s/nn), B.p[B.e[j][0]]+(B.p[B.e[j][1]]-B.p[B.e[j][0]])*(t/nn), rot(qa, n), l-skin, 1<<30|i<<8|j<<1); break; }
            }
        }
    }
}
// A ball against the faces, edges and corners around it, as `touching` in physics.cu: but on a face its direction is that of the face, to the last digit, and `off` says how the place is rounded.
struct Spot3 { V q, n; float sep, off; };
D int grain_touch(const World &w, int root, V p, float radius, float reach, Spot3 *out) {
    int stack[STACK], top = 0, m = 0;
    const float far = radius+reach;
    float deep = DEPTH; Spot3 in{};
    stack[top++] = root;
    while (top) {
        const Node &k = w.node[stack[--top]];
        for (int g = 0; g < 4; g++) if (k.count[g] >= 0 && outside(k, g, p) < far*far) {
            if (!k.count[g]) { if (top < STACK) stack[top++] = k.child[g]; continue; }
            for (int f = k.child[g], e = f+k.count[g]; f < e; f++) {
                const Tri &t = w.tri[f];
                int z; const V q = corner(t, p, z), d = p-q, face = unit(cross(t.e1, t.e2)); const float l = len(d), side = dot(p-t.a, face);
                if (l >= far) continue;
                auto off = [&] { return float((double(q.x)-t.a.x)*face.x+(double(q.y)-t.a.y)*face.y+(double(q.z)-t.a.z)*face.z); };
                if (side <= 0) { if (l < deep) { deep = l; in = {q, face, -l-radius, off()}; } continue; }
                const V n = !z || l < 1e-6f ? face : d/l;
                if (z >= 4) { const int o = w.feat[f].e[z-4]; const Edge &y = w.edge[o < 0 ? ~o : o]; const V a = y.n0+y.n1; if (dot(n, a) < .5f*len2(a)-2e-3f) continue; }
                else if (z && dot(n, w.vert[w.feat[f].v[z-1]].n) < .3f) continue;
                const Spot3 c{q, n, l-radius, z ? 0 : off()};
                int j = 0;
                while (j < m && dot(out[j].n, n) < .9f) j++;
                if (j == m) { if (m < 3) m++; else { j = 0; for (int i = 1; i < 3; i++) if (out[i].sep > out[j].sep) j = i; if (out[j].sep <= c.sep) continue; } }
                else if (out[j].sep <= c.sep) continue;
                out[j] = c;
            }
        }
    }
    if (!m && deep < DEPTH && inside(w, root, p)) { out[0] = in; m = 1; }
    return m;
}
__device__ __noinline__ int grain_body(const World &w, const Shape &A, Q q, V at, int root, float reach, GSpot *out, const uint8_t *tri_cmask, const uint8_t *node_cmask) {     // q, at: of the grain in the frame of the body
    Spots to{out, 0};
    Touch z[2]; Spot3 y[3]; float where[2];
    V c[CORE];
    for (int k = 0; k < A.n; k++) {
        c[k] = at+rot(q, A.p[k]);
        for (int i = 0, m = grain_touch(w, root, c[k], A.r, reach, y); i < m; i++) if (A.n == 1 || leads(A, k, irot(q, -y[i].n))) to.add(A.p[k], y[i].q, y[i].n, y[i].sep, k<<8|i<<1, y[i].off);
    }
    for (int e = 0; e < A.ne; e++) {
        const int a = A.e[e][0], b = A.e[e][1];
        for (int i = 0, m = crossing(w, root, c[a], c[b], A.r, reach, z, where, tri_cmask, node_cmask); i < m; i++)
            if (ridge(A, e, irot(q, -z[i].n))) to.add(lerp(A.p[a], A.p[b], where[i]), z[i].q, z[i].n, z[i].sep, 1<<30|e<<8|i<<1);
    }
    if (!A.nf) return to.n;
    // Corners of the body against the flat sides of the grain.
    const float far = A.r+reach, r = A.bound+reach;
    int stack[STACK], top = 0;
    stack[top++] = root;
    while (top) {
        const Node &k = w.node[stack[--top]];
        for (int g = 0; g < 4; g++) if (k.count[g] >= 0 && outside(k, g, at) < r*r) {
            if (!k.count[g]) { if (top < STACK) stack[top++] = k.child[g]; continue; }
            for (int f = k.child[g], e = f+k.count[g]; f < e; f++) for (int u = 0; u < 3; u++) {
                const Feature &F = w.feat[f]; const int v = F.v[u]; const Vert &x = w.vert[v];
                auto sharp = [&](int o) { return w.edge[o < 0 ? ~o : o].convex; };
                if (!(sharp(F.e[u]) || sharp(F.e[(u+2)%3])) || !(len2(x.p-at) < r*r)) continue;
                V on, n; int what; const float l = core_near(A, irot(q, x.p-at), on, n, what);
                if (what || l > far || l < -DEPTH) continue;
                n = rot(q, -n);
                if (dot(n, x.n) > .3f) to.add(on, x.p, n, l-A.r, 1<<29|v<<1);
            }
        }
    }
    return to.n;
}

// ---- Search
__device__ __noinline__ void grain_search(Shared &s, LooseShared &c, const Loose &o, int en, const World &w, const Body *body, const Params &P, const uint8_t *tri_cmask, const uint8_t *node_cmask) {
    const Here H{o, size_t(en)};
    const int n = o.n, nb = w.nb;
    GEnv &E = H.env(); Grain *g = H.grain(); Near *near_ = H.of(o.near, o.cands); GSpot *spot = o.spot+size_t(en)*o.cands*SPOTS; int *count = H.of(o.count, o.cands+1);
    // What has moved since its contacts were looked for the last time? Where neither of two has, they touch as they did.
    Was *was = H.of(o.was, n);
    const float tick = 1.2f*P.dt/P.searches;
    const bool fresh = E.fresh;
    FIRST { c.next = 0; c.moved = 0; c.go = false; }
    together();
    EACH(i, n) {
        const Shape &A = H.shape(i); Was &z = was[i]; const Q d = g[i].q*conj(z.q);
        const float quick = len(g[i].v)+len(g[i].w)*A.bound, way = len(g[i].x-z.x)+2*len(v3(d.x, d.y, d.z))*A.bound;
        c.at[i] = f4(v3(g[i].x), A.bound+tick*quick);
        if (c.stir[i] = fresh || !(way < STILL)) { z = {g[i].x, g[i].q}; c.go = true; }
    }
    EACH(b, nb) if (b && s.bkind[b] != STATIC && s.bkind[b] != CABLE && w.body[b].root >= 0) {
        const Pose &a = s.pose[b]; Pose &z = E.seen[b]; const Q q = a.q*conj(z.q);
        if (fresh || !(len(a*w.body[b].c-z*w.body[b].c)+2*len(v3(q.x, q.y, q.z))*w.body[b].r < STILL)) { atomicOr(&c.moved, 1u<<b); z = a; c.go = true; }
    }
    together();
    if (!c.go) { together(); return; }
    const unsigned moved = c.moved;
    auto ahead = [&](float v) { return fminf(.0003f+v, .015f); };
    int *at = H.of(o.fill, n+1); unsigned by[(MAX_GRAIN+CREW-1)/CREW];
    for (int round = 0; round < 2; round++) {            // count, then write
        EACH(i, n) {
            const V x = v3(c.at[i]); const float own = c.at[i].w;
            int k = 0;
            auto take = [&](int b) { if (round && at[i]+k < o.cands) near_[at[i]+k] = {short(i), short(b)}; k++; };
            if (len2(x) < 1e12f) {
                for (int j = i+1; j < n; j++) if (len2(x-v3(c.at[j])) < sq(.0003f+own+c.at[j].w)) take(j);
                unsigned &hit = by[i/CREW];
                if (!round) {
                    hit = 0; const float bound = H.shape(i).bound;
                    for (int b = 0; b < nb; b++) {
                        const BodyMesh &M = w.body[b];
                        if (M.root < 0 || s.bkind[b] == CABLE) continue;
                        const float r = bound+ahead(own-bound+(b ? tick*s.quick[b] : 0));
                        const V p = b ? inv(s.pose[b], x) : x;
                        if (b && !(len2(p-M.c) < sq(M.r+r))) continue;
                        if (near(w, M.root, p, r)) hit |= 1u<<b;
                    }
                }
                for (unsigned z = hit; z; z &= z-1) take(~(__ffs(z)-1));
            }
            if (!round) at[i] = k;
        }
        together();
        if (!round) { FIRST at[n] = 0; together(); const int all = places(c, at, n+1); FIRST { c.ncand = min(all, o.cands); if (all > o.cands) s.overflow |= 256; } together(); }
    }
    const int ncand = c.ncand;
    int *first = H.of(o.first, n+1); const GRow *old = H.rows(E.flip);
    auto same = [&](const Near &q) { return !c.stir[q.a] && !(q.b >= 0 ? bool(c.stir[q.b]) : bool(moved>>~q.b&1)); };
    for (int k; (k = atomicAdd(&c.next, 1)) < ncand;) {
        const Near q = near_[k];
        if (same(q)) {
            int m = 0;
            for (int j = first[q.a]; j < first[q.a+1]; j++) m += old[j].b == q.b;
            count[k] = m; continue;
        }
        const Shape &A = H.shape(q.a); GSpot *to = spot+k*SPOTS;
        const float own = c.at[q.a].w-A.bound;
        if (q.b >= 0) {
            const Shape &B = H.shape(q.b);
            Spots z{to, 0};
            grain_grain(A, g[q.a].q, B, g[q.b].q, g[q.b].x-g[q.a].x, ahead(own+c.at[q.b].w-B.bound), z);
            count[k] = z.n;
        } else {
            const int b = ~q.b; const Pose &T = s.pose[b];
            const int m = count[k] = grain_body(w, A, conj(T.q)*g[q.a].q, inv(T, v3(c.at[q.a])), w.body[b].root, ahead(own+(b ? tick*s.quick[b] : 0)), to, tri_cmask, node_cmask);
            if (b) for (int i = 0; i < m; i++) to[i].n = rot(T.q, to[i].n);
        }
    }
    together();
    FIRST count[ncand] = 0;
    together();
    const int all = places(c, count, ncand+1);
    // One list, always in the same order. A contact goes on from the nearest one of the same two things.
    GRow *now = H.rows(E.flip^1);
    int *link = H.of(o.link, n+1), *links = H.of(o.links, o.rows);
    EACH(k, ncand) {
        const Near q = near_[k]; const Shape &A = H.shape(q.a);
        if (same(q)) {
            int i = count[k];
            for (int j = first[q.a]; j < first[q.a+1] && i < o.rows; j++) if (old[j].b == q.b) now[i++] = old[j];
            continue;
        }
        for (int i = count[k]; i < count[k+1] && i < o.rows; i++) {
            const GSpot &z = spot[k*SPOTS+i-count[k]]; GRow r{};
            r.a = q.a; r.b = q.b; r.key = z.key; r.la = z.la; r.lb = z.lb; r.n = z.n; r.off = z.off; r.skin = A.r; r.firm = A.firm; r.mu = A.mu; r.roll = A.roll; float back = A.back;
            if (q.b >= 0) { const Shape &B = H.shape(q.b); r.skin += B.r; r.firm = fminf(A.firm, B.firm); r.mu = sqrtf(A.mu*B.mu); r.roll = fmaxf(A.roll, B.roll); back = fminf(back, B.back); }
            else r.mu = sqrtf(A.mu*body[~q.b].mu);
            r.back = back;
            float best = 1e9f;
            if (!fresh) for (int j = first[q.a]; j < first[q.a+1]; j++) if (old[j].b == q.b && dot(old[j].n, z.n) > .8f) {
                const float d = old[j].key == z.key ? 0 : len2(old[j].la-z.la)+(1-dot(old[j].n, z.n))*1e-4f+1e-9f;
                if (d < best) { best = d; r.hold = old[j].hold; r.turned = old[j].turned; r.jn = old[j].jn; }
            }
            now[i] = r;
        }
    }
    together();
    EACH(i, n+1) { first[i] = min(count[min(at[i], ncand)], o.rows); link[i] = 0; }
    FIRST { E.nrow = min(all, o.rows); if (all > o.rows) s.overflow |= 128; E.flip ^= 1; E.fresh = 0; }
    together();
    const int nrow = E.nrow;
    EACH(i, nrow) if (now[i].b >= 0) atomicAdd(link+now[i].b, 1);
    together();
    places(c, link, n+1);
    EACH(i, n) at[i] = link[i];
    together();
    EACH(i, nrow) if (now[i].b >= 0) links[atomicAdd(at+now[i].b, 1)] = i;
    together();
    EACH(i, n) for (int j = link[i]+1; j < link[i+1]; j++) { const int k = links[j]; int q = j; for (; q > link[i] && links[q-1] > k; q--) links[q] = links[q-1]; links[q] = k; }
    together();
}

D M3 spun(const Shape &s, Q q) { return rotated({v3(s.I.x, 0, 0), v3(0, s.I.y, 0), v3(0, 0, s.I.z)}, q); }

D V parting(const Shared &s, const Grain *g, const EnvView &e, const GRow &r, V &turn) {      // how fast the two leave each other there, and how fast they turn
    const V v = g[r.a].v+cross(g[r.a].w, r.ra);
    if (r.b >= 0) { turn = g[r.a].w-g[r.b].w; return v-g[r.b].v-cross(g[r.b].w, r.rb); }
    turn = g[r.a].w-turns_v(s, e, ~r.b);
    return v-at_v(s, e, ~r.b, r.rb);
}
D void grain_meet(GRow &r, float h) {                    // a contact as it will be at the end of the substep, at this speed
    const V u = r.u; const float un = dot(u, r.n), stiff = h*r.firm;
    r.jn = stiff*fmaxf(0, -(r.sep+(un-r.to)*(h+PULL)));
    r.kn = r.jn > 0 ? stiff*(h+PULL) : 0;
    const V to = r.side+(u-r.n*un)*h; const float l = len(to), most = r.mu*r.jn, firm = .7f*stiff, hold = firm*l <= most ? firm : most/l;
    r.kt = r.jn > 0 ? hold*h : 0;
    r.j = r.n*r.jn-to*hold;
    const V bent = r.bent+r.w*h; const float a = len(bent), cap = r.roll*r.jn, bend = a <= YIELD ? cap/YIELD : cap/a;
    r.kr = bend*h; r.m = bent*-bend;
}
D float grain_slope(const GRow &r, float x, float h) {   // what it does along the way the solver goes (r.f, r.t), after the share x of it. How much it can hold sideways stays as it was
    const V u = r.u+r.f*x; const float un = dot(u, r.n), stiff = h*r.firm, jn = stiff*fmaxf(0, -(r.sep+(un-r.to)*(h+PULL)));
    const V to = r.side+(u-r.n*un)*h; const float l = len(to), most = r.mu*r.jn, firm = .7f*stiff, hold = firm*l <= most ? firm : most/l;
    const V bent = r.bent+(r.w+r.t*x)*h; const float a = len(bent), cap = r.roll*r.jn, bend = a <= YIELD ? cap/YIELD : cap/a;
    return dot(r.n*jn-to*hold, r.f)-dot(bent, r.t)*bend;
}

// ---- The beginning of a substep: who takes part, and where every contact is
__device__ __noinline__ void grain_begin(Shared &s, LooseShared &c, const Loose &o, int en, const World &w, const Body *body, EnvView &e, const Params &P, float h) {
    const Here H{o, size_t(en)};
    GEnv &E = H.env(); Grain *g = H.grain(); GRow *row = H.rows(E.flip); const int nrow = E.nrow; V *had = H.of(o.had, 2*o.n);
    enlist(s, c, w, E.push);
    EACH(i, nrow) if (row[i].b < -1) { const int b = carrier(s, P, ~row[i].b); if (b) c.mover[b] = 1; }
    together();
    enlisted(s, c, body, e, P, E.push);
    EACH(i, o.n) {                                       // the solver starts from the speeds that were: in a heap at rest nothing is left to do
        had[2*i] = P.gravity*(-h*H.shape(i).mass); had[2*i+1] = v3(0);
    }
    together();
    EACH(i, nrow) {
        GRow &r = row[i]; const Grain &a = g[r.a];
        const V oa = rot(a.q, r.la); V d;
        if (r.b >= 0) {
            const V ob = rot(g[r.b].q, r.lb); d = (a.x-g[r.b].x)+oa-ob;
            if (r.key&1) { const float l = len(d); if (l > .2f*r.skin) r.n = d/l; }
            r.sep = dot(d, r.n)-r.skin;
            r.rb = ob+r.n*(H.shape(r.b).r+.5f*r.sep); r.side = r.hold; r.bent = r.turned;
            r.ra = r.rb-(a.x-g[r.b].x);
        } else {
            const int b = ~r.b; const Pose &T = s.pose[b]; const V at = b ? T*r.lb : r.lb;
            d = (a.x-d3(at))+oa;
            r.sep = dot(d, r.n)-r.skin+r.off;
            r.ra = oa-r.n*(r.skin+.5f*r.sep); r.rb = b ? v3(a.x-d3(s.kin[b].x))+r.ra : v3(0);
            r.side = b ? rot(T.q, r.hold) : r.hold; r.bent = b ? rot(T.q, r.turned) : r.turned;
        }
        r.side = r.side-r.n*dot(r.side, r.n);
        V turn; const float un = dot(parting(s, g, e, r, turn), r.n);
        r.to = 0;
        if (r.back > 0 && un < -BLOW) {                  // what bounces is not slowed down before it is there, and then leaves at once
            if (r.sep+un*h < 0) {
                const float a = H.shape(r.a).mass, m = r.b >= 0 ? a*H.shape(r.b).mass/(a+H.shape(r.b).mass) : a;
                r.to = -un*r.back*(1+m/(h*r.firm*(h+PULL))); r.sep = fminf(r.sep, 0);     // the spring is not hard: it has to aim higher
            } else r.sep -= un*PULL;
        }
    }
    together();
}

// ---- Solving, as in soft_tick.h: contacts are looked at again in every round of the substep, in between everything is linear
__device__ __noinline__ void grain_solve(Shared &s, LooseShared &c, const Loose &o, int en, const Body *body, EnvView &e, const Params &P, float h) {
    const Here H{o, size_t(en)};
    if (c.done) return;                                  // nothing was left to do the last time
    const int n = o.n, nm = c.nmove, sums = 2+8*nm;
    GEnv &E = H.env(); Grain *g = H.grain(); GRow *row = H.rows(E.flip); const int nrow = E.nrow;
    V *had = H.of(o.had, 2*n), *left = H.of(o.left, 2*n), *gone = H.of(o.gone, 2*n), *q = H.of(o.q, 2*n); float *pre = H.of(o.pre, 21*n), *own = H.of(o.own, 6*n); float4 *side = H.of(o.side, 3*FULL*n); int *with_ = H.of(o.with, FULL*n);
    const int *first = H.of(o.first, n+1), *link = H.of(o.link, n+1), *links = H.of(o.links, o.rows);
    float x[2+8*MOVERS]; for (float &y : x) y = 0;
    auto on = [&](const GRow &r) { return r.b < -1 ? c.mover[carrier(s, P, ~r.b) ] : -1; };
    together();
    EACH(i, nrow) {
        GRow &r = row[i]; r.u = parting(s, g, e, r, r.w);
        grain_meet(r, h);
        const int m = on(r);
        if (m >= 0) { Push f{}; feels(s, e, c.mv[m], ~r.b, r.rb, -r.j, f); twists(s, e, c.mv[m], ~r.b, -r.m, f); float y[8]; fold(f, y); for (int k = 0; k < 8; k++) x[2+8*m+k] -= y[k]; }
    }
    together();
    EACH(i, n) {
        const Shape &A = H.shape(i); const M3 I = spun(A, g[i].q);
        V f = v3(0), t = v3(0); float ll[6] = {A.mass, 0, 0, A.mass, 0, A.mass}, aa[6] = {I.a.x, I.a.y, I.a.z, I.b.y, I.b.z, I.c.z}; V la[3] = {};      // la: rows of the coupling, from spin to push
        own[i] = I.a.x; own[n+i] = I.a.y; own[2*n+i] = I.a.z; own[3*n+i] = I.b.y; own[4*n+i] = I.b.z; own[5*n+i] = I.c.z;
        int k_ = 0;
        auto with = [&](const GRow &r, V arm, float sign) {
            f += r.j*sign; t += cross(arm, r.j)*sign+r.m*sign;
            if (r.jn <= 0) return;
            const float d = r.kn-r.kt;
            if (k_ < FULL) {
                side[3*k_*n+i] = f4(arm, r.kt); side[(3*k_+1)*n+i] = f4(r.n, d); side[(3*k_+2)*n+i] = f4(sign > 0 ? r.rb : r.ra, r.kr);
                with_[k_*n+i] = sign < 0 ? r.a : r.b >= 0 ? r.b : on(r) >= 0 ? r.b-1 : -1; k_++;
            } else s.overflow |= 128;
            add_outer(ll, r.n, r.n, d); ll[0] += r.kt; ll[3] += r.kt; ll[5] += r.kt;
            const V an = cross(arm, r.n); const float k = r.kt*len2(arm)+r.kr;
            add_outer(aa, an, an, d); add_outer(aa, arm, arm, -r.kt); aa[0] += k; aa[3] += k; aa[5] += k;
            // push = ... K (w x arm): K = kt + d n n', w x arm = -[arm] w, n . (w x arm) = w . (arm x n)
            la[0] += an*(d*r.n.x)+v3(0, arm.z, -arm.y)*r.kt; la[1] += an*(d*r.n.y)+v3(-arm.z, 0, arm.x)*r.kt; la[2] += an*(d*r.n.z)+v3(arm.y, -arm.x, 0)*r.kt;
        };
        for (int j = first[i]; j < first[i+1]; j++) with(row[j], row[j].ra, 1);
        for (int j = link[i]; j < link[i+1]; j++) with(row[links[j]], row[links[j]].rb, -1);
        if (k_ < FULL) with_[k_*n+i] = -100;
        float a[21];
        a[0] = ll[0]; a[1] = ll[1]; a[2] = ll[3]; a[3] = ll[2]; a[4] = ll[4]; a[5] = ll[5];
        a[6] = la[0].x; a[7] = la[1].x; a[8] = la[2].x; a[9] = aa[0]; a[10] = la[0].y; a[11] = la[1].y; a[12] = la[2].y; a[13] = aa[1]; a[14] = aa[3];
        a[15] = la[0].z; a[16] = la[1].z; a[17] = la[2].z; a[18] = aa[2]; a[19] = aa[4]; a[20] = aa[5];
        for (int j = 0; j < 6; j++) for (int k = 0; k <= j; k++) {
            float y = a[j*(j+1)/2+k];
            for (int l = 0; l < k; l++) y -= a[j*(j+1)/2+l]*a[k*(k+1)/2+l];
            a[j*(j+1)/2+k] = j == k ? sqrtf(fmaxf(y, 1e-14f)) : y/a[k*(k+1)/2+k];
        }
        for (int k = 0; k < 21; k++) pre[k*n+i] = a[k];
        left[2*i] = f-had[2*i]; left[2*i+1] = t-had[2*i+1]; gone[2*i] = gone[2*i+1] = v3(0);
        float z[6] = {left[2*i].x, left[2*i].y, left[2*i].z, left[2*i+1].x, left[2*i+1].y, left[2*i+1].z};
        solved<6>(a, z);
        c.pv[i] = v3(z[0], z[1], z[2]); c.pw[i] = v3(z[3], z[4], z[5]);
        x[0] += dot(left[2*i], c.pv[i])+dot(left[2*i+1], c.pw[i]); x[1] += A.mass;
    }
    sum_up(c, x, sums);
    for (int m = 0; m < nm; m++) {                       // what each moving thing weighs, with all that presses on it
        float a[36]; for (float &y : a) y = 0;
        EACH(i, nrow) if (row[i].jn > 0 && on(row[i]) == m) {
            const GRow &r = row[i]; V t1, t2; basis(r.n, t1, t2);
            for (int j = 0; j < 3; j++) {
                const V d = j == 0 ? r.n : j == 1 ? t1 : t2; Push f{}; feels(s, e, c.mv[m], ~r.b, r.rb, d, f); pressed(a, f, j ? r.kt : r.kn);
                Push t{}; twists(s, e, c.mv[m], ~r.b, d, t); pressed(a, t, r.kr);
            }
        }
        sum_up(c, a, 36);
        FIRST weighed(c.mv[m], a, c.pre[m]);
    }
    FIRST {
        c.rz = x[0]; c.few = x[1]*1e-9f;                 // three hundredths of a millimetre a second
        for (int m = 0; m < nm; m++) {
            const Push z = unfold(x+2+8*m), b = E.push[c.mv[m].body];
            c.r[m] = {-z.v-b.v, -z.w-b.w, -z.g-b.g, -z.s-b.s};
            c.p[m] = eased(c.pre[m], c.r[m]); c.d[m] = {};
            c.rz += dot(c.r[m], c.p[m]);
        }
        c.calm = c.rz <= c.few; c.few = fmaxf(c.few, c.rz*1e-2f);
        c.down = 0; c.go = !c.calm; c.done = !c.go && !nm; c.next = 0;
    }
    together();
    float mass[(MAX_GRAIN+CREW-1)/CREW]; EACH(i, n) mass[i/CREW] = H.shape(i).mass;
    while (c.go) {
        for (int j = 0; j < sums; j++) x[j] = 0;
        EACH(i, n) {
            const V p = c.pv[i], w = c.pw[i]; const float own6[6] = {own[i], own[n+i], own[2*n+i], own[3*n+i], own[4*n+i], own[5*n+i]};
            V f = p*mass[i/CREW], t = sym(own6, w);
            for (int k = 0; k < FULL; k++) {
                const int o_ = with_[k*n+i];
                if (o_ == -100) break;
                const float4 a = side[3*k*n+i], b = side[(3*k+1)*n+i]; const V arm = v3(a), up = v3(b);
                V u = p+cross(w, arm), y = w; float kr;
                if (o_ == -1) kr = side[(3*k+2)*n+i].w;
                else {
                    const float4 z = side[(3*k+2)*n+i]; kr = z.w;
                    if (o_ >= 0) { u -= c.pv[o_]+cross(c.pw[o_], v3(z)); y -= c.pw[o_]; }
                    else { const int body = -2-o_, m = c.mover[carrier(s, P, body)]; u -= moved(s, e, c.mv[m], c.p[m], body, v3(z)); y -= turned_by(s, e, c.mv[m], c.p[m], body); }
                }
                const V q = up*(b.w*dot(u, up))+u*a.w, r = y*kr;
                f += q; t += cross(arm, q)+r;
                if (o_ < -1) { const int body = -2-o_, m = c.mover[carrier(s, P, body)]; Push z{}; feels(s, e, c.mv[m], body, v3(side[(3*k+2)*n+i]), -q, z); twists(s, e, c.mv[m], body, -r, z); float y[8]; fold(z, y); for (int j = 0; j < 8; j++) x[2+8*m+j] += y[j]; }
            }
            q[2*i] = f; q[2*i+1] = t; x[0] += dot(p, f)+dot(w, t);
        }
        sum_up(c, x, sums);
        FIRST {
            float d = x[0];
            for (int m = 0; m < nm; m++) { c.q[m] = plus(heavy(c.mv[m], c.p[m]), unfold(x+2+8*m), 1); d += dot(c.p[m], c.q[m]); }
            c.alpha = d > 0 ? c.rz/d : 0; c.down += c.alpha*c.rz;
            for (int m = 0; m < nm; m++) { c.d[m] = plus(c.d[m], c.p[m], c.alpha); c.r[m] = plus(c.r[m], c.q[m], -c.alpha); }
        }
        together();
        const float alpha = c.alpha;
        x[0] = 0;
        EACH(i, n) {
            gone[2*i] += c.pv[i]*alpha; gone[2*i+1] += c.pw[i]*alpha;
            left[2*i] -= q[2*i]*alpha; left[2*i+1] -= q[2*i+1]*alpha;
            float z[6] = {left[2*i].x, left[2*i].y, left[2*i].z, left[2*i+1].x, left[2*i+1].y, left[2*i+1].z};
            float a[21]; for (int k = 0; k < 21; k++) a[k] = pre[k*n+i];
            solved<6>(a, z);
            q[2*i] = v3(z[0], z[1], z[2]); q[2*i+1] = v3(z[3], z[4], z[5]);
            x[0] += dot(left[2*i], q[2*i])+dot(left[2*i+1], q[2*i+1]);
        }
        sum_up(c, x, 1);
        FIRST {
            float z = x[0];
            for (int m = 0; m < nm; m++) { c.z[m] = eased(c.pre[m], c.r[m]); z += dot(c.r[m], c.z[m]); }
            const float beta = z/c.rz; c.rz = z; c.alpha = beta;
            c.go = z > c.few && ++c.next < GROUNDS && alpha > 0;
            for (int m = 0; m < nm; m++) c.p[m] = plus(c.z[m], c.p[m], beta);
        }
        together();
        const float beta = c.alpha;
        EACH(i, n) { c.pv[i] = q[2*i]+c.pv[i]*beta; c.pw[i] = q[2*i+1]+c.pw[i]*beta; }
        together();
    }
    // How far to go: contacts open and close on the way, and to go all of it can be worse than nothing. The slope of what is minimised must not have turned upwards.
    const float down = c.down;
    together();
    if (down <= 0) return;
    x[0] = x[1] = x[2] = 0;
    EACH(i, nrow) {
        GRow &r = row[i]; const int m = on(r);
        r.f = gone[2*r.a]+cross(gone[2*r.a+1], r.ra); r.t = gone[2*r.a+1];
        if (r.b >= 0) { r.f -= gone[2*r.b]+cross(gone[2*r.b+1], r.rb); r.t -= gone[2*r.b+1]; }
        else if (m >= 0) { r.f -= moved(s, e, c.mv[m], c.d[m], ~r.b, r.rb); r.t -= turned_by(s, e, c.mv[m], c.d[m], ~r.b); }
        x[2] -= grain_slope(r, 1, h);
    }
    EACH(i, n) {
        const V dv = gone[2*i], dw = gone[2*i+1];
        x[0] += dot(dv, had[2*i])+dot(dw, had[2*i+1]); x[1] += len2(dv)*H.shape(i).mass+dot(dw, rot(g[i].q, irot(g[i].q, dw)*H.shape(i).I));
    }
    FIRST for (int m = 0; m < nm; m++) { x[0] += dot(c.d[m], E.push[c.mv[m].body]); x[1] += dot(c.d[m], heavy(c.mv[m], c.d[m])); }
    sum_up(c, x, 3);
    const float a0 = x[0], a1 = x[1];
    float go = 1, up = a0+a1+x[2];
    if (up > .1f*down) {
        float lo = 0, hi = 1, at_lo = -down, at_hi = up; int side = 0;
        for (int k = 0; k < 8 && fabsf(up) > .1f*down; k++) {
            go = clamp((lo*at_hi-hi*at_lo)/(at_hi-at_lo), lo+.05f*(hi-lo), hi-.05f*(hi-lo));
            x[0] = 0;
            EACH(i, nrow) x[0] -= grain_slope(row[i], go, h);
            sum_up(c, x, 1);
            up = a0+a1*go+x[0];
            if (up > 0) { hi = go; at_hi = up; if (side == 1) at_lo *= .5f; side = 1; } else { lo = go; at_lo = up; if (side == -1) at_hi *= .5f; side = -1; }
        }
    }
    EACH(i, n) {
        const V dv = gone[2*i]*go, dw = gone[2*i+1]*go;
        g[i].v += dv; g[i].w += dw; had[2*i] += dv*H.shape(i).mass; had[2*i+1] += rot(g[i].q, irot(g[i].q, dw)*H.shape(i).I);
    }
    FIRST for (int m = 0; m < nm; m++) {
        const Push j = plus(Push{}, heavy(c.mv[m], c.d[m]), go); Push &b = E.push[c.mv[m].body];
        b = plus(b, j, 1); alter(s, body, e, c.mv[m], j);
    }
    together();
}

// ---- The end of a substep: places, and what friction keeps in mind
__device__ __noinline__ void grain_move(Shared &s, LooseShared &c, const Loose &o, int en, EnvView &e, const Params &P, float h) {
    const Here H{o, size_t(en)};
    GEnv &E = H.env(); Grain *g = H.grain(); GRow *row = H.rows(E.flip); const int nrow = E.nrow;
    float deep = 0;
    EACH(i, nrow) {
        GRow &r = row[i]; r.u = parting(s, g, e, r, r.w);
        grain_meet(r, h);
        const float firm = .7f*h*r.firm;
        r.hold = r.jn > 0 ? (r.n*dot(r.j, r.n)-r.j)/firm : v3(0);
        r.turned = r.jn > 0 && r.roll > 0 ? r.m*(-YIELD/(r.roll*r.jn)) : v3(0);
        if (r.b < -1) { const Q q = conj(s.pose[~r.b].q); r.hold = rot(q, r.hold); r.turned = rot(q, r.turned); }
        deep = fminf(deep, r.sep);
    }
    FIRST c.next = 0;
    together();
    atomicMax(&c.next, int(-deep*1e7f));
    EACH(i, o.n) { Grain &a = g[i]; a.x = a.x+a.v*h; a.q = unit(expmap(a.w*h)*a.q); if (a.x.z < -3) { a.x.z = -3; a.v = a.w = v3(0); } }      // what has left the scene lies below it
    together();
    FIRST { E.deep = -c.next*1e-7f; e.diag->v[CABLE_DEEP] = fminf(e.diag->v[CABLE_DEEP], E.deep); }
    together();
}

D void loose_part(int job, Shared &s, LooseShared &c, const Loose &o, int en, const World &w, const Body *body, EnvView &e, const Params &P, float h, const uint8_t *tri_cmask, const uint8_t *node_cmask) {
    if (job == LOOK) grain_search(s, c, o, en, w, body, P, tri_cmask, node_cmask);
    else if (job == BEGIN) grain_begin(s, c, o, en, w, body, e, P, h);
    else if (job == SOLVE) grain_solve(s, c, o, en, body, e, P, h);
    else grain_move(s, c, o, en, e, P, h);
}
