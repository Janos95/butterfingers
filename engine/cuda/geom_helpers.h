#pragma once
#include "scene.h"
#include "tick_state.h"

D V surface_point(const Tri &t, V p, V face, int &region);
D V corner(const Tri &t, V p, int &region) {             // closest point (Ericson); 0 face, 1-3 vertex, 4-6 edge
    V a = p-t.a, b = a-t.e1, c = a-t.e2;
    float d1 = dot(t.e1, a), d2 = dot(t.e2, a), d3 = dot(t.e1, b), d4 = dot(t.e2, b), d5 = dot(t.e1, c), d6 = dot(t.e2, c);
    if (d1 <= 0 && d2 <= 0) { region = 1; return t.a; }
    if (d3 >= 0 && d4 <= d3) { region = 2; return t.a+t.e1; }
    if (d6 >= 0 && d5 <= d6) { region = 3; return t.a+t.e2; }
    float vc = d1*d4-d3*d2, vb = d5*d2-d1*d6, va = d3*d6-d5*d4;
    // On a thin triangle, subtracting the long-edge projections can lose
    // the entire short edge. Within two float epsilons, or if the face
    // area cancels, test the face and each segment directly.
    const float area = va+vb+vc;
    if (area <= 0 || fabsf(d4-d3)+fabsf(d5-d6) <= 0x1p-22f*(fabsf(d3)+fabsf(d6)))
        return surface_point(t, p, unit(cross(t.e1, t.e2)), region);
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { region = 4; return t.a+t.e1*(d1/(d1-d3)); }
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { region = 6; return t.a+t.e2*(d2/(d2-d6)); }
    if (va <= 0 && d4-d3 >= 0 && d5-d6 >= 0) { float u = (d4-d3)/((d4-d3)+(d5-d6)); region = 5; return t.a+t.e1+(t.e2-t.e1)*u; }
    float k = 1/area;
    region = 0;
    return t.a+t.e1*(vb*k)+t.e2*(vc*k);
}
D float outside(const Node &k, int i, V p) {
    return len2(v3(fmaxf(0, fmaxf(k.lo[0][i]-p.x, p.x-k.hi[0][i])), fmaxf(0, fmaxf(k.lo[1][i]-p.y, p.y-k.hi[1][i])),
                   fmaxf(0, fmaxf(k.lo[2][i]-p.z, p.z-k.hi[2][i]))));
}
D bool near(const World &w, int root, V p, float r) {
    int stack[STACK], n = 0;
    stack[n++] = root;
    while (n) {
        const Node &k = w.node[stack[--n]];
        for (int i = 0; i < 4; i++) if (k.count[i] >= 0 && outside(k, i, p) < r*r) {
            if (k.count[i]) return true;
            if (n < STACK) stack[n++] = k.child[i];
        }
    }
    return false;
}
D int winding(const World &w, int root, V o, V d) {
    const V id = v3(1/d.x, 1/d.y, 1/d.z);
    int stack[STACK], n = 0, sum = 0;
    stack[n++] = root;
    while (n) {
        const Node &k = w.node[stack[--n]];
        for (int i = 0; i < 4; i++) {
            if (k.count[i] < 0) continue;
            float a = fmaxf(fmaxf((k.lo[0][i]-o.x)*id.x, (k.lo[1][i]-o.y)*id.y), fmaxf((k.lo[2][i]-o.z)*id.z, 0)),
                  b = fminf(fminf((k.hi[0][i]-o.x)*id.x, (k.hi[1][i]-o.y)*id.y), (k.hi[2][i]-o.z)*id.z);
            if (a > b*1.000001f) continue;
            if (!k.count[i]) { if (n < STACK) stack[n++] = k.child[i]; continue; }
            for (int f = k.child[i], e = f+k.count[i]; f < e; f++) {
                const Tri &t = w.tri[f];
                V p = cross(d, t.e2);
                float det = dot(t.e1, p), adet = fabsf(det);
                if (adet < 1e-20f) continue;
                float sgn = copysignf(1.f, det);
                V s = o-t.a;
                float u = dot(s, p)*sgn;
                if (u < 0.f || u > adet) continue;
                V q = cross(s, t.e1);
                float v = dot(d, q)*sgn;
                if (v < 0.f || u+v > adet) continue;
                if (dot(t.e2, q)*sgn > 0.f) sum += det < 0.f ? 1 : -1;
            }
        }
    }
    return sum;
}

#ifdef __CUDACC__
__device__ bool inside(const World &w, int root, V p);
#endif

D int beside(const World &w, int root, V p, V na, float r, V n0, V *q, V *n, float *sep) {
    int stack[STACK], top = 0, m = 0;
    stack[top++] = root;
    while (top) {
        const Node &k = w.node[stack[--top]];
        for (int g = 0; g < 4; g++) if (k.count[g] >= 0 && outside(k, g, p) < r*r) {
            if (!k.count[g]) { if (top < STACK) stack[top++] = k.child[g]; continue; }
            for (int f = k.child[g], e = f+k.count[g]; f < e; f++) {
                const Tri &t = w.tri[f];
                const V gv = cross(t.e1, t.e2);
                if (dot(gv, na) >= 0.f) continue;
                const V up = unit(gv);
                const float d = dot(p-t.a, up);
                if (dot(up, na) > -.05f || dot(up, n0) > .9f || fabsf(d) >= r) continue;
                int z; const V x = corner(t, p, z);
                if (len2(p-up*d-x) > 1e-12f) continue;
                int j = 0;
                while (j < m && dot(n[j], up) < .9f) j++;
                if (j == m) { if (m < 2) m++; else { j = fabsf(sep[0]) > fabsf(sep[1]) ? 0 : 1; if (fabsf(sep[j]) <= fabsf(d)) continue; } }
                else if (fabsf(sep[j]) <= fabsf(d)) continue;
                q[j] = x; n[j] = up; sep[j] = d;
            }
        }
    }
    return m;
}
D V surface_point(const Tri &t, V p, V face, int &region) {
    const V a = p-t.a, b = a-t.e1, c = a-t.e2;
    if (dot(cross(t.e1, a), face) >= 0 &&
        dot(cross(t.e2-t.e1, b), face) >= 0 &&
        dot(cross(c, t.e2), face) >= 0) {
        region = 0;
        return p-face*dot(a, face);
    }
    float best = 1e30f;
    V q = t.a;
    auto edge = [&](V from, V d, int i, int j) {
        const float u = clamp(dot(from, d)/len2(d), 0.f, 1.f);
        const V r = from-d*u;
        if (len2(r) < best) {
            best = len2(r); q = p-r;
            region = u == 0 ? i : u == 1 ? j : i+3;
        }
    };
    edge(a, t.e1, 1, 2);
    edge(b, t.e2-t.e1, 2, 3);
    edge(c, -t.e2, 3, 1);
    return q;
}
struct Touch { V q, n; float sep; };
template<bool solid = false, bool bearing = false> D int touching(const World &w, int root, V p, float radius, float reach, Touch *out) {
    int stack[STACK], top = 0, m = 0;
    const float far = radius+reach;
    const float search = solid ? fmaxf(far, DEPTH) : far;
    float bound2 = search*search;
    float deep = DEPTH; V dq, dn;
    stack[top++] = root;
    while (top) {
        const Node &k = w.node[stack[--top]];
        for (int g = 0; g < 4; g++) if (k.count[g] >= 0 && outside(k, g, p) < bound2) {
            if (!k.count[g]) { if (top < STACK) stack[top++] = k.child[g]; continue; }
            for (int f = k.child[g], e = f+k.count[g]; f < e; f++) {
                const Tri &t = w.tri[f];
                int z; V q, d, face;
                if constexpr (solid) {
                    face = unit(cross(t.e1, t.e2)); q = surface_point(t, p, face, z); d = p-q;
                } else {
                    q = corner(t, p, z); d = p-q;
                }
                const float l2 = len2(d);
                if constexpr (!solid) {
                    if (l2 >= bound2) continue;
                    face = unit(cross(t.e1, t.e2));
                }
                float l = sqrtf(l2), side = dot(p-t.a, face);
                if constexpr (bearing) if (!z && l < 1e-8f) {
                    out[0] = {q, face, side};
                    return 1;
                }
                if (l >= (solid && side <= 0 ? search : far)) continue;
                if (side <= 0) { if ((solid || !m) && l < deep) { deep = l; dq = q; dn = face; } continue; }
                V n = l > 1e-6f && (!solid || z) ? d/l : face;
                if (z >= 4) { int o = w.feat[f].e[z-4]; const Edge &y = w.edge[o < 0 ? ~o : o]; V a = y.n0+y.n1; if (dot(n, a) < .5f*len2(a)-2e-3f) continue; }
                else if (z && dot(n, w.vert[w.feat[f].v[z-1]].n) < .3f) continue;
                Touch c{q, n, l-radius};
                int j = 0;
                while (j < m && dot(out[j].n, n) < .9f) j++;
                if (j == m) { if (m < 3) m++; else { j = 0; for (int i = 1; i < 3; i++) if (out[i].sep > out[j].sep) j = i; if (out[j].sep <= c.sep) continue; } }
                else if (out[j].sep <= c.sep) continue;
                out[j] = c;
                if constexpr (!solid) if (m == 3) {
                    const float b = fminf(far, fmaxf(fmaxf(out[0].sep, out[1].sep), out[2].sep)+radius+1e-6f);
                    bound2 = b*b;
                }
            }
        }
    }
    bool closest = !m;
    if constexpr (solid) {
        closest = true;
        for (int j = 0; j < m; j++) closest &= deep < out[j].sep;
    }
    if (closest && deep < DEPTH && inside(w, root, p)) { out[0] = {dq, dn, -deep-radius}; m = 1; }
    return m;
}
D int crossing(const World &w, int root, V p0, V p1, float radius, float reach, Touch *out, float *where, const uint8_t *tri_cmask, const uint8_t *node_cmask) {
    if (!node_cmask[root]) return 0;
    int stack[STACK], top = 0, m = 0;
    const float far = radius+reach, far2 = far*far;
    V lo = vmin(p0, p1)-v3(far), hi = vmax(p0, p1)+v3(far), d1 = p1-p0;
    float l1 = len2(d1);
    stack[top++] = root;
    while (top) {
        const int nid = stack[--top];
        const Node &k = w.node[nid];
        const uint8_t nm = node_cmask[nid];
        for (int g = 0; g < 4; g++) {
            if (!(nm & (1u << g)) || k.lo[0][g] > hi.x || k.hi[0][g] < lo.x || k.lo[1][g] > hi.y || k.hi[1][g] < lo.y || k.lo[2][g] > hi.z || k.hi[2][g] < lo.z) continue;
            if (!k.count[g]) { if (top < STACK) stack[top++] = k.child[g]; continue; }
            for (int f = k.child[g], z = f+k.count[g]; f < z; f++) {
                const uint8_t tm = tri_cmask[f];
                if (!tm) continue;
                for (int u = 0; u < 3; u++) if (tm & (1u << u)) {
                    int o = w.feat[f].e[u];
                    const Edge &y = w.edge[o];
                    V d2 = y.b-y.a, r = p0-y.a;
                    float l2 = len2(d2), b = dot(d1, d2), c = dot(d1, r), e = dot(d2, r), det = l1*l2-b*b;
                    if (det < 1e-3f*l1*l2) continue;
                    float us = b*e-c*l2, ut = l1*e-b*c;
                    if (us <= 0.f || us >= det || ut < 0.f || ut > det) continue;
                    float inv_d = 1.f/det, s = us*inv_d, t = ut*inv_d;
                    V q = y.a+d2*t, n = p0+d1*s-q;
                    float l2n = len2(n);
                    if (l2n >= far2 || l2n < 1e-12f) continue;
                    float inv_l = rsqrtf(l2n), l = l2n*inv_l;
                    n = n*inv_l;
                    V a = y.n0+y.n1;
                    if (dot(n, a) < .5f*len2(a)-2e-3f) continue;
                    int j = 0;
                    while (j < m && !(fabsf(where[j]-s)*sqrtf(l1) < .001f && dot(out[j].n, n) > .8f)) j++;
                    if (j == m) { if (m < 2) m++; else { j = out[0].sep > out[1].sep ? 0 : 1; if (out[j].sep <= l-radius) continue; } }
                    else if (out[j].sep <= l-radius) continue;
                    out[j] = {q, n, l-radius}; where[j] = s;
                }
            }
        }
    }
    return m;
}
