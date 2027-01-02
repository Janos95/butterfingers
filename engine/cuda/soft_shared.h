#pragma once
#include "mover.h"
#include "geom_helpers.h"

constexpr float PINNED = 1e3f;                           // kg: a node of more stays where it is

struct SoftShared {
    float payout;
    int nmove, body[MAX_BODY], touched[MAX_BODY];
    Twist speed[MAX_BODY], load[MAX_BODY];
    float red[THREADS/32][16]; int scan[THREADS+1];
    float mass, slope, curvature, residual;
    int net_status;           // 0 pending, 1 factored, -1 failed pivot
    union { V look[MAX_SOFT]; struct { int cell[CELLS+1]; unsigned at[MAX_STRI]; }; };
    int fast, cut, next, near, nclose; short close[MAX_BODY];
    bool sheets, grid, go, pieces, patch_dirty, loaded;
};

struct SoftHere {                                        // this copy's share of everything
    const Soft &o; const size_t en;
    D SEnv &env() const { return o.env[en]; }
    template<class T> D T *of(T *all, int n) const { return all+en*n; }
    D D3 *x() const { return of(o.x, o.n); }
    D float4 *v() const { return of(o.v, o.n); }
    D float4 *imp() const { return of(o.imp, o.n); }
    D SRow *rows(int flip) const { return o.row+(2*en+flip)*o.rows; }
    D int *first() const { return of(o.first, o.nspot+2); }
};

#ifdef __CUDACC__
// All 128 threads wait for each other. Keeps CUDA 12.8 from eliding __syncwarp() before barriers.
D void whole() {
#ifdef __CUDA_ARCH__
    if (threadIdx.x < blockDim.x) __syncwarp();
#endif
}
D void meet() { whole(); __syncthreads(); }
D bool meet_or(bool p) { whole(); return __syncthreads_or(p); }
#endif

D V lever(const Shared &s, const SoftHere &H, int i, int b) {
    return H.x()[i]-d3(s.kin[b].x);
}

// Closest point of a triangle, with its shares of the three corners. True: inside, not on its rim.
D bool nearest(V a, V e1, V e2, V p, V &q, float *wb) {
    const V pa = p-a, pb = pa-e1, pc = pa-e2;
    const float d1 = dot(e1, pa), d2 = dot(e2, pa), d3 = dot(e1, pb), d4 = dot(e2, pb), d5 = dot(e1, pc), d6 = dot(e2, pc);
    if (d1 <= 0 && d2 <= 0) { wb[0] = 1; wb[1] = 0; wb[2] = 0; q = a; return false; }
    if (d3 >= 0 && d4 <= d3) { wb[0] = 0; wb[1] = 1; wb[2] = 0; q = a+e1; return false; }
    if (d6 >= 0 && d5 <= d6) { wb[0] = 0; wb[1] = 0; wb[2] = 1; q = a+e2; return false; }
    const float vc = d1*d4-d3*d2, vb = d5*d2-d1*d6, va = d3*d6-d5*d4;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { const float u = d1/(d1-d3); wb[0] = 1-u; wb[1] = u; wb[2] = 0; q = a+e1*u; return false; }
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { const float u = d2/(d2-d6); wb[0] = 1-u; wb[1] = 0; wb[2] = u; q = a+e2*u; return false; }
    if (va <= 0 && d4-d3 >= 0 && d5-d6 >= 0) { const float u = (d4-d3)/((d4-d3)+(d5-d6)); wb[0] = 0; wb[1] = 1-u; wb[2] = u; q = a+e1+(e2-e1)*u; return false; }
    const float k = 1/(va+vb+vc);
    wb[1] = vb*k; wb[2] = vc*k; wb[0] = 1-wb[1]-wb[2];
    q = a+e1*wb[1]+e2*wb[2];
    return true;
}

// The same normal and friction laws for condensation and matrix-free products.
constexpr float SLACK = .001f;                           // s: damping of a pressed surface: it pushes as it would so much later
constexpr float CUT_SPEED = .15f, CUT_PRESS = 1.2e6f;                // m/s, Pa: so fast it is drawn back, and so hard if it is held: about twice what the jaws press on cloth
constexpr float GLUED = 1e9f;
struct Meet { V n, side; float gap, area, scale, mu; };  // gap: how far apart, with what is still let out
D float presses(const Stuff &x, const Meet &r, float un, float h, float &kn) {     // a contact's impulse at the end of the substep if it closes at this speed, and how it grows
    const float reach = h+SLACK; float k, jn;
    if (r.mu < 0) {                                      // glue: pulls as well
        kn = h*h*r.area*GLUED;
        return -h*r.area*GLUED*(r.gap+un*h);
    }
    if (r.scale == 0) {                                  // goes through a sheet: see CUT_SPEED
        kn = un < CUT_SPEED ? h*r.area*CUT_PRESS/CUT_SPEED : 0;
        return kn*(CUT_SPEED-un);
    }
    if (x.core == -2) {
        // Unilateral surface penalty in Pa/m. The bricks carry the bulk strain.
        const float depth = -(r.gap+un*reach)*r.scale;
        k = depth > 0 ? x.press : 0;
        jn = h*r.area*k*fmaxf(0, depth);
    } else if (x.core < 0) {
        // Hertz contact at a rounded surface point. press = (4/3) E* sqrt(R).
        const float depth = fmaxf(0, -(r.gap+un*reach)*r.scale), a = x.press*sqrtf(depth);
        jn = h*a*depth;
        k = 1.5f*a/r.area;
    } else {
        const float deepest = (fmaxf(x.core, 0.f)+(x.half-fmaxf(x.core, 0.f))*.04f)/r.scale;    // what is in a thing already is pushed as if it were pressed flat on it, no harder
        // Resolve compression relative to the free surface. Rounding the
        // absolute gap after adding motion quantizes small changes in load.
        const float indent = (x.half - fmaxf(r.gap, deepest)*r.scale) - un*(reach*r.scale);
        jn = h*r.area*pressed(x, indent, k);
    }
    kn = h*r.area*k*r.scale*reach;
    return jn;
}
D float holds(const Stuff &x, const Meet &r, float l, float jn, float h, bool &sliding) {         // impulse sideways for each metre it is drawn aside, now that it is l
    const float firm = h*r.area*(r.mu < 0 ? GLUED : x.side), most = r.mu*jn;
    sliding = r.mu >= 0 && firm*l > most;
    return sliding ? most/l : firm;
}
D V meet(const Stuff &x, const Meet &r, V u, float h, float &jn, float &kn, float &kt, V *slip = nullptr) {      // a contact as it will be at the end of the substep, at this speed: its impulse
    const float un = dot(u, r.n);
    jn = presses(x, r, un, h, kn);
    const V to = r.side+(u-r.n*un)*h; bool sliding;
    const float l = len(to), hold = holds(x, r, l, jn, h, sliding);
    kt = jn > 0 || r.mu < 0 ? hold*h : 0;
    // At fixed normal load a saturated disk changes direction only.
    // Its radial derivative cancels the stiffness along slip. Refresh
    // the normal load itself on every Newton step and line search.
    if (slip) *slip = sliding && kt > 0 ? to*(sqrtf(kt)/l) : v3(0);
    return r.n*jn-to*hold;
}

// Packed shared-memory Cholesky fits 48 nodes per brick component.
// Any component needing PCG keeps every other component in its solve.
constexpr int SMALL_SOFT_MAX_COMP = 48;
D bool small_soft(const Soft &o) {
    if (o.bank.n) return true;
    if (!o.nb || o.foundation || o.npatch || o.nwall || o.paired || o.ring || !o.ranges) return false;
    if (o.n <= 0 || o.n > 256) return false;
    for (int i = 0; i < o.n; ) {
        const int count = o.ranges[i].y;
        if (count <= 0 || count > SMALL_SOFT_MAX_COMP) return false;
        i += count;
    }
    return true;
}
