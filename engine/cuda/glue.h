// Sheets that stick to what they lie on, and peel off (engine/soft.py, `glue`). Included by soft_tick.h.
// Each node of a sheet with glue holds on to one place: on a rigid thing, or on a triangle of another sheet. That hold is a row among the contacts: a spring in all directions, GLUED Pa/m, as if it were hard.
// It lets go by the energy that peeling takes (J/m2). A sheet that leaves its ground at the angle f within one triangle gives (N across the front, M the moment there, both for each metre of front)
//     N sin f + M f / 2 - T (1 - cos f),
// T: the pull along the ground, forwards. M presses the row of nodes behind the front on the ground and pulls at the front itself, so both are read off the holds. (Pull times opening over twice the area, as cracks
// are followed through nets, is the same for small angles only; at half a rad it sees 60 % of it.) A place whose neighbours all hold lets go by what is stored in the spring itself.
// So the force of peeling is right in a net that is much coarser than the real front.
constexpr int BOND = 2;                                  // `mate` of such a row; its `mu` is -1, then it is a spring in the solver (presses, holds)
constexpr unsigned GLUE_KEY = 1u<<30;

// Where the node takes hold, as it lies now: r is its contact with that thing.
D Bond hold_here(const Shared &s, const D3 *x, const SRow &r, float worth) {
    Bond g{}; g.body = r.body; g.worth = worth;
    const D3 p = x[r.a[0]];
    if (r.body >= 0) { g.lb = inv(s.pose[r.body], v3(p)); for (int &j : g.b) j = -1; return g; }
    V q = v3(0);
    for (int j = 0; j < 3; j++) { g.b[j] = r.b[j]; g.wb[j] = r.wb[j]; q += (x[r.b[j]]-p)*r.wb[j]; }
    g.lb.x = -dot(q, unit(cross(x[r.b[1]]-x[r.b[0]], x[r.b[2]]-x[r.b[0]])));
    return g;
}
D V upwards(const Soft &o, const D3 *x, int a) {         // from the sheet's upper side
    V m = v3(0);
    for (int k = o.tri_first[a]; k < o.tri_first[a+1]; k++) { const STri &t = o.tri[o.tri_of[k]>>2]; m += cross(x[t.v[1]]-x[t.v[0]], x[t.v[2]]-x[t.v[0]]); }
    return unit(m);
}
// The rows of all holds, behind those of contact. `now` has `n` of them. Before that: what touches takes hold, if it never did or if the glue sticks again.
__device__ __noinline__ int glue_rows(Shared &s, SoftShared &c, const SoftHere &H, const int *first, SRow *now, int n, float h) {
    const Soft &o = H.o; const D3 *x = H.x(); Bond *bond = H.of(o.bond, o.n); const int tid = threadIdx.x;
    for (int i = tid; i < o.nspot; i += THREADS) {
        if (o.spot[i].v[1] >= 0) continue;
        const int a = o.spot[i].v[0]; const Glue &g = o.glue[a]; Bond &y = bond[a];
        if (!g.side || y.body >= -1) continue;
        const bool first_time = !g.hooks && y.body == UNGLUED;
        if (!first_time && g.again <= 0) continue;
        const V up = upwards(o, x, a);
        float best = first_time ? GLUE_NEAR : 0; int k = -1;
        for (int j = first[i]; j < first[i+1]; j++) {
            const SRow &r = now[j];
            if (dot(r.n, up)*g.side > -.3f) continue;
            if (g.hooks) {
                // A hook needs pressure even at reset. Only the exposed loop face can engage.
                if (r.body >= 0 || r.area <= 0 || r.scale <= 0) continue;
                const int side = o.glue[r.b[0]].loops;
                if (!side) continue;
                const V face = unit(cross(x[r.b[1]]-x[r.b[0]], x[r.b[2]]-x[r.b[0]]));
                if (dot(r.n, face)*side < .3f) continue;
            }
            if (first_time) {
                const D3 p = x[a]; V q = v3(0);
                if (r.body >= 0) q = v3(p)-s.pose[r.body]*r.lb; else for (int z = 0; z < 3; z++) q -= (x[r.b[z]]-p)*r.wb[z];
                const float off = dot(q, r.n)-o.stuff[o.node[a].stuff].half/r.scale;
                if (off < best) { best = off; k = j; }
            } else { const float p = r.jn/(h*fmaxf(r.area, 1e-12f)); if (p > g.press && p > best) { best = p; k = j; } }
        }
        if (k >= 0) y = hold_here(s, x, now[k], first_time ? g.hold : g.again);
        else if (y.body == UNGLUED) y.body = LET_GO;
    }
    meet();
    int *place = H.of(o.fill, o.n);                      // which of the rows is this node's
    for (int i = tid; i < o.n; i += THREADS) place[i] = bond[i].body >= -1;
    meet();
    const int all = starts(c, place, o.n);
    for (int i = tid; i < o.n; i += THREADS) if (bond[i].body >= -1 && n+place[i] < o.rows) {
        const Bond &y = bond[i]; SRow &r = now[n+place[i]];
        r = {}; r.a[0] = i; r.a[1] = r.a[2] = -1; r.wa[0] = 1; r.body = y.body; r.mate = BOND; r.key = GLUE_KEY+i; r.lb = y.lb; r.area = o.node[i].area; r.scale = 1; r.mu = -1;
        for (int j = 0; j < 3; j++) { r.b[j] = y.b[j]; r.wb[j] = y.wb[j]; }
        r.n = upwards(o, x, i)*(o.glue[i].side > 0 ? -1.f : 1.f);
    }
    return all;
}
// How far the node is from the place it holds on to: `sep` off it, `side` along it.
D void glue_off(const Shared &s, const D3 *x, SRow &r) {
    const D3 p = x[r.a[0]]; V g;
    if (r.body >= 0) { const V at = s.pose[r.body]*r.lb; g = v3(0)-(d3(at)-p); r.arm = at-s.kin[r.body].x; }
    else {
        const V up = unit(cross(x[r.b[1]]-x[r.b[0]], x[r.b[2]]-x[r.b[0]]));
        g = up*-r.lb.x; for (int j = 0; j < 3; j++) g -= (x[r.b[j]]-p)*r.wb[j];
    }
    r.sep = dot(g, r.n); r.side = g-r.n*r.sep;
}
// Which holds let go now. All are asked before any does.
D void glue_ends(const SoftHere &H, SRow *row, int n, float h) {
    const Soft &o = H.o; const D3 *x = H.x(); Bond *bond = H.of(o.bond, o.n); V *was = H.of(o.was, o.n); const int tid = threadIdx.x;
    for (int i = tid; i < n; i += THREADS) { const SRow &r = row[i]; if (r.mate == BOND && r.area) bond[r.a[0]].pull = r.j*(-1/(h*r.area)); }
    meet();
    for (int k = tid; k < n; k += THREADS) {
        SRow &r = row[k];
        if (r.mate != BOND || !r.area) continue;
        const int i = r.a[0]; const Bond &y = bond[i];
        const float all = fmaxf(dot(y.pull, r.n), 0);    // Pa
        float up = 0, wide = 1, press = 0; int free = -1, behind = 0;
        for (int j = o.near_first[i]; j < o.near_first[i+1]; j++) {
            const int a = o.near[j].node; const Bond &z = bond[a];
            if (z.body < -1) { const V d = x[a]-x[i]; const float l = len(d), s = dot(d, r.n)/l; if (s > up) { up = s; wide = l; free = a; } }
            else { const float p = -dot(z.pull, r.n); if (p > 0) { press += p; behind++; } }
        }
        float gives = len2(y.pull)/(2*GLUED);
        if (free >= 0) {
            press = behind ? fminf(press/behind, all) : 0;
            const float f = asinf(fminf(up, 1)); V d = x[free]-x[i]; d -= r.n*dot(d, r.n);
            gives += wide*((all-press)*up+.5f*press*f-dot(y.pull, d)*(1-cosf(f))/fmaxf(len(d), 1e-9f));
        }
        if (gives > y.worth) r.give = 1;
    }
    meet();
    for (int i = tid; i < n; i += THREADS) {
        SRow &r = row[i];
        if (r.mate == BOND) { if (r.give > 0) { r.give = 0; r.area = 0; bond[r.a[0]].body = LET_GO; } continue; }
        const int a = r.a[0]; const Glue &g = o.glue[a];
        if (g.side && g.again > 0 && r.a[1] < 0 && bond[a].body == LET_GO && r.jn > g.press*h*r.area) was[a].x = 1e6f;      // pressed on: the next search lets it take hold
    }
}
