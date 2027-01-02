// Thin walls with a shape of their own (cups, boxes): the solver's preconditioner for them. Included by soft_tick.h; engine/shell.py has the same for the shape at rest.
//
// Along itself a wall is a hundred thousand times stiffer than its nodes are heavy. So the solver gets the factor of the wall's own matrix (mass + what stretching and bending answer), block-tridiagonal: a block (SLot)
// is a belt of nodes that has to do only with the belts before and after it. The factor of the shape at rest is shared by all copies and turns with the wall. A wall that is dented farther than STALE gets one
// of its own, made from where its nodes are (`kept`), and keeps it until it has moved as far again. It only decides how many rounds the solver needs, not what comes out.
constexpr float STALE = .0004f;                          // m: a factor is good for as long as no node is farther from where it was made for

D int wide4(int n) { return (3*n+3)/4; }                 // the numbers of n nodes, in float4
struct SPlace { int m, d, f, n, wd, wf, wn; };           // of a block: its rows; where in the factor its three parts begin (rows of own by own, own by before, own by after), and how long a row is in each, in float4
D SPlace place_of(const SLot *lot, const SLot &l) {
    SPlace p; p.m = 3*l.n; p.wd = wide4(l.n); p.wf = l.prev < 0 ? 0 : wide4(lot[l.prev].n); p.wn = l.next < 0 ? 0 : wide4(lot[l.next].n);
    p.d = l.at; p.f = p.d+p.m*p.wd; p.n = p.f+p.m*p.wf;
    return p;
}
D float along(const float4 *a, const float4 *b, int n) { float s = 0; for (int i = 0; i < n; i++) { const float4 x = a[i], y = b[i]; s += x.x*y.x+x.y*y.y+x.z*y.z+x.w*y.w; } return s; }

// The turn that brings b nearest to a, from the sum of a b' (Horn: the longest axis of a 4 x 4 matrix; Jacobi).
D Q turn_of(const float *S) {
    float A[4][4] = {{S[0]+S[4]+S[8], S[7]-S[5], S[2]-S[6], S[3]-S[1]}, {0, S[0]-S[4]-S[8], S[1]+S[3], S[2]+S[6]}, {0, 0, S[4]-S[0]-S[8], S[5]+S[7]}, {0, 0, 0, S[8]-S[0]-S[4]}}, U[4][4] = {};
    for (int i = 0; i < 4; i++) { U[i][i] = 1; for (int j = 0; j < i; j++) A[i][j] = A[j][i]; }
    for (int round = 0; round < 8; round++) for (int p = 0; p < 3; p++) for (int q = p+1; q < 4; q++) {
        if (fabsf(A[p][q]) <= 1e-9f*(fabsf(A[p][p])+fabsf(A[q][q]))) continue;
        const float z = (A[q][q]-A[p][p])/(2*A[p][q]), t = copysignf(1.f, z)/(fabsf(z)+sqrtf(z*z+1)), c = 1/sqrtf(t*t+1), s = t*c;
        for (int k = 0; k < 4; k++) { const float x = A[k][p], y = A[k][q]; A[k][p] = c*x-s*y; A[k][q] = s*x+c*y; }
        for (int k = 0; k < 4; k++) { const float x = A[p][k], y = A[q][k]; A[p][k] = c*x-s*y; A[q][k] = s*x+c*y; }
        for (int k = 0; k < 4; k++) { const float x = U[k][p], y = U[k][q]; U[k][p] = c*x-s*y; U[k][q] = s*x+c*y; }
    }
    int b = 0; for (int i = 1; i < 4; i++) if (A[i][i] > A[b][b]) b = i;
    return unit(Q{U[1][b], U[2][b], U[3][b], U[0][b]});
}
// How a wall is turned against the shape `from`, and how far its farthest node is from there.
template<class F> D float turned(SoftShared &c, const Soft &o, const SWall &w, const D3 *x, F &&from, Q &q) {
    float S[16] = {}; const V zero = from(w.from);
    for (int i = w.from+threadIdx.x; i < w.to; i += THREADS) {
        const V a = x[i]-x[w.from], b = from(i)-zero; const float m = o.node[i].area;
        S[0] += m*a.x*b.x; S[1] += m*a.x*b.y; S[2] += m*a.x*b.z; S[3] += m*a.y*b.x; S[4] += m*a.y*b.y; S[5] += m*a.y*b.z; S[6] += m*a.z*b.x; S[7] += m*a.z*b.y; S[8] += m*a.z*b.z;
        S[9] += m*a.x; S[10] += m*a.y; S[11] += m*a.z; S[12] += m*b.x; S[13] += m*b.y; S[14] += m*b.z; S[15] += m;
    }
    add_up(c, S, 16);
    const V a = v3(S[9], S[10], S[11])/S[15], b = v3(S[12], S[13], S[14])/S[15];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) S[3*i+j] -= S[9+i]*S[12+j]/S[15];
    q = turn_of(S);
    float far[1] = {0};
    for (int i = w.from+threadIdx.x; i < w.to; i += THREADS) far[0] = fminf(far[0], -len((x[i]-x[w.from])-a-rot(q, from(i)-zero-b)));
    least(c, far, 1);
    return -far[0];
}
// The matrix of a wall as it is at `kept`, into the room of its factor: each node its own three rows.
D void shell_matrix(const Soft &o, const SWall &w, const STriNow *tn, const SHingeNow *hn, float4 *room, float h) {
    float *F = (float *)room;
    for (int i = w.from+threadIdx.x; i < w.to; i += THREADS) {
        const int own = o.seat[2*i], at = o.seat[2*i+1]; const SLot &l = o.lot[own]; const SPlace p = place_of(o.lot, l);
        for (int a = 0; a < 3; a++) {
            for (int j = 0; j < p.wd; j++) room[p.d+(3*at+a)*p.wd+j] = make_float4(0, 0, 0, 0);
            for (int j = 0; j < p.wf; j++) room[p.f+(3*at+a)*p.wf+j] = make_float4(0, 0, 0, 0);
            for (int j = 0; j < p.wn; j++) room[p.n+(3*at+a)*p.wn+j] = make_float4(0, 0, 0, 0);
        }
        auto add = [&](int k, V x, V y, V z) {           // what a movement of node k does to this one
            const int b = o.seat[2*k], j = 3*o.seat[2*k+1];
            if (b != own && b != l.prev) return;
            const int from = 4*(b == own ? p.d : p.f), wide = 4*(b == own ? p.wd : p.wf);
            float *r = F+from+3*at*wide+j;
            r[0] += x.x; r[1] += x.y; r[2] += x.z; r += wide; r[0] += y.x; r[1] += y.y; r[2] += y.z; r += wide; r[0] += z.x; r[1] += z.y; r[2] += z.z;
        };
        const float m = o.node[i].mass; add(i, v3(m, 0, 0), v3(0, m, 0), v3(0, 0, m));
        for (int j = o.tri_first[i]; j < o.tri_first[i+1]; j++) {
            const int z = o.tri_of[j]&3; const STri &t = o.tri[o.tri_of[j]>>2]; const STriNow &y = tn[o.tri_of[j]>>2]; const Stuff &q = o.stuff[t.stuff];
            for (int k = 0; k < 3; k++) { V r[3]; pull_of(t, y, q, z, k, h, r); add(t.v[k], r[0], r[1], r[2]); }
        }
        for (int j = o.hinge_first[i]; j < o.hinge_first[i+1]; j++) {
            const SHinge &g = o.hinge[o.hinge_of[j]>>2]; const V mine = hn[o.hinge_of[j]>>2].g[o.hinge_of[j]&3]*answers(o.stuff[g.stuff], h);
            for (int k = -1; k < 4; k++) {
                const int z = k < 0 ? o.hinge_of[j]>>2 : g.near[k]; if (z < 0) continue;
                const float s = k < 0 ? g.k : g.by[k];
                for (int u = 0; u < 4; u++) { const V e = hn[z].g[u]*s; add(o.hinge[z].v[u], e*mine.x, e*mine.y, e*mine.z); }
            }
        }
    }
    meet();
}
D M3 at33(const float *a, int wide) { return {v3(a[0], a[1], a[2]), v3(a[wide], a[wide+1], a[wide+2]), v3(a[2*wide], a[2*wide+1], a[2*wide+2])}; }
D void to33(float *a, int wide, V x, V y, V z) { a[0] = x.x; a[1] = x.y; a[2] = x.z; a += wide; a[0] = y.x; a[1] = y.y; a[2] = y.z; a += wide; a[0] = z.x; a[1] = z.y; a[2] = z.z; }
// Lower-triangular Cholesky inverse L^-1 of a symmetric 3x3 block, with pivot floor.
D M3 chol3_inv(const M3 &a, float least = 0.f) {
    const float x0 = a.a.x, x1 = .5f*(a.a.y+a.b.x), x2 = .5f*(a.a.z+a.c.x);
    const float x3 = a.b.y, x4 = .5f*(a.b.z+a.c.y), x5 = a.c.z;
    const float d0 = rsqrtf(fmaxf(x0, fmaxf(least, 1e-30f))), l10 = x1*d0, l20 = x2*d0;
    const float d1 = rsqrtf(fmaxf(x3-l10*l10, fmaxf(least, fmaxf(1e-6f*x3, 1e-30f)))), l21 = (x4-l10*l20)*d1;
    const float d2 = rsqrtf(fmaxf(x5-l20*l20-l21*l21, fmaxf(least, fmaxf(1e-6f*x5, 1e-30f)))), q = -d1*l10*d0;
    return {{d0, 0, 0}, {q, d1, 0}, {-d2*(l20*d0+l21*q), -d2*l21*d1, d2}};
}
D void inverted_spd(const float *a, float *r, float least = 0.f) {
    const M3 L = chol3_inv({v3(a[0], a[1], a[2]), v3(a[1], a[3], a[4]), v3(a[2], a[4], a[5])}, least);
    r[0] = L.a.x*L.a.x+L.b.x*L.b.x+L.c.x*L.c.x; r[1] = L.b.x*L.b.y+L.c.x*L.c.y; r[2] = L.c.x*L.c.z;
    r[3] = L.b.y*L.b.y+L.c.y*L.c.y; r[4] = L.c.y*L.c.z; r[5] = L.c.z*L.c.z;
}
// Its factor, in place: 3x3 block Cholesky A = L L^T -> L^-1 -> A^-1 = L^-T L^-1 (guaranteed SPD).
D void shell_factor(const SLot *lot, int from, int to, float4 *room) {
    const int tid = threadIdx.x; float *F = (float *)room;
    for (int b = from; b < to; b++) {
        const SLot &l = lot[b]; const SPlace p = place_of(lot, l); const int m = p.m, wd = 4*p.wd, n = l.n;
        float *A = F+4*p.d;
        if (l.prev >= 0) {
            const SPlace q = place_of(lot, lot[l.prev]); const int wf = 4*p.wf, wn = 4*q.wn; float *E = F+4*p.f, *N = F+4*q.n;
            for (int k = tid; k < m*q.m; k += THREADS) { const int c = k/q.m, j = k%q.m; N[j*wn+c] = along(room+p.f+c*p.wf, room+q.d+j*q.wd, p.wf); }
            meet();
            for (int k = tid; k < m*m; k += THREADS) { const int d = k/m, c = k%m; float s = 0; for (int j = 0; j < q.m; j++) s += N[j*wn+c]*E[d*wf+j]; A[d*wd+c] -= s; }
            meet();
            for (int k = tid; k < m*q.m; k += THREADS) { const int c = k/q.m, j = k%q.m; E[c*wf+j] = N[j*wn+c]; }
        }
        for (int k = tid; k < m*m; k += THREADS) { const int i = k/m, j = k%m; if (i > j) A[i*wd+j] = .5f*(A[i*wd+j]+A[j*wd+i]); }
        meet();
        for (int e = 0; e < n; e++) {
            const M3 a = at33(A+3*e*wd+3*e, wd);
            const M3 Li = chol3_inv(a, fmaxf(1e-9f, 1e-6f*(fabsf(a.a.x)+fabsf(a.b.y)+fabsf(a.c.z)))), LiT = flip(Li);
            meet();
            for (int i = e+tid; i < n; i += THREADS) {
                if (i == e) to33(A+3*e*wd+3*e, wd, Li.a, Li.b, Li.c);
                else { const M3 L = at33(A+3*i*wd+3*e, wd)*LiT; to33(A+3*i*wd+3*e, wd, L.a, L.b, L.c); }
            }
            meet();
            const int rem = n-e-1;
            for (int k = tid; k < rem*rem; k += THREADS) {
                const int i = e+1+k/rem, j = e+1+k%rem; if (i < j) continue;
                const M3 Z = at33(A+3*i*wd+3*j, wd)-at33(A+3*i*wd+3*e, wd)*flip(at33(A+3*j*wd+3*e, wd));
                to33(A+3*i*wd+3*j, wd, Z.a, Z.b, Z.c);
            }
            meet();
        }
        for (int j = tid; j < n-1; j += THREADS) {
            const M3 Djj = at33(A+3*j*wd+3*j, wd);
            for (int i = j+1; i < n; i++) {
                M3 S = at33(A+3*i*wd+3*j, wd)*Djj;
                for (int k = j+1; k < i; k++) S = S+at33(A+3*i*wd+3*k, wd)*at33(A+3*j*wd+3*k, wd);
                const M3 R = at33(A+3*i*wd+3*i, wd)*M3{-S.a, -S.b, -S.c};
                to33(A+3*j*wd+3*i, wd, R.a, R.b, R.c);
            }
        }
        meet();
        for (int k = tid; k < n*n; k += THREADS) {
            const int i = k/n, j = k%n; if (i <= j) continue;
            M3 S = {};
            for (int u = i; u < n; u++) S = S+flip(at33(A+3*i*wd+3*u, wd))*at33(A+3*j*wd+3*u, wd);
            to33(A+3*i*wd+3*j, wd, S.a, S.b, S.c);
        }
        meet();
        for (int i = tid; i < n; i += THREADS) {
            M3 S = {};
            for (int u = i; u < n; u++) { const M3 U = at33(A+3*i*wd+3*u, wd); S = S+flip(U)*U; }
            to33(A+3*i*wd+3*i, wd, S.a, S.b, S.c);
        }
        meet();
        for (int k = tid; k < m*m; k += THREADS) { const int i = k/m, j = k%m; if (i < j) A[i*wd+j] = A[j*wd+i]; }
        meet();
    }
}
// At the beginning of a substep: how every wall lies, and which factor it goes with.
__device__ __noinline__ void shell_ready(SoftShared &c, const Soft &o, int en, float h, float nominal) {
    const SoftHere H{o, size_t(en)}; const D3 *x = H.x(); D3 *kept = H.of(o.kept, o.n); SWallNow *now = H.of(o.wall_now, o.nwall); STriNow *tn = H.of(o.t, o.ntri); SHingeNow *hn = H.of(o.h, o.nhinge);
    const int tid = threadIdx.x;
    meet();
    // factor0 is shared at the nominal step only. Refined steps use a
    // private factor, invalidated on restore and whenever the step changes.
    const bool refined = h != nominal, changed = o.factor_step[en] != h;
    for (int k = 0; k < o.nwall; k++) {
        const SWall &w = o.wall[k]; Q q; bool bent = now[k].bent, make = bent && (now[k].stale || changed);
        auto rest = [&](int i) { return o.node[i].flat; };
        auto last = [&](int i) { return kept[i]-kept[w.from]; };
        float far = bent ? turned(c, o, w, x, last, q) : turned(c, o, w, x, rest, q);
        if (!refined && (far > STALE || changed) && bent) { Q p; if (turned(c, o, w, x, rest, p) <= .5f*STALE) { bent = make = false; far = 0; q = p; } }
        if (far > STALE || (refined && !bent)) {
            for (int i = w.from+tid; i < w.to; i += THREADS) kept[i] = x[i];
            bent = make = true; q = Q{0, 0, 0, 1};
            meet();
        }
        if (make) {
            for (int i = w.tri+tid; i < w.tris; i += THREADS) stretched(o.tri[i], o.stuff[o.tri[i].stuff], kept, nullptr, h, tn[i]);
            for (int i = w.hinge+tid; i < w.hinges; i += THREADS) opened(o.hinge[i], kept, 0, hn[i]);
            meet();
            float4 *room = H.of(o.factor, o.nfactor);
            shell_matrix(o, w, tn, hn, room, h);
            shell_factor(o.lot, w.lot, w.lots, room);
        }
        meet();
        ONCE now[k] = {q, bent, 0};
        meet();
    }
    ONCE o.factor_step[en] = h;
    meet();
}
// In every round of the solver: q = what the walls answer to r. Returns this thread's part of r q, of all nodes.
__device__ __noinline__ float shell_answer(const Soft &o, int en, const float4 *r, float4 *q) {
    const SoftHere H{o, size_t(en)}; const SWallNow *now = H.of(o.wall_now, o.nwall); const float4 *own = H.of(o.factor, o.nfactor); float4 *y4 = H.of(o.sweep, 2*o.nsweep), *z4 = y4+o.nsweep; float *y = (float *)y4, *z = (float *)z4;
    const int tid = threadIdx.x;
    meet();
    for (int i = tid; i < o.n; i += THREADS) if (o.seat[2*i] >= 0) {
        const SLot &l = o.lot[o.seat[2*i]]; const V a = irot(now[l.wall].q, v3(r[i])); float *to = y+4*l.sweep+3*o.seat[2*i+1];
        to[0] = a.x; to[1] = a.y; to[2] = a.z;
    }
    meet();
    for (int s = 1; s < o.nstage; s++) {
        for (int k = o.stage[s]+tid; k < o.stage[s+1]; k += THREADS) {
            const SLot &l = o.lot[o.line[k]>>10]; const int i = o.line[k]&1023; const SPlace p = place_of(o.lot, l);
            y[4*l.sweep+i] -= along((now[l.wall].bent ? own : o.factor0)+p.f+i*p.wf, y4+o.lot[l.prev].sweep, p.wf);
        }
        meet();
    }
    for (int s = o.nstage-1; s >= 0; s--) {
        for (int k = o.stage[s]+tid; k < o.stage[s+1]; k += THREADS) {
            const SLot &l = o.lot[o.line[k]>>10]; const int i = o.line[k]&1023; const SPlace p = place_of(o.lot, l); const float4 *F = now[l.wall].bent ? own : o.factor0;
            float a = along(F+p.d+i*p.wd, y4+l.sweep, p.wd);
            if (l.next >= 0) a -= along(F+p.n+i*p.wn, z4+o.lot[l.next].sweep, p.wn);
            z[4*l.sweep+i] = a;
        }
        meet();
    }
    float sum = 0;
    for (int i = tid; i < o.n; i += THREADS) {
        if (o.seat[2*i] >= 0) { const SLot &l = o.lot[o.seat[2*i]]; const float *a = z+4*l.sweep+3*o.seat[2*i+1]; q[i] = f4(rot(now[l.wall].q, v3(a[0], a[1], a[2]))); }
        sum += dot(v3(r[i]), v3(q[i]));
    }
    return sum;
}
