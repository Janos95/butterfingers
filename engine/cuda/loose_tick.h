// What grains and liquids have in common: the threads of a copy, sums over them, and the rigid things that take part in a solve. Included by grain_tick.h and liquid_tick.h.

struct LooseBody { int body, kind; M3 I, J; float m, im, mg, ig; V axis; };

D V moved(const Shared &s, const EnvView &e, const LooseBody &m, const Push &u, int b, V r) {
    if (m.kind == 0) return u.v+cross(u.w, r);
    if (m.kind == 1) return cross(m.axis*u.g, r);
    if (m.kind == 2) return m.axis*u.g;
    if (s.bkind[b] == GRIPPER) return u.v+cross(u.w, r)+s.kin[b].axis*u.g;
    const Ride &z = e.arm[s.bhand[b] >> 3].ride[(s.bhand[b] & 7)-1];
    return z.vv*u.v+z.vw*u.w+z.sv*u.s+cross(z.wv*u.v+z.ww*u.w+z.sw*u.s, r);
}
D void feels(const Shared &s, const EnvView &e, const LooseBody &m, int b, V r, V j, Push &f) {
    if (m.kind == 0) { f.v += j; f.w += cross(r, j); return; }
    if (m.kind == 1) { f.g += dot(m.axis, cross(r, j)); return; }
    if (m.kind == 2) { f.g += dot(m.axis, j); return; }
    if (s.bkind[b] == GRIPPER) { f.v += j; f.w += cross(r, j); f.g += dot(s.kin[b].axis, j); return; }
    V a, t; f.s += felt_v(s, e, b, r, j, a, t); f.v += a; f.w += t;
}
D Push light(const LooseBody &m, const Push &f) { return {f.v*m.im, m.J*f.w, f.g*m.ig, m.kind == 3 ? f.s/ELBOW : 0}; }
D Push heavy(const LooseBody &m, const Push &u) { return {u.v*m.m, m.I*u.w, u.g*m.mg, m.kind == 3 ? u.s*ELBOW : 0}; }
D float dot(const Push &a, const Push &b) { return dot(a.v, b.v)+dot(a.w, b.w)+a.g*b.g+a.s*b.s; }
D Push plus(const Push &a, const Push &b, float k) { return {a.v+b.v*k, a.w+b.w*k, a.g+b.g*k, a.s+b.s*k}; }
D void fold(const Push &a, float *x) { x[0] = a.v.x; x[1] = a.v.y; x[2] = a.v.z; x[3] = a.w.x; x[4] = a.w.y; x[5] = a.w.z; x[6] = a.g; x[7] = a.s; }
D Push unfold(const float *x) { return {v3(x[0], x[1], x[2]), v3(x[3], x[4], x[5]), x[6], x[7]}; }
D int carrier(const Shared &s, const Params &P, int b) {
    const uint8_t k = s.bkind[b];
    return k == GRIPPER ? P.hand[s.bhand[b]] : k == LINK ? (s.bhand[b] ? P.hand[s.bhand[b] >> 3] : 0) : k == FREE || k == HINGE || k == SLIDE ? b : 0;
}

constexpr int CREW = 256;                               // 128 threads of the tick + 128 helpers; allows 255 regs/thread without spilling the shared rigid core
struct Crew {
    int job, next, nmove, mover[MAX_BODY]; LooseBody mv[MOVERS];
    Push r[MOVERS], p[MOVERS], q[MOVERS], d[MOVERS], z[MOVERS];
    float red[CREW/32][3+8*MOVERS], pre[MOVERS][36]; int scan[CREW+1];
    float rz, alpha, few, down; bool go, done, calm;
};
enum { LOOK, BEGIN, SOLVE, MOVE, LEAVE };                // jobs
D void together() { __nvvm_barrier_sync_cnt(1, CREW); }     // all threads of the block; __syncthreads is for the 128 of the rigid part alone
#define FIRST if (threadIdx.x == 0)
#define EACH(i, n) for (int i = threadIdx.x; i < (n); i += CREW)

D void sum_up(Crew &c, float *x, int n) {                // of all threads, always in the same order
    const int lane = threadIdx.x&31, warp = threadIdx.x>>5;
    for (int k = 0; k < n; k++) {
        float y = x[k];
        for (int o = 16; o > 0; o >>= 1) y += __shfl_down_sync(0xffffffff, y, o);
        if (!lane) c.red[warp][k] = y;
    }
    together();
    for (int k = 0; k < n; k++) { x[k] = 0; for (int w = 0; w < CREW/32; w++) x[k] += c.red[w][k]; }
    together();
}
D int places(Crew &c, int *a, int n) {                   // numbers become places in a list; gives their sum
    const int part = (n+CREW-1)/CREW, from = min(int(threadIdx.x)*part, n), to = min(from+part, n);
    int sum = 0;
    for (int i = from; i < to; i++) sum += a[i];
    c.scan[threadIdx.x] = sum;
    together();
    FIRST { int t = 0; for (int i = 0; i < CREW; i++) { const int k = c.scan[i]; c.scan[i] = t; t += k; } c.scan[CREW] = t; }
    together();
    int at = c.scan[threadIdx.x];
    for (int i = from; i < to; i++) { const int k = a[i]; a[i] = at; at += k; }
    const int all = c.scan[CREW];
    together();
    return all;
}
// ---- Rigid things that take part: local grain and liquid coordinates, including moments
D void twists(const Shared &s, const EnvView &e, const LooseBody &m, int b, V t, Push &f) {        // a moment t on body b
    if (m.kind == 0 || (m.kind == 3 && s.bkind[b] == GRIPPER)) f.w += t;
    else if (m.kind == 1) f.g += dot(m.axis, t);
    else if (m.kind == 3) { const Ride &z = e.arm[s.bhand[b] >> 3].ride[(s.bhand[b] & 7)-1]; f.v += times(z.wv, t); f.w += times(z.ww, t); f.s += dot(z.sw, t); }
}
D V turns_v(const Shared &s, const EnvView &e, int b) {
    const uint8_t k = s.bkind[b];
    if (k == STATIC) return v3(0);
    if (k == GRIPPER) return s.hw[s.bhand[b]];
    if (k == LINK && s.bhand[b]) { const Ride &z = e.arm[s.bhand[b] >> 3].ride[(s.bhand[b] & 7)-1]; const int g = s.bhand[b] >> 3; return z.wv*s.hv[g]+z.ww*s.hw[g]+z.sw*s.swing[g]; }
    return s.kin[b].w;
}
D V turned_by(const Shared &s, const EnvView &e, const LooseBody &m, const Push &u, int b) {
    if (m.kind == 0 || (m.kind == 3 && s.bkind[b] == GRIPPER)) return u.w;
    if (m.kind == 1) return m.axis*u.g;
    if (m.kind == 3) { const Ride &z = e.arm[s.bhand[b] >> 3].ride[(s.bhand[b] & 7)-1]; return z.wv*u.v+z.ww*u.w+z.sw*u.s; }
    return v3(0);
}
D void alter(Shared &s, const Body *body, EnvView &e, const LooseBody &m, const Push &j) {         // a push on it as a whole
    if (body[m.body].tie) {
        if (m.kind == 0) shove(s, body, e, m.body, j.v, j.w); else m.kind == 1 ? shove(s, body, e, m.body, v3(0), m.axis*j.g) : shove(s, body, e, m.body, m.axis*j.g, v3(0));
        return;
    }
    const Push d = light(m, j);
    if (m.kind == 3) {
        const int g = body[m.body].hand;
        s.hv[g] += d.v; s.hw[g] += d.w; s.gapv[g] += d.g; s.swing[g] += d.s;
    } else {
        Kin &k = s.kin[m.body];
        if (!m.kind) { k.v += d.v; k.w += d.w; }
        else (m.kind == 1 ? k.w : k.v) += m.axis*d.g;
    }
}
D void factor8(float *a) {                               // Cholesky, in place, lower part
    auto at = [&](int i, int j) -> float & { return a[i*(i+1)/2+j]; };
    for (int i = 0; i < 8; i++) for (int j = 0; j <= i; j++) {
        float x = at(i, j);
        for (int k = 0; k < j; k++) x -= at(i, k)*at(j, k);
        at(i, j) = i == j ? sqrtf(fmaxf(x, 1e-12f)) : x/at(j, j);
    }
}
template<int N> D void solved(const float *a, float *x) {
    for (int i = 0; i < N; i++) { for (int k = 0; k < i; k++) x[i] -= a[i*(i+1)/2+k]*x[k]; x[i] /= a[i*(i+1)/2+i]; }
    for (int i = N; i--;) { for (int k = i+1; k < N; k++) x[i] -= a[k*(k+1)/2+i]*x[k]; x[i] /= a[i*(i+1)/2+i]; }
}
D Push eased(const float *a, const Push &r) { float x[8]; fold(r, x); solved<8>(a, x); return unfold(x); }
D void enlist(Shared &s, Crew &c, const World &w, const Push *push) {        // who takes part: whoever was pushed the last time. Others are added by setting c.mover of their carrier
    FIRST { c.nmove = 0; c.done = false; for (int b = 0; b < MAX_BODY; b++) c.mover[b] = b && b < w.nb && len2(push[b].v)+len2(push[b].w)+fabsf(push[b].g)+fabsf(push[b].s) > 0; }
    together();
}
D void enlisted(Shared &s, Crew &c, const Body *body, EnvView &e, const Params &P, Push *push) {
    FIRST for (int b = 0; b < MAX_BODY; b++) {
        const bool in = c.mover[b];
        c.mover[b] = -1;
        if (!in) { push[b] = {}; continue; }
        if (c.nmove == MOVERS) { s.overflow |= 64; push[b] = {}; continue; }
        const Body &q = body[b]; const Kin &k = s.kin[b]; LooseBody &m = c.mv[c.nmove];
        m = {}; m.body = b;
        if (q.kind == HINGE || q.kind == SLIDE) { m.kind = q.kind == HINGE ? 1 : 2; m.axis = q.axis; m.ig = q.invI.a.x; m.mg = 1/m.ig; }
        else {
            m.kind = q.kind == GRIPPER ? 3 : 0; m.im = q.invm; m.m = 1/m.im; m.J = k.I; m.I = rotated(q.I, e.dyn[b].q);
            if (m.kind == 3) { m.ig = P.invm_gap; m.mg = 1/m.ig; }
        }
        c.mover[b] = c.nmove++;
        alter(s, body, e, m, push[b]);                   // last substep's push
    }
}
D void pressed(float *a, const Push &f, float k) { float y[8]; fold(f, y); for (int j = 0; j < 8; j++) for (int l = 0; l <= j; l++) a[j*(j+1)/2+l] += k*y[j]*y[l]; }      // the share of one contact in what a moving thing weighs
D void weighed(const LooseBody &M, const float *a, float *to) {           // the factor of what it weighs with all that presses on it
    const float own[8] = {M.m, M.m, M.m, 0, 0, 0, M.mg, M.kind == 3 ? ELBOW : 0};
    for (int j = 0; j < 36; j++) to[j] = a[j];
    for (int j = 0; j < 8; j++) to[j*(j+1)/2+j] += own[j];
    to[9] += M.I.a.x; to[13] += M.I.a.y; to[14] += M.I.b.y; to[18] += M.I.a.z; to[19] += M.I.b.z; to[20] += M.I.c.z;
    for (int j = 0; j < 8; j++) if (to[j*(j+1)/2+j] <= 0) to[j*(j+1)/2+j] = 1;
    factor8(to);
}
// For the threads of the tick: calls the others, and all do the job together.
template<class C, class O> __device__ __noinline__ void loose_do(int job, Shared &s, C &c, const O &o, int en, const World &w, const Body *body, EnvView &e, const Params &P, float h, const uint8_t *tri_cmask, const uint8_t *node_cmask) {
    sync128();
    FIRST c.job = job;
    together();
    loose_part(job, s, c, o, en, w, body, e, P, h, tri_cmask, node_cmask);
}
