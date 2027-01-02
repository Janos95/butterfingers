// Arm kinematics, articulated inertia, and the coupled Newton solve.
#include "unified_iface.h"
#include "soft.h"

__device__ __noinline__ void arm_setup(Shared &s, const Body *body, EnvView &e, const Target *goals, const Params &P, int g) {
    ArmEnv &a = e.arm[g];
    const Target *told = goals+P.nhand+LINKS*g;
    const Pose base = told[0].pose;
    const V com = body[P.hand[g]].com;
    ArmMath &m = s.u.arm;
    float d[6], aim = 0;
    for (int i = 0; i < 7; i++) a.q[i] = in_range(i, a.on ? a.q[i]+a.gone[i] : told[i+1].gap, P.high);
    a.on = 1; a.turned = 0;
    Dyn &H = e.dyn[P.hand[g]];
    if (m.follow(base, P.mount, com, H.x, H.q, a.q, a.null, P.high, d, RUSH*P.dt+len(s.to[g].pose.p-s.from[g].pose.p)) > 1e-10f) {
        const V x = v3(d[0], d[1], d[2]), t = v3(d[3], d[4], d[5]);
        const float out = fmaxf(0, dot(x, H.v)+dot(t, H.w)*.25f)/(len2(x)+len2(t));
        H.x = m.at; H.q = m.turn; H.v -= x*out; H.w -= t*(out*4);
    }
    for (int i = 0; i < 7; i++) { a.by[i] = v3(m.up[i][0], m.up[i][1], m.up[i][2]); a.turn[i] = v3(m.up[i][3], m.up[i][4], m.up[i][5])*.25f; a.gone[i] = 0; }
    for (int i = 0; i < 7; i++) { a.null[i] = m.null[i]; aim += m.null[i]*(told[i+1].gap-a.q[i]); }
    s.aim[g] = clamp(aim, -.3f, .3f);
    for (int i = 0; i < LINKS; i++) {
        Dyn &x = e.dyn[P.link[LINKS*g+i]];
        if (i < 1 || i > 7) { x.x = told[i].pose.p; x.q = told[i].pose.q; x.v = x.w = v3(0); continue; }
        x.x = m.p[i-1]; x.q = m.r[i-1]; x.angle = a.q[i-1];
        x.v = x.w = v3(0);
        const int j = body[P.link[LINKS*g+i]].hand-1-g*8;
        if (j < 0) { if (P.meets[LINKS*g+i]) { const Ride rg = m.ride(i-1); x.v = rg.vv*H.v+rg.vw*H.w+rg.sv*a.swing; x.w = rg.wv*H.v+rg.ww*H.w+rg.sw*a.swing; } continue; }
        const Ride &rg = a.ride[j] = m.ride(i-1);
        x.v = rg.vv*H.v+rg.vw*H.w+rg.sv*a.swing; x.w = rg.wv*H.v+rg.ww*H.w+rg.sw*a.swing;
    }
    s.swing[g] = a.swing;
}

namespace {
// Pushes on bodies (f, t) and joints (u), as velocities. On return u
// holds the joint rate, or the reaction impulse for a held joint.
D void swing_all(const Tie *z, int n, V *f, V *t, float *u, V *v, V *w) {
    for (int i = n; i--;) {
        const Tie &c = z[i];
        if (c.up < 0 && c.give == 0) break;
        u[i] += dot(c.sv, f[i])+dot(c.sw, t[i]);
        if (!c.held) u[i] *= c.give;
        if (c.up < 0) break;
        const V g = c.held ? f[i] : f[i]-c.uv*u[i], m = c.held ? t[i] : t[i]-c.uw*u[i];
        f[c.up] += g; t[c.up] += m+cross(c.r, g);
    }
    if (z->give == 0) { v[0] = z->vv*f[0]+z->vw*t[0]; w[0] = times(z->vw, f[0])+z->ww*t[0]; }
    else { v[0] = z->sv*u[0]; w[0] = z->sw*u[0]; }
    for (int i = 1; i < n; i++) {
        const Tie &c = z[i];
        const V a = v[c.up]+cross(w[c.up], c.r), b = w[c.up];
        const float x = dot(c.uv, a)+dot(c.uw, b);
        if (c.held) { v[i] = a; w[i] = b; u[i] = x-u[i]; continue; }
        const float q = u[i]-c.give*x;
        u[i] = q;
        v[i] = a+c.sv*q; w[i] = b+c.sw*q;
    }
}

// W.r is already in generalized coordinates. The child masses contribute
// through the articulated inertia, not through another body impulse.
// Reuse the completed Newton direction as scratch for M^-1 r.
__device__ __noinline__ void tie_residual(Whole &W, const Tie *z, int n) {
    V f[MAX_TIE], t[MAX_TIE], v[MAX_TIE], w[MAX_TIE];
    float u[MAX_TIE];
    for (int i = 0; i < n; ++i) {
        const int m = z[i].body;
        f[i] = t[i] = v3(0);
        u[i] = W.free[m] == 1 && !W.still[m] ? W.r[m][0] : 0;
    }
    const int root = z->body;
    if (W.free[root] == 6) {
        const float *r = W.r[root];
        f[0] = v3(r[0],r[1],r[2]);
        t[0] = v3(r[3],r[4],r[5]);
    }
    swing_all(z,n,f,t,u,v,w);
    for (int i = 0; i < n; ++i) {
        const int m = z[i].body;
        if (W.free[m] == 1) W.d[m][0] = W.still[m] ? 0 : u[i];
        else { W.d[m][0] = len(v[i]); W.d[m][1] = len(w[i]); }
    }
}
__device__ __noinline__ void sway_(const Tie *z, int n, int at, V f, V t, float j, V *v, V *w, float *u) {
    V ff[MAX_TIE], tt[MAX_TIE];
    for (int i = 0; i < n; i++) { ff[i] = tt[i] = v3(0); u[i] = 0; }
    ff[at] = f; tt[at] = t; u[at] = j;
    swing_all(z, n, ff, tt, u, v, w);
}
}

__device__ void shove(Shared &s, const Body *body, EnvView &e, int b, V f, V t, float j) {
    const int at = body[b].root-1, n = body[b].many;
    V v[MAX_TIE], w[MAX_TIE]; float u[MAX_TIE];
    sway_(e.tie+at, n, body[b].tie-1-at, f, t, j, v, w, u);
    for (int i = 0; i < n; i++) { const Tie &c = e.tie[at+i]; Kin &k = s.kin[c.body]; k.v += v[i]; k.w += w[i]; if (c.held) e.dyn[c.body].jf += u[i]; }
}

namespace {
#include "cam.h"
#include "bit.h"
#include "screw.h"

D float shut(const Body *body, const EnvView &e, int b) {
    const Body &m = body[b];
    if (m.key < 0) return 0.f;
    return m.hold > 0 && fabsf(e.dyn[b].angle-m.at) < m.near && !(m.key && fabsf(e.dyn[m.key].angle-body[m.key].rest) > m.keyed) ? m.hold : 0.f;
}

#include "whole_tick.h"

}

__device__ __noinline__ void tie_setup(Shared &s, const Body *body, EnvView &e, int nb) {
    const int tid = threadIdx.x;
    for (int b = 1+tid; b < nb; b += THREADS) if (body[b].tie) e.tie[body[b].tie-1].body = b;
    sync128();
    for (int b = 1+tid; b < nb; b += THREADS) if (body[b].tie && body[b].tie == body[b].root) {
        Tie *z = e.tie+body[b].root-1; const int n = body[b].many;
        M3 A[MAX_TIE], B[MAX_TIE], J[MAX_TIE];
        for (int i = 0; i < n; i++) {
            Tie &c = z[i]; const Body &m = body[c.body]; const Kin &C = s.kin[c.body];
            c.up = m.on ? body[m.on].tie-body[b].root : -1;
            B[i] = {};
            if (m.kind == FREE) {
                const float k = 1/m.invm;
                A[i] = {v3(k, 0, 0), v3(0, k, 0), v3(0, 0, k)}; J[i] = rotated(m.I, e.dyn[c.body].q);
            } else A[i] = J[i] = {};
            c.sv = c.sw = v3(0); c.give = c.free = 0; if (!m.on || m.stall || m.driver || m.tooth) c.held = 0;
            if (m.on) {
                const V a = rot(e.dyn[m.on].q, m.axis);
                c.r = C.x-s.kin[m.on].x;
                if (m.slides) c.sv = a; else { c.sw = a; c.sv = cross(a, C.x-s.pose[c.body].p); }
            } else if (m.kind != FREE) (m.kind == SLIDE ? c.sv : c.sw) = m.axis;
        }
        for (int i = n; i--;) {
            Tie &c = z[i]; const Body &m = body[c.body];
            if (m.kind == FREE && !m.on) break;
            c.uv = A[i]*c.sv+B[i]*c.sw; c.uw = times(B[i], c.sv)+J[i]*c.sw;
            c.give = 1/(dot(c.sv, c.uv)+dot(c.sw, c.uw)+(m.on ? 0 : 1/m.invI.a.x));
            if (c.up < 0) break;
            if (c.held) c.give = 0;
            const M3 a = A[i]-outer(c.uv, c.uv*c.give), k = B[i]-outer(c.uv, c.uw*c.give), j = J[i]-outer(c.uw, c.uw*c.give), k2 = k-behind(a, c.r);
            A[c.up] = A[c.up]+a; B[c.up] = B[c.up]+k2; J[c.up] = even(J[c.up]+j-behind(flip(k), c.r)+before(c.r, k2));
        }
        if (z->give == 0) {
            const M3 a = inverse(even(A[0])), g = a*B[0];
            z->ww = inverse(even(J[0]-flip(B[0])*g)); z->vw = g*z->ww; z->vw = {-z->vw.a, -z->vw.b, -z->vw.c}; z->vv = even(a-z->vw*flip(g));
        } else { z->free = z->give; z->vv = outer(z->sv, z->sv*z->give); z->vw = outer(z->sv, z->sw*z->give); z->ww = outer(z->sw, z->sw*z->give); }
        for (int i = 1; i < n; i++) {
            Tie &c = z[i]; const Tie &o = z[c.up];
            const M3 k = o.vw-before(c.r, o.ww), vv = o.vv-before(c.r, flip(o.vw))+behind(k, c.r);
            const V y = vv*c.uv+k*c.uw, x = times(k, c.uv)+o.ww*c.uw;
            const float g = c.give; c.free = g+g*g*(dot(c.uv, y)+dot(c.uw, x));
            c.vv = even(vv-outer(c.sv, y*g)-outer(y*g, c.sv)+outer(c.sv, c.sv*c.free));
            c.vw = k-outer(c.sv, x*g)-outer(y*g, c.sw)+outer(c.sv, c.sw*c.free);
            c.ww = even(o.ww-outer(c.sw, x*g)-outer(x*g, c.sw)+outer(c.sw, c.sw*c.free));
        }
    }
}

__device__ __noinline__ void tie_go(Shared &s, const Body *body, EnvView &e, int nb, float h) {
    for (int b = 1+threadIdx.x; b < nb; b += THREADS) if (body[b].tie && body[b].tie == body[b].root) {
        const Tie *z = e.tie+body[b].root-1; const int n = body[b].many;
        V f[MAX_TIE], t[MAX_TIE], v[MAX_TIE], w[MAX_TIE]; float u[MAX_TIE];
        for (int i = 0; i < n; i++) {
            const Tie &c = z[i]; const Body &m = body[c.body]; const Kin &C = s.kin[c.body]; Dyn &d = e.dyn[c.body];
            u[i] = m.on ? m.stiffness*(m.spring-d.angle)*h : m.kind == FREE ? 0 : (dot(c.sv, C.v)+dot(c.sw, C.w))/m.invI.a.x;
            f[i] = t[i] = v3(0);
            if (m.kind == FREE) { f[i] = C.v*(1/m.invm); t[i] = rotated(m.I, d.q)*C.w; }
            d.jf = d.jl = 0;
        }
        swing_all(z, n, f, t, u, v, w);
        for (int i = 0; i < n; i++) { Kin &k = s.kin[z[i].body]; k.v = v[i]; k.w = w[i]; if (z[i].held) e.dyn[z[i].body].jf = u[i]; }
    }
}

__device__ void hold_on_dev(const Shared &s, const Body *body, EnvView &e, int b, float h) {
    const Body &m = body[b]; Tie &z = e.tie[m.tie-1]; const Dyn &d = e.dyn[b];
    const float cap = (m.friction+shut(body, e, b))*h, slack = m.slides ? 2e-5f : 2e-4f;
    const bool low = d.angle < m.lo+slack, high = d.angle > upper_stop(m, e)-slack;
    if (z.held) z.held = (d.jf <= cap || low) && (d.jf >= -cap || high);
    else z.held = (fabsf(d.jf) < cap || d.jl > 0) && d.angle > m.lo-slack && d.angle < upper_stop(m, e)+slack && fabsf(joint_speed(s, z, e.tie+m.root-1)) < (m.slides ? .002f : .05f);
}
__device__ void track_cam_dev(const Body &m, EnvView &e, float position) { track_cam(m, e, position); }
__device__ void bit_pressure_dev(const Shared &s, const Body &m, EnvView &e, float h) { bit_pressure(s, m, e, h); }
__device__ bool screw_contacts_dev(Shared &s, Raw *raw, const Pass &q, const Body *body, Groove &groove) { return screw_contacts(s, raw, q, body, groove); }

__device__ void whole_build_dev(WholeCtx &ctx, bool fresh, bool searched, bool tied) {
    Shared &s = *ctx.s;
    if (!fresh && !searched && !tied && !ctx.cord && !s.mechanisms && !ctx.p->seated
        && ctx.soft && !ctx.soft->bank.n && s.ext->use_pcg
        && s.whole->n && s.whole->nmine == s.nrow) return;
    ext_table_clear(s.ext);
    if (ctx.cord) { cord_pre_build(ctx); sync128(); }
    if (ctx.soft && !ctx.soft->bank.n) { large_pre_build(ctx); sync128(); }
    if (ctx.soft && !s.ext->use_pcg) { small_pre_build(ctx); sync128(); }
    if (s.mechanisms) { mech_pre_build(ctx); sync128(); }
    whole_build(s, ctx.body, *ctx.e, *ctx.p, ctx.nb, fresh, searched, tied);
}

__device__ void whole_solve_dev(WholeCtx &ctx, bool roll, bool tied, bool again) {
    for (int attempt = 0; attempt < 3; ++attempt)
        if (whole_solve(*ctx.s, ctx.body, *ctx.e, *ctx.p, ctx.nb, ctx.h, ctx.biased, again, roll, tied, attempt)) break;
}
