// The Franka that carries the hand. Its joints follow the hand, and whatever stops one of its links stops the hand.
//
// The hand is the free body the servos move. Seven joints carry it: its velocity decides those of six, the elbow's swing around the line
// from shoulder to wrist is the seventh. So every link moves as a fixed linear map of the hand's velocity and the swing, and a push on a
// link acts on both through the same map, transposed.
#pragma once
#include "physics.h"


constexpr float ELBOW = 1, ELBOW_TORQUE = 30;            // kg m2 and N m, about what the Franka's own joints have
constexpr float TURN = .03f;                             // most a joint turns in a tick: 3 rad/s, a little over what the Franka can
constexpr float RUSH = 1.5f, WHIRL = 12;                 // m/s and rad/s: a hand that is behind its command goes at most this much faster than it
constexpr float WHIP = 4;                                // m/s, so much faster than the hand's command goes no link

D float in_range(int i, float q, const float *high) {
    const float low[7] = {-2.8973f, -1.7628f, -2.8973f, -3.0718f, -2.8973f, -.0175f, -2.8973f};   // as in engine/franka.py
    return clamp(q, low[i], high[i]);
}
D V times(const M3 &m, V x) { return m.a*x.x+m.b*x.y+m.c*x.z; }   // transposed

struct ArmMath {
    V p[7], z[7], at, stood[7]; Q r[7], turn;            // origin, axis and frame of every joint; the hand's centre of mass and its rotation
    float J[6][7], up[7][6], null[7], start[7], next[7]; // hand from joints (turns times .25 m), joints from hand, joints of the swing
    double m[6][12];                                     // lives in Shared::u.arm so it adds zero per-thread stack

    D void place(const Pose &base, const Pose &mount, V com, const float *q) {
        const float DH_A[7] = {0, 0, 0, .0825f, -.0825f, 0, .088f}, DH_D[7] = {.333f, 0, .316f, 0, .384f, 0, 0}, DH_S[7] = {0, -1, 1, 1, -1, 1, 1};   // as in engine/franka.py
        Pose t = base;
        for (int i = 0; i < 7; i++) {                    // Craig: along and about x of the last frame, then along and about z of this one
            const float c = DH_S[i] == 0 ? 1 : 0;
            const float k = sqrtf(.5f);
            t.p = t*v3(DH_A[i], -DH_D[i]*DH_S[i], DH_D[i]*c);
            if (DH_S[i] != 0) t.q = t.q*Q{DH_S[i]*k, 0, 0, k};
            t.q = unit(t.q*turn_z(q[i]));
            p[i] = t.p; r[i] = t.q; z[i] = rot(t.q, v3(0, 0, 1));
        }
        at = t*(mount*com); turn = t.q*mount.q;
    }
    D static Q turn_z(float a) { return {0, 0, sinf(a/2), cosf(a/2)}; }
    D void solve(const float *before, double soft = 2e-5) {   // soft: gives way a little where the arm is stretched out
        for (int i = 0; i < 7; i++) {
            V v = cross(z[i], at-p[i]), w = z[i]*.25f;
            J[0][i] = v.x; J[1][i] = v.y; J[2][i] = v.z; J[3][i] = w.x; J[4][i] = w.y; J[5][i] = w.z;
        }
        for (int x = 0; x < 6; x++) for (int y = 0; y < 6; y++) {
            double s = x == y ? soft : 0;
            for (int i = 0; i < 7; i++) s += double(J[x][i])*J[y][i];
            m[x][y] = s; m[x][y+6] = x == y;
        }
        for (int i = 0; i < 6; i++) {
            const double g = 1/m[i][i];
            for (int y = i; y < 12; y++) m[i][y] *= g;
            for (int x = 0; x < 6; x++) if (x != i) { const double f = m[x][i]; for (int y = i; y < 12; y++) m[x][y] -= f*m[i][y]; }
        }
        for (int i = 0; i < 7; i++) for (int y = 0; y < 6; y++) { double s = 0; for (int x = 0; x < 6; x++) s += J[x][i]*m[x][y+6]; up[i][y] = float(s); }
        // The swing: the part of one joint's motion that leaves the hand where it is. The third or first joint always takes part in it.
        float best = 0;
        for (int k = 0; k < 7; k++) {
            float n[7], l = 0;
            for (int i = 0; i < 7; i++) { n[i] = i == k; for (int y = 0; y < 6; y++) n[i] -= up[i][y]*J[y][k]; l += n[i]*n[i]; }
            if (l > best*1.0001f) { best = l; for (int i = 0; i < 7; i++) null[i] = n[i]; }
        }
        float same = 0;                                  // it keeps its direction from tick to tick
        for (int i = 0; i < 7; i++) same += null[i]*before[i];
        for (int i = 0; i < 7; i++) null[i] *= (same < 0 ? -1 : 1)/sqrtf(fmaxf(best, 1e-12f));
    }
    // How far the hand (centre of mass x, rotation q) is from where these joints put it; turns times .25 m.
    D float miss(V x, Q q, float *e) const {
        V d = x-at; Q t = q*conj(turn);
        if (t.w < 0) t = {-t.x, -t.y, -t.z, -t.w};
        V v = v3(t.x, t.y, t.z); float l = len(v);
        v = v*(l > 1e-9f ? 2*atan2f(l, t.w)/l*.25f : 0);
        e[0] = d.x; e[1] = d.y; e[2] = d.z; e[3] = v.x; e[4] = v.y; e[5] = v.z;
        return len2(d)+len2(v);
    }
    // Turns the joints q until the hand is where it is, as far as their ends and their speed allow; the hand stays in reach that way.
    // Near a stretched arm a plain step overshoots, so a step that does not help is tried again, shorter. Returns the square of what is left.
    // Out of reach the nearest the arm can come may be far from where the hand was: it goes there no faster than `most` metres (or that much divided by .2 m in turns) a tick.
    D float follow(const Pose &base, const Pose &mount, V com, V x, Q hand, float *q, const float *before, const float *high, float *e, float most) {
        for (int i = 0; i < 7; i++) start[i] = q[i];
        place(base, mount, com, q);
        const V was = at; const Q faced = turn;
        for (int i = 0; i < 7; i++) stood[i] = p[i];
        float left = miss(x, hand, e);
        double soft = 2e-5;
        for (int k = 0; k < 6 && left > 1e-12f; k++) {
            solve(before, soft);
            for (int i = 0; i < 7; i++) {
                float d = 0;
                for (int y = 0; y < 6; y++) d += up[i][y]*e[y];
                next[i] = in_range(i, clamp(q[i]+d, start[i]-TURN, start[i]+TURN), high);
            }
            float f[6];
            place(base, mount, com, next);
            const float now = miss(x, hand, f);
            if (now < left) {
                left = now; soft = fmax(soft*.1, 2e-5);
                for (int i = 0; i < 7; i++) q[i] = next[i];
                for (int y = 0; y < 6; y++) e[y] = f[y];
            } else { soft *= 30; place(base, mount, com, q); }
        }
        if (left > 1e-10f) {
            float far = len(at-was); const Q t = turn*conj(faced);
            far = fmaxf(far, 2*atan2f(len(v3(t.x, t.y, t.z)), fabsf(t.w))*.2f);
            for (int i = 0; i < 7; i++) far = fmaxf(far, len(p[i]-stood[i]));
            if (far > most) {
                for (int i = 0; i < 7; i++) q[i] = start[i]+(q[i]-start[i])*(most/far);
                place(base, mount, com, q); left = miss(x, hand, e);
            }
        }
        solve(before);
        return left;
    }
    D Ride ride(int link) const {
        Ride g{};
        float *f[4] = {&g.vv.a.x, &g.vw.a.x, &g.wv.a.x, &g.ww.a.x};
        for (int i = 0; i <= link; i++) {
            const V v = cross(z[i], p[link]-p[i]), w = z[i];
            const float a[3] = {v.x, v.y, v.z}, b[3] = {w.x, w.y, w.z};
            for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) {
                f[0][3*x+y] += a[x]*up[i][y]; f[1][3*x+y] += a[x]*up[i][y+3]*.25f;
                f[2][3*x+y] += b[x]*up[i][y]; f[3][3*x+y] += b[x]*up[i][y+3]*.25f;
            }
            g.sv += v*null[i]; g.sw += w*null[i];
        }
        return g;
    }
};
