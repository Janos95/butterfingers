// The arm's joints along a path of the hand, on the processor: engine/franka.py, Arm.move and Recorded.move, for many ticks at once. The numbers of the arm come from there.
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
using std::max; using std::min;
struct M4 { double m[4][4]; };
M4 operator*(const M4 &a, const M4 &b) {
    M4 c;
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { double s = 0; for (int k = 0; k < 4; k++) s += a.m[i][k]*b.m[k][j]; c.m[i][j] = s; }
    return c;
}
M4 mat(const double *p) { M4 m; memcpy(&m, p, sizeof m); return m; }
struct Fixed { double a[7], d[7], ca[7], sa[7], low[7], most[7], tool[16], pull[2], room, hold; };      // most: what a joint turns in a tick. pull, room: how far towards its resting posture the arm goes for every metre of the hand, see PULL
void links(const Fixed &f, const double *q, M4 *out) {      // seven joints and the hand
    M4 t = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}};
    for (int i = 0; i < 7; i++) {
        const double c = cos(q[i]), s = sin(q[i]), ca = f.ca[i], sa = f.sa[i];
        out[i] = t = t*M4{{{c, -s, 0, f.a[i]}, {s*ca, c*ca, -sa, -f.d[i]*sa}, {s*sa, c*sa, ca, f.d[i]*ca}, {0, 0, 0, 1}}};
    }
    out[7] = t*mat(f.tool);
}
void within(double *dq, const double *most) {
    double k = 1;
    for (int i = 0; i < 7; i++) k = min(k, most[i]/max(fabs(dq[i]), 1e-12));
    for (int i = 0; i < 7; i++) dq[i] *= k;
}
// hold: a joint that would pass its end stays there and the others do what is left, one after the other; else it is cut off afterwards.
void reach(const Fixed &f, double *q, const M4 &want, int steps, double pull, const double *rest, const double *high, bool hold) {
    const double far[7] = {.25, .25, .25, .25, .25, .25, .25};
    for (int step = 0; step < steps; step++) {
        M4 t[8]; links(f, q, t);
        const auto &h = t[7].m, &w = want.m;
        double r[3][3], e[6], J[6][7], S[6][12];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { r[i][j] = 0; for (int k = 0; k < 3; k++) r[i][j] += w[i][k]*h[j][k]; }
        const double v[3] = {(r[2][1]-r[1][2])/2, (r[0][2]-r[2][0])/2, (r[1][0]-r[0][1])/2}, n = sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
        const double angle = atan2(n, (r[0][0]+r[1][1]+r[2][2]-1)/2), scale = n > 1e-9 ? angle/n : 1;
        double soft = 0;
        for (int i = 0; i < 3; i++) { e[i] = w[i][3]-h[i][3]; e[i+3] = v[i]*scale*.25; }
        for (double x : e) soft += x*x;
        soft = 2e-5+.5*soft;
        for (int i = 0; i < 7; i++) {
            const double z[3] = {t[i].m[0][2], t[i].m[1][2], t[i].m[2][2]}, p[3] = {h[0][3]-t[i].m[0][3], h[1][3]-t[i].m[1][3], h[2][3]-t[i].m[2][3]};
            J[0][i] = z[1]*p[2]-z[2]*p[1]; J[1][i] = z[2]*p[0]-z[0]*p[2]; J[2][i] = z[0]*p[1]-z[1]*p[0];
            for (int k = 0; k < 3; k++) J[k+3][i] = z[k]*.25;
        }
        double dq[7], side[7], end[7]; bool stuck[7] = {};
        for (int i = 0; i < 7; i++) side[i] = pull*(rest[i]-q[i])*(i%2 ? 1 : .3);
        for (int again = 0; again < 7; again++) {
            for (int x = 0; x < 6; x++) for (int y = 0; y < 6; y++) { double s = x == y ? soft : 0; for (int i = 0; i < 7; i++) if (!stuck[i]) s += J[x][i]*J[y][i]; S[x][y] = s; S[x][y+6] = x == y; }
            for (int i = 0; i < 6; i++) {                   // positive definite: no pivots
                const double g = 1/S[i][i];
                for (int y = i; y < 12; y++) S[i][y] *= g;
                for (int x = 0; x < 6; x++) if (x != i) { const double k = S[x][i]; for (int y = i; y < 12; y++) S[x][y] -= k*S[i][y]; }
            }
            double miss[6];
            for (int x = 0; x < 6; x++) { miss[x] = e[x]; for (int i = 0; i < 7; i++) miss[x] -= J[x][i]*(stuck[i] ? end[i] : side[i]); }
            for (int i = 0; i < 7; i++) {
                if (stuck[i]) { dq[i] = end[i]; continue; }
                dq[i] = side[i];
                for (int x = 0; x < 6; x++) { double up = 0; for (int y = 0; y < 6; y++) up += J[y][i]*S[y][x+6]; dq[i] += up*miss[x]; }
            }
            int worst = -1; double past = 1e-9;
            for (int i = 0; i < 7; i++) if (!stuck[i]) {
                const double over = fabs(min(max(q[i]+dq[i], f.low[i]+.02), high[i]-.02)-q[i]-dq[i]);
                if (over > past) { past = over; worst = i; }
            }
            if (worst < 0 || !hold) break;
            stuck[worst] = true; end[worst] = (dq[worst] > 0 ? high[worst]-.02 : f.low[worst]+.02)-q[worst];
        }
        within(dq, far);
        for (int i = 0; i < 7; i++) q[i] = min(max(q[i]+dq[i], f.low[i]+.02), high[i]-.02);
    }
}
double far(const Fixed &f, const double *q, const M4 &want) {      // squared, turns times .25 m
    M4 t[8]; links(f, q, t);
    double d = 0, r[3][3];
    for (int i = 0; i < 3; i++) { d += (want.m[i][3]-t[7].m[i][3])*(want.m[i][3]-t[7].m[i][3]); for (int j = 0; j < 3; j++) { r[i][j] = 0; for (int k = 0; k < 3; k++) r[i][j] += want.m[i][k]*t[7].m[j][k]; } }
    const double x = r[2][1]-r[1][2], y = r[0][2]-r[2][0], z = r[1][0]-r[0][1], a = atan2(sqrt(x*x+y*y+z*z), r[0][0]+r[1][1]+r[2][2]-1)*.25;      // not acos: near 0 it takes rounding for a turn, and the elbow would creep
    return d+a*a;
}
void pose(const M4 &t, float *out) {                       // position and xyzw
    const auto &r = t.m;
    const double x = r[0][0], y = r[1][1], z = r[2][2], q[4][4] = {
        {1+x-y-z, r[0][1]+r[1][0], r[0][2]+r[2][0], r[2][1]-r[1][2]}, {r[0][1]+r[1][0], 1-x+y-z, r[1][2]+r[2][1], r[0][2]-r[2][0]},
        {r[0][2]+r[2][0], r[1][2]+r[2][1], 1-x-y+z, r[1][0]-r[0][1]}, {r[2][1]-r[1][2], r[0][2]-r[2][0], r[1][0]-r[0][1], 1+x+y+z}};
    int best = 0; double most = -1;
    for (int i = 0; i < 4; i++) { double n = 0; for (double k : q[i]) n += k*k; if (n > most) { most = n; best = i; } }
    for (int i = 0; i < 3; i++) out[i] = float(r[i][3]);
    for (int i = 0; i < 4; i++) out[3+i] = float(q[best][i]/sqrt(most));
}
M4 matrix(const float *g) {
    const double x = g[3], y = g[4], z = g[5], w = g[6];
    return {{{1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), g[0]}, {2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), g[1]}, {2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y), g[2]}, {0, 0, 0, 1}}};
}
}

// goals: ticks x batch x 8. q (batch x 7) and k (batch) go along. path (n x 7), hands (n x 16), back, tool: of a recorded arm, else n = 0. out: ticks x batch x 10 x 8, the hand, then base, links and pedestal.
extern "C" void mesh_arm(int ticks, int batch, const float *goals, const double *fixed, const double *high, const double *rest, const double *base, const double *inverse, const double *under, double gap,
                         double *q, int n, const double *path, const double *hands, const double *back, const double *tool, int *k, float *out) {
    Fixed f; memcpy(&f, fixed, sizeof f);
    for (int b = 0; b < batch; b++) for (int t = 0; t < ticks; t++) {
        const float *g = goals+(size_t(t)*batch+b)*8;
        float *o = out+(size_t(t)*batch+b)*80;
        double *joint = q+7*b, next[7];
        const M4 foot = mat(base+16*b);
        if (g[7] > -1) {                                   // else it waits
            M4 want = mat(inverse+16*b)*matrix(g);
            memcpy(next, joint, sizeof next);
            if (n) {                                        // which recorded moment is it? The nearest pose among the next few
                want = want*mat(back);
                int best = k[b]; double least = 1e300;
                for (int j = 0; j < 6; j++) {
                    const int i = min(k[b]+j, n-1); const M4 h = mat(hands+16*size_t(i));
                    double p = 0, r = 0;
                    for (int x = 0; x < 3; x++) { p += (h.m[x][3]-want.m[x][3])*(h.m[x][3]-want.m[x][3]); for (int y = 0; y < 3; y++) r += (h.m[x][y]-want.m[x][y])*(h.m[x][y]-want.m[x][y]); }
                    const double far = sqrt(p)+.1*sqrt(r)+1e-7*j;
                    if (far < least) { least = far; best = i; }
                }
                for (int i = 0; i < 7; i++) next[i] += path[7*size_t(best)+i]-path[7*size_t(k[b])+i];
                k[b] = best; rest = path+7*size_t(best);
            }
            double way[2][7], left[2];
            double tight = 0;
            for (int i = 0; i < 7; i++) tight = max(tight, 1-min(next[i]-f.low[i], high[i]-next[i])/f.room);
            const double pull = min(.02, (f.pull[0]+f.pull[1]*min(tight, 1.))/3*sqrt(far(f, next, want)));
            for (int w = 0; w < 2; w++) {
                memcpy(way[w], next, sizeof next);
                reach(f, way[w], want, 3, pull, rest, high, w || f.hold);
                for (int i = 0; i < 7; i++) way[w][i] -= joint[i];
                within(way[w], f.most);
                for (int i = 0; i < 7; i++) way[w][i] += joint[i];
                left[w] = far(f, way[w], want);
                if (left[0] < 1e-6 || left[0] < far(f, joint, want)) break;      // 1 mm, or nearer than before
            }                                               // else a joint is at its end, and the plain way jumps to and fro by centimetres every tick: what the hand holds would creep out of it
            memcpy(joint, way[left[0] >= 1e-6 && left[0] >= far(f, joint, want) && left[1] < left[0]], sizeof next);
        }
        M4 at[8]; links(f, joint, at);
        pose(foot, o+8); o[15] = 0;
        for (int i = 0; i < 7; i++) { pose(foot*at[i], o+16+8*i); o[23+8*i] = float(joint[i]); }
        for (int i = 0; i < 7; i++) o[72+i] = float(under[7*b+i]);
        o[79] = 0;
        pose(n ? foot*at[7]*mat(tool) : foot*at[7], o);
        o[7] = float(min(double(g[7]), gap));
    }
}
