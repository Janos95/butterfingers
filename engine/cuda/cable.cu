// Bends the straight cable mesh along its nodes and refits its boxes, one copy per environment.
#include "sim.h"
#include "cable.h"

extern "C" int mesh_followers(Sim *s, int joint, const float *x) {
    s->followers = {joint, v3(x[0],x[1],x[2]), v3(x[3],x[4],x[5]), {x[6],x[7],x[8],x[9]}};
    return 0;
}

namespace {
__global__ void bend_kernel(const World w, const Cord *cord, const CableEnv *cables, const Skin *skin, const int *order, const int *levels, int nlevel, Followers group, const Pose *pose, int faces) {
    __shared__ V along[MAX_NODE], side[MAX_NODE];
    const int tid = threadIdx.x, en = blockIdx.x, n = cord ? cord->n : 0;
    Tri *tri = w.tri+w.dtri0+size_t(en)*w.dtris;
    V *nrm = w.dnrm+size_t(en)*w.dtris*3;
    if (group.joint) {
        const Q q = pose[en*w.nb+group.joint].q*conj(group.rest);
        for (int f = tid; f < faces; f += THREADS) {
            const Tri &s = w.tri[w.dsrc+f];
            const V d = group.step, center = s.a+(s.e1+s.e2)*(1.f/3);
            const V pivot = group.origin+d*roundf(dot(center-group.origin,d)/dot(d,d));
            Tri &t = tri[f];
            t = s;
            t.a = pivot+rot(q,s.a-pivot); t.e1 = rot(q,s.e1); t.e2 = rot(q,s.e2);
            for (int j = 0; j < 3; j++) nrm[3*f+j] = rot(q, skin[f].n[j]);
        }
    } else {
        const CableEnv &c = cables[en];
        auto open = [&](int i) { return i >= 0 && i+1 < n && cord->rest[i] > 0; };   // is there a segment after node i?
        if (tid == 0) for (int i = 0; i < n; i++) {
            if (open(i)) {
                V t = unit(c.x[i+1]-c.x[i]), a, b;
                basis(t, a, b);
                along[i] = t;
                V prev = open(i-1) ? side[i-1] : a;
                V s = prev-t*dot(prev, t);
                side[i] = len2(s) > 1e-6f ? unit(s) : a;                             // carried along without twist
            } else {
                along[i] = open(i-1) ? along[i-1] : v3(1, 0, 0);
                side[i] = open(i-1) ? side[i-1] : v3(0, 1, 0);
            }
        }
        if (tid == 0 && cord->profile) {
            // Bisect adjacent tangents. Shared end rings meet even on a tight bend.
            for (int i = n-1; i > 0; --i) if (open(i-1) && open(i)) {
                along[i] = unit(along[i-1]+along[i]);
                side[i] = unit(side[i]-along[i]*dot(side[i],along[i]));
            }
        }
        __syncthreads();
        for (int f = tid; f < faces; f += THREADS) {
            const Skin &k = skin[f];
            V p[3];
            for (int j = 0; j < 3; j++) {
                if (k.s[j] < -0.5f) {                                                // geodesic joint / end-cap sphere at node i
                    int i = min(max(__float2int_rn(-k.s[j])-1, 0), n-1);
                    V dir = k.n[j];
                    p[j] = c.x[i]+dir*cord->radius[i];
                    nrm[3*f+j] = dir;
                } else {                                                             // straight segment cylinder from c.x[i] to c.x[i+1]
                    int i = min(max(int(k.s[j]), 0), n-1);
                    if (!open(i)) i--;
                    float t = clamp((k.s[j]-i-0.1f)*1.25f, 0.f, 1.f);
                    V at = lerp(c.x[i], c.x[i+1], t);
                    V x = along[i], y = side[i], z = cross(x, y);
                    float slope = 0;
                    if (cord->profile) {
                        // Hermite interpolant through consecutive nodes, with the same linear taper as contact.
                        V d = c.x[i+1]-c.x[i], a = x*len(d)-d, b = along[i+1]*len(d)-d;
                        slope = (cord->radius[i]-cord->radius[i+1])/cord->rest[i];
                        at += (a*(1-t)-b*t)*(t*(1-t));
                        x = unit(d+a*((1-t)*(1-3*t))+b*(t*(3*t-2)));
                        z = unit(cross(x,lerp(y,side[i+1],t)));
                        y = cross(z,x);
                    }
                    p[j] = at+y*k.o[j].x+z*k.o[j].y;
                    V normal = x*k.n[j].x+y*k.n[j].y+z*k.n[j].z;
                    nrm[3*f+j] = slope ? unit(normal+x*slope) : normal;
                }
            }
            Tri &t = tri[f];
            const Tri &s = w.tri[w.dsrc+f];
            t.id = s.id; t.mat = s.mat; t.feature = s.feature;
            t.a = p[0]; t.e1 = p[1]-p[0]; t.e2 = p[2]-p[0];
        }
    }
    __syncthreads();
    if (w.dsecond) return; // bend_soft refits both trees after updating the second skin
    const int first = w.dnode0+en*w.dnodes;
    for (int l = 0; l < nlevel; l++) {
        for (int q = levels[l]+tid; q < levels[l+1]; q += THREADS) {
            const Node &s = w.node[w.dnsrc+order[q]];
            Node &r = w.node[first+order[q]];
            for (int i = 0; i < 4; i++) {
                r.count[i] = s.count[i];
                V lo = v3(1e30f), hi = v3(-1e30f);
                if (s.count[i] > 0) {
                    r.child[i] = s.child[i]-w.dsrc+w.dtri0+en*w.dtris;
                    for (int f = r.child[i]; f < r.child[i]+s.count[i]; f++) {
                        const Tri &t = w.tri[f];
                        for (V p : {t.a, t.a+t.e1, t.a+t.e2}) { lo = vmin(lo, p); hi = vmax(hi, p); }
                    }
                } else if (!s.count[i]) {
                    r.child[i] = s.child[i]-w.dnsrc+first;
                    const Node &k = w.node[r.child[i]];
                    for (int j = 0; j < 4; j++) if (k.count[j] >= 0) { lo = vmin(lo, v3(k.lo[0][j], k.lo[1][j], k.lo[2][j])); hi = vmax(hi, v3(k.hi[0][j], k.hi[1][j], k.hi[2][j])); }
                }
                r.lo[0][i] = lo.x; r.lo[1][i] = lo.y; r.lo[2][i] = lo.z; r.hi[0][i] = hi.x; r.hi[1][i] = hi.y; r.hi[2][i] = hi.z;
            }
        }
        __syncthreads();
    }
}
}

int bend_cables(Sim &s) {
    if (s.soft && !s.cord) return bend_soft(s);                     // soft
    if ((!s.cord && !s.followers.joint) || !s.w.dbody) return 0;
    const int n = int(s.levels.size())-1;
    bend_kernel<<<s.batch, THREADS>>>(s.w, s.cord, s.cables, s.skin, s.order, s.order+s.w.dnodes, n, s.followers, s.poses, s.soft ? s.cable_faces : s.w.dtris);
    const int rc = cudaGetLastError();
    return !rc && s.soft ? bend_soft(s) : rc;
}
