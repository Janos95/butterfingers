#pragma once
#include "soft.h"
#include "unified_iface.h"

D V point_delta(const Twist &t, V arm) { return t.v+cross(t.w, arm); }

// Cache Whole's columns at the body centre for one Newton tangent.
// Each chain has at most one six-coordinate base, the rest are joints.
// The map and its transpose use exactly the same stored numbers.
struct MeshMap {
    int n, mover[DEEP_CHAIN], first[DEEP_CHAIN+1];
    Twist axis[DEEP_CHAIN+5];

    D void build(const WholeCtx &ctx, int b) {
        Part part[DEEP_CHAIN];
        n = chain(ctx.body, *ctx.p, ctx.nb, b, part);
        int at = 0;
        for (int i = 0; i < n; i++) {
            const int m = part[i].mover;
            mover[i] = m;
            first[i] = at;
            for (int j = 0; j < ctx.s->whole->free[m]; j++) {
                Twist &t = axis[at++];
                t.v = column(*ctx.s, ctx.body, *ctx.e, *ctx.p, part[i], j, ctx.s->kin[b].x, t.w);
            }
        }
        first[n] = at;
    }
    D Twist speed(const float x[][6]) const {
        Twist t = {};
        for (int j = 0; j < n; j++) {
            const int m = mover[j], start = first[j];
            for (int k = start; k < first[j+1]; k++) {
                const float u = x[m][k-start];
                t.v += axis[k].v*u;
                t.w += axis[k].w*u;
            }
        }
        return t;
    }
    D float reaction(int m, int j, const Twist &load) const {
        for (int i = 0; i < n; i++) if (mover[i] == m) {
            const Twist &x = axis[first[i]+j];
            return dot(x.v, load.v)+dot(x.w, load.w);
        }
        return 0;
    }
};
