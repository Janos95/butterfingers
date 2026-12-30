// Many small loose pieces (grains), beside the rigid bodies of physics.h: a list, a search and a solver of their own.
//
// A grain is the hull of a few points (its core) with a round skin of radius r. The picture shows a mesh whose corners lie on that skin.
#pragma once
#include "soft.h"

constexpr int MAX_GRAIN = 400, CORE = 12, CORE_FACE = 20, CORE_EDGE = 30, MAX_SHAPE = 4;
constexpr int SPOTS = 12;                                // contact points of two things, at most

struct alignas(16) Shape {
    int n, nf, ne, body;                                 // points, faces, edges of the core; the body of the scene that holds its mesh
    float r, bound, mass, mu, roll, back, firm;          // skin; from the middle to the farthest point; kg; friction; rolling resistance, m; how fast it bounces back; N/m: how firm a contact is
    V I;                                                 // about its own axes, which are those of its points; the middle of its mass is at 0
    V p[CORE], up[CORE_FACE], in0[CORE_EDGE], in1[CORE_EDGE];      // in: across an edge, into its two faces
    uint8_t f[CORE_FACE][3], e[CORE_EDGE][2];
};
struct alignas(16) Grain { D3 x; Q q; V v, w; };         // 64 B
struct alignas(16) Was { D3 x; Q q; };       // when its contacts were looked for the last time
constexpr int FULL = 32;                                 // contacts of one grain, at most
struct Near { short a, b; };                             // a grain and another one with a higher number, or ~body
struct GSpot { V la, lb, n; float sep, off; unsigned key; };        // off: lb is so much too high along n (it is rounded to 7 digits). la: on the core of a. lb: on the core of b, or on the body. key: which corner or edge; the lowest bit: from point to point, its direction follows the two
struct alignas(16) GRow {
    int a, b; unsigned key;                              // b below 0: ~body
    V la, lb, n, hold, turned; float jn, mu, roll, skin, firm, back, off;    // n: towards a. hold, turned: how far it is drawn sideways and turned from where it took hold (on a body: in its frame). skin: of both
    V ra, rb, side, bent, u, w, j, m, f, t; float sep, kn, kt, kr, to;    // of this substep: levers; hold and turned in the room; how fast they part and turn; its push and moment on a; what it answers in a round; to: how fast they shall part, if they bounce
};
struct GEnv { int nrow, flip, fresh; Push push[MAX_BODY]; Pose seen[MAX_BODY]; float deep; };
struct Loose {                                           // on the card: what all copies share, then what each has
    int n, nshape, cands, rows;
    Shape shape[MAX_SHAPE];
    const int *kind;                                     // of every grain
    GEnv *env; Grain *grain; Was *was;
    Near *near; GSpot *spot; int *count; GRow *row; int *first, *link, *links, *fill;       // row: two lists that take turns; first: where the rows of a grain (as a) begin; links: rows in which it is b
    V *had; float *pre, *own; V *left, *gone, *q; float4 *side; int *with;                    // of the solver, two for every grain: push and moment; pre, own, side, with: number k of grain i at k*n+i, so that threads side by side read side by side. side: 3 for each contact of a grain, seen from it; with: the grain on the other side, or -1, -2-body
};
// For a picture: where every grain is, and boxes around them, four by four, as a tree without pointers. order: sorted by place; low, high: of every box, first those of the grains, then of every four of these, ...
struct LooseView {
    int n; Bodies shapes; const int *kind; const Shape *shape;
    Pose *pose; int *order; float4 *low, *high; int levels, from[8], many[8], boxes;
};
static_assert(sizeof(Shape) == 1280 && sizeof(Grain) == 64);
