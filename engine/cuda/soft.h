// Things that bend: nodes with mass, the forces between them, and contact, solved together in every substep.
//
// All soft bodies of a scene share one list of nodes. A sheet is a net of triangles: they stretch and shear, and every edge between two of them is a hinge. Each triangle takes its
// curvature from its three hinges, so bending costs the same energy in every direction of the net. Its two sides lie `half` off the net, for contact and for the picture.
#pragma once
#include "physics.h"

HD V v3(float4 a) { return v3(a.x, a.y, a.z); }
HD float4 f4(V a, float w = 0) { return make_float4(a.x, a.y, a.z, w); }
HD V v3(V a) { return a; }
struct D3 { double x, y, z; };                           // places: with 7 digits the rounding of a stiff sheet would pull harder than its weight
HD D3 d3(V a) { return {a.x, a.y, a.z}; }
HD V v3(D3 a) { return v3(float(a.x), float(a.y), float(a.z)); }
HD D3 operator+(D3 a, V b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
HD V operator-(D3 a, D3 b) { return v3(float(a.x-b.x), float(a.y-b.y), float(a.z-b.z)); }

struct Stuff {                                           // what a sheet is made of
    float along, across, both, shear, lock;              // N/m: stretching along x and y of its own shape, their coupling, shear; lock: how much stiffer in shear once the threads lie close, per radian squared
    float slow, bends;                                   // s: how strongly stretching and bending are damped
    float stuck, rub[3], grow, bend[4], fold;            // the threads rub on each other, see `rubs`: so many times as stiff as the sheet itself until they slip; N/m: the most they pull, along, across, in shear, and there how much more per radian; N m: bending (xx, yy, xy, both); N m per m: the most they do in bending
    float half, core, firm, press, least, side;          // half its thickness, what of it cannot be pressed; least: from this room on it gives no softer than there (m); Pa: see `pressed`; N/m3: how firmly its surface holds sideways before it slides
    float mu, yield, air;                                // friction; 1/m: curved more than that it stays bent (0: never); drag of the air across it, kg/m3
};
struct SNode { float mass, area; int stuff; V flat; };   // flat: where it is in its own shape
// alignas(16): the card then reads four numbers at a time.
struct alignas(16) STri { int v[3], stuff; float inv[4], area; int hinge[3]; V by[3]; };      // inv: from the edges of the triangle to its stretch; its hinges (-1: border) and what curvature (xx, yy, 2 xy) their angles give it
struct alignas(16) SHinge { int v[4], stuff, near[4]; float k, by[4], width, high; int tri[2]; };   // tri: 4 * triangle + which of its hinges this is; width: of the edge; high: twice the area of the smaller triangle. edge 0-1, the corners 2 and 3 across it; its moment also comes from the four other hinges of its two triangles
struct SNear { int node, tri[2]; };                      // a neighbour in the net, and the triangles both are in: 16 * triangle + 4 * own corner + its corner, -1 if absent, -2-16*t across a tube panel
struct SSpot { int v[2]; float area; };                  // where contact is looked for: a node, or the middle between two
struct SCorner { int body, vert; };                      // a sharp corner of a rigid thing
struct SkinCorner { int node; float side; int aux, kind; float u, v; }; // kind 0: legacy/brick/finger, 1: prism face (+-fn), 2: rim half-cyl (phi), 3: hinge fillet (u), 4: geodesic sphere (dir=(side,u,v))

struct alignas(16) SRow {                                            // one contact: up to three nodes on one side, a rigid thing or three other nodes on the other
    int a[3], b[3], body, mate; unsigned key;            // body -1: b; mate: 1 for contact with a sheet
    float wa[3], wb[3];
    V lb, n, hold;                                       // place on the body, normal towards a, how far it is drawn sideways from where it took hold (on a body: in its frame)
    float area, sep, jn, mu, scale;                      // sep: from the middle of a to the other surface or middle; scale: which part of it belongs to a
    V arm, j, side; float kn, kt, give;               // from the body's centre of mass; its impulse; `hold` in the world; how it stiffens along n and across; give: so much of the overlap was there when the contact was found, it is let out slowly
};
struct SHard { int at; float w; };                       // one that a node has a part in, and which part
constexpr int MAX_SOFT = 1400, MAX_STRI = 2*MAX_SOFT;    // nodes and triangles of a scene: as many as the card can keep close at hand
constexpr int SPOT_ROWS = 8, NEAR_CORNERS = 4096, MOVERS = 16, CELLS = 1024;
struct Push { V v, w; float g, s; };                     // on a thing that moves, or its speed: v, w; jaws or joint; elbow
struct SEnv { int nrow, flip, fresh; float left; Push reserved[MAX_BODY]; Pose seen[MAX_BODY]; };   // Keep the saved-state offset of seen and the node speeds. left: distance until contact search

struct alignas(16) STriNow { V u, v, bu, bv; float s[3], shear; V m; };     // edges of the stretched triangle, its forces where it is; s: tension that holds it straight; shear: how stiff it is there against more of it, but for the threads that rub; m: moment of the threads that rub, times its area
struct SRub { float s[3][2], k[2][3]; };                 // of a triangle: at which strains (along, across, shear) and curvatures the threads of each group would not pull on each other
struct alignas(16) SHingeNow { V g[4]; float bent, rub, t, m; };     // how its angle changes with its corners; angle beyond rest; moment of the threads that rub; working values
struct SSpotNow { V seen; float clear; int n, cut, with[2]; V there[2]; };                             // clear: no closer to the room than this when it was at `seen`; two bodies, and where it was on them: until it moves there it touches the same. cut: the edge through a sheet whose end this node is
struct SLot { int wall, n, first, prev, next, at, sweep; };  // a block of a thin wall, see shell.h: its nodes; the blocks before and after it; where its numbers begin in the factor, and in the vectors of a sweep (float4)
struct SWall { int from, to, lot, lots, tri, tris, hinge, hinges; };       // a thin wall: first and past the last of its nodes, blocks, triangles and hinges
struct SWallNow { Q q; int bent, stale; };               // how it is turned; whether its factor is its own, made for `kept`; and whether that has to be made again
struct Brick { int v[8]; D3 grad[8], edge[8]; M3 K[8][8]; double rubber_volume; };
struct Finger { int first, count, body; float stiff, mass, slow, mu; int sector; };
struct FingerNode { int finger; V p, shape; };
struct Bearing { int b; float gap, mu; V n, mode, r, arm, j; };
struct BearingLoad { int b; V n, force; };
struct Clearance { V at; float radius; int body; };
struct Bank {
    int n;
    const Finger *finger;
    const FingerNode *point;
    float2 *state;
    Bearing *row;
    BearingLoad *load;
    int stride;
    Clearance *clear;
};
struct Glue {
    int side;                         // active face, +1 upper, -1 lower, 0 inactive
    float hold, again, press;         // initial and subsequent peel energies (J/m²), engagement pressure (Pa)
    int hooks, loops;                 // restrict the active face to loops, signed loop face on this sheet
};
struct Bond { int body, b[3]; float wb[3], worth; V lb, pull; };      // what a node sticks to: a rigid thing, and where on it (lb); -1: a triangle, and how far from it (lb.x). pull: how hard the sheet draws on it, Pa
constexpr int LET_GO = -2, UNGLUED = -3;                  // body of a bond: nothing holds; nothing yet, what it touches first will
constexpr float GLUE_NEAR = .0003f;                      // m: what is so close at the start is stuck
struct Needle { int body, board; V tip, base, half; float film, pierce, insert, pull, lateral; };
struct Hole { V entry, slope; int open; float j[6]; };
// Lower triangular 3 by 3 blocks. The symbolic plan is shared by all
// copies. Numeric factors live in the contact-search scratch of each copy.
struct NetBlock { int row, pivot, source, product; };
struct NetPlan {
    int levels, delay, nblock, nin;
    const int4 *stage;          // ranges of nodes and blocks in each independent set
    const int4 *node;           // original index, column start/end and incoming offset
    const int2 *incoming;       // previous node and its factor entry
    const NetBlock *block;
    const int3 *source;         // neighbour matrix or two hinge corners and coupling
    const int2 *product;        // earlier factors in the Schur update
};
struct Soft {                                            // on the card. First what all copies share, then what each has for itself
    int npin;
    const Needle *pin;
    Hole *holes;
    const int *parent; const D3 *anchor; // signed body index, rest point in its mesh frame
    const int3 *ranges; const M3 *inverse;
    bool foundation;                                   // independent normal and shear columns on a fixed backing
    bool ring;                                        // a closed rubber torus
    HD int stride() const { return ring ? 17 : 16; }   // one extra value for the prestress tangent
    bool tube;                                        // a single braid material
    bool paired;                                      // pressure surfaces on distinct solids
    V *work;                                          // oversized vector or triangle grid, per copy
    bool bonded;                                      // one fixed solid material with block Jacobi
    int nb; const Brick *brick; const int *bf, *bo; M3 *frame; V *local;
    int n, ntri, nhinge, nspot, nstuff, ncorner;
    int nwall, nstage, nfactor, nsweep;                  // thin walls; their blocks, one after another; float4 of a factor and of a vector
    const SWall *wall; const SLot *lot; const int *seat, *line, *stage; const float4 *factor0;     // seat: of a node, its block (-1: none) and which in it; line: 1024 * block + row, all of a stage together; the factor at rest
    SWallNow *wall_now; D3 *kept; float4 *factor, *sweep;
    const Stuff *stuff; const SNode *node; const STri *tri; const SHinge *hinge; const SSpot *spot; const SCorner *corner;
    const unsigned *kin; int kins;                       // a bit for every spot and triangle: so close in the net itself that they are no contact; words of a spot
    bool kin_shared_only;                                // every edge-spot kin bit shares an endpoint of the edge, so around() can filter kin on pass 1
    const int *tri_first, *tri_of, *hinge_first, *hinge_of, *near_first, *slice; const SNear *near;   // of a node: 4 * triangle + corner; its neighbours; of each 32 nodes, where the most that one of them has begin
    int rows, *full;                                     // room for contacts, per copy; the most that was asked for beyond the room, in whichever copy: contacts, sharp corners, things that move
    SEnv *env; D3 *x; float4 *v, *imp; float *rest; SRub *rub;
    SRow *raw, *row;                                     // row: two lists that take turns
    int *first, *link, *links, *busy, *live, *fill, *listed; SSpotNow *seen; float4 *face, *now, *press, *felt; SHard *hard, *packed; V *normal, *was;
    STriNow *t; SHingeNow *h; float4 *r, *q, *d, *force, *diag, *own, *base, *block; float wide;       // wide: from the middle of a triangle to its farthest corner
    const SkinCorner *skin;
    int npatch, nplot, npstage, npfactor, npsweep;       // pieces of stiff sheets, see patch.h; their blocks, one after another; float4 of a factor and of a vector
    const SLot *plot; const int *pof, *pfirst, *pnode, *phome, *plist, *pline, *pstage;       // of a node, its piece (-1: none); of a piece, its nodes; its block, and behind that where its triangles and hinges begin in plist
    float4 *pbase, *pfactor, *psweep, *parm, *pload;
    const Glue *glue; Bond *bond;                        // see glue.h; null: nothing sticks
    uint8_t *sharp_tri, *sharp_node;                     // where rigid things have sharp edges, see sharp_edges in physics.cu
    int4 *ccd_pairs; int ccd_cap;                        // persistent broad-phase VF/EE pair cache for per-substep cloth CCD
    Bank bank;
    // Tick rollback is independent of the public save/restore buffers.
    unsigned *history;
    size_t history_words;
    Hole *saved_holes;
    Bond *saved_bond;
    float *factor_step;
    NetPlan net;
};

// Van Wyk pressure and its tangent. Input is compression from the free
// surface. Continue linearly when only 'least' metres remain above the core.
HD float pressed(const Stuff &m, float indent, float &k) {
    if (indent <= 0) { k = 0; return 0; }
    const float room = m.half-m.core, d = fminf(indent, room-m.least), y = room-d;
    // (room/y)^3 - 1 = z*(3 + z*(3 + z)), z = d/y.
    const float z = d/y, pressure = m.firm*z*(3+z*(3+z));
    k = 3*(pressure+m.firm)/y;
    return pressure+k*(indent-d);
}
// Threads that cross rub on each other: beside the elastic force there is one that grows with the strain e since they last slipped, up to `most`. Two groups of threads: stiff ones that slip early and soft ones that
// slip late. So cloth takes work when it is pulled, sheared or bent and does not give it back, also in small movements, and the same movement back and forth ends where it began, however often.
// Returns the force; at: at which strain each group would not pull. (One group loses nothing in small movements; Dahl's law, with no sharp slip, lets cloth grow longer with every shake.)
HD float group(int j) { return j ? .25f : .75f; }        // its share of the stiffness; of the greatest force it has the other's
HD float rubs(float k, float most, float e, float *at) {
    float sum = 0;
    for (int j = 0; j < 2; j++) {
        if (!(at[j] == at[j])) at[j] = e;                // at the start: not a number
        const float a = k*group(j), b = most*group(1-j), f = a*(e-at[j]);
        if (fabsf(f) > b) at[j] = e-copysignf(b, f)/a;
        sum += fmaxf(-b, fminf(f, b));
    }
    return sum;
}
HD float answers(const Stuff &m, float h) { return h*h*(1+m.stuck)+h*m.bends; }     // bending, against the speed at the end of a substep
