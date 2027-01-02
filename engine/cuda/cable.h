// A round cable is a chain of nodes, split wherever rest == 0. Free nodes
// are packed in pairs in Whole. Glued nodes follow their body directly.
#pragma once
#include "physics.h"

constexpr int MAX_NODE = 240, MAX_CROW = 480;
constexpr float SKIN_PITCH = .01f;                       // spacing of the nodes in the straight mesh

struct Cord {
    int n; bool profile; float mu, damping, drag;                      // damping: seconds of bending damping
    float mass[MAX_NODE], radius[MAX_NODE], rest[MAX_NODE], stiff[MAX_NODE];   // segment i to i+1; EI/length^3 at a node
    int glue[MAX_NODE], own[MAX_NODE]; V at[MAX_NODE];   // body a node is fixed to (or -1) and where; body whose contact is ignored
    HD float at_radius(int i, float s) const {
        return profile && s > 0 ? radius[i]+s*(radius[i+1]-radius[i]) : radius[i];
    }
    HD float bound(int i) const {
        return profile && rest[i] > 0 ? fmaxf(radius[i],radius[i+1]) : radius[i];
    }
};
enum { NODE_FACE, SEG_EDGE, SEG_SEG };
struct CRow {
    unsigned key; int i, j, b; float s, t;                    // point s along segment i; body b, or point t along segment j
    V lb, n, u, w, r;                                    // point on the body, normal towards segment i, tangents, arm on the body
    float sep, mu, radius, jn, ju, jw;
};
struct MixedRow { int tri; V n, j; float sep, mu, s, w[3]; };
static_assert(2*MAX_NODE*sizeof(MixedRow) <= MAX_CROW*sizeof(CRow));
// A term samples the signed, weighted velocity of up to four points.
// Keep one Jacobian per point. A point is a cable node or a contact on
// a rigid body. Several points may use the very same generalized DOF.
constexpr int CABLE_TERMS = 4*MAX_NODE+MAX_CROW;
constexpr int CABLE_MOVERS = MAX_BODY+(MAX_NODE+1)/2;
constexpr int CABLE_WORDS = (CABLE_TERMS+31)/32;
struct CablePoint {
    V v;
    int n;
    // One 6-DOF base and one coordinate per attached joint. A free
    // node stores just the index of its half of the packed block.
    uint8_t mover[MAX_TIE], offset[MAX_TIE];
    V jac[MAX_TIE+5];
};
struct CableTerm {
    int count;
    short point[4], packed[4];    // packed free node for each point, or -1 for a body
    float weight[4];
    V normal, u, du, lambda, initial, impulse;
    float bias, mu, give, disk_load, prior_load, prior_error;
    M3 tangent;
};
struct CableEnv {
    V x[MAX_NODE], v[MAX_NODE]; float lam[MAX_NODE];
    int nrow, nraw, nold, nmixed;
    short mixed_id[2*MAX_NODE], packed[MAX_NODE];
    CablePoint point[MAX_NODE+MAX_CROW];
    CableTerm term[CABLE_TERMS];
    unsigned incident[CABLE_MOVERS][CABLE_WORDS];
    CRow row[MAX_CROW];
    int saved_nrow;
    CRow saved_row[MAX_CROW];
    // Raw search results are dead once the sorted rows are built.
    union { CRow raw[MAX_CROW]; MixedRow mixed[2*MAX_NODE]; };
};
struct CableShared {
    V x[MAX_NODE], v[MAX_NODE], dir[MAX_NODE];
    float lam[MAX_NODE], err[MAX_NODE];
};
