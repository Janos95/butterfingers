// A liquid as particles, each with a volume of its own that never changes.
#pragma once
#include "soft.h"

constexpr int MAX_DROP = 16384, CLOSE = 64, BUCKETS = 16384, RAYS = 64, SIDES = 3;     // particles; others around one, at most; the grid's cells; directions in which a particle looks for walls; bodies one can touch

struct alignas(16) LWall { V g; int body; V at; float share; };      // of one particle and one body: how fast its surroundings fill as it moves (twice, as the wall is as compressed as the liquid), the place of the wall it feels, and how much of its surroundings that hides
struct alignas(16) LSeen { V up; float high; int body, tri; };     // a wall near a particle: a plane of a body, in its frame, or one of its triangles
constexpr int KEPT = 16;                                 // of these, kept for each particle
struct LEnv { Push push[MAX_BODY]; Pose seen[MAX_BODY]; int fresh; float dense; int rounds; };      // seen: where the bodies were a substep ago; dense: the greatest compression; rounds: of the solver, since the start
struct Liquid {                                          // on the card
    int n;
    float d, R, mass, volume, full, firm;                // how far apart, m; how far one feels another; kg; m3; what the sum over a full neighbourhood is divided by; Pa: how firm it is against compression
    float pull, cling, thick, slip;                      // between two, N: gives the surface tension; to walls, J; what share of the difference in speed goes in a substep, among them and at walls: gives the viscosity
    const uint8_t *brim;                                 // of every triangle: which of its sides are sharp edges
    LEnv *env; float4 *x, *v;                            // the state: place, and which one it is; speed, and how far it can move before it has to look for walls again
    LSeen *seen; int *nseen;                             // the walls near each, by its number, not its place in the list; more than KEPT: they are not kept
    float4 *x2, *v2; int *start, *cell;                  // the grid: where the particles of a cell begin
    uint2 *side; LWall *wall;                            // number k of particle i at k*n+i. side: gradient of the kernel and which one, packed
    int *many;                                           // how many each has, filled up to fours
    float *c, *rate, *press, *way, *way1; float4 *star, *left, *gone, *q, *p, *walled; float *pre;      // of the solver. c: compression where it is; rate: how fast the others compress it; way, way1: the same for the step the solver takes, all and without walls; walled: gradient of all its walls together, and whether one of them can move
};
// For a picture: the surface as triangles, made anew each time.
