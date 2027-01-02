// What whole_tick.h keeps of a crowded copy: the contacts by pairs of things, and the matrix of all things that touch, in blocks of 6 x 6.
#pragma once
#include "unified_types.h"
#include "mechanism_state.h"
constexpr int MOST_SPAN = 1024, MOST_ELEM = MOST_SPAN+MAX_TIE, MOST_PART = 4096, MOST_ADD = 8192, MOST_BLOCK = 2048, MOST_TAKE = 16384, MOST_CLAMP = 64, DEEP_CHAIN = MAX_TIE;
struct Twist { V v, w; };
struct Part { uint8_t mover, of; int8_t sign; };         // a coordinate that moves one side of a pair, and the body whose joint says how
struct Span { int from, n; uint8_t a, b; short seg; };   // contacts of one pair of bodies
struct Add { short elem, i, j; };
struct Block { uint8_t i, j; };                          // row and column
struct Take { short x, y; };                             // a block loses x times y^T, both of a column that is done
struct Touching {
    V u, du, lam, j0;  // speed, step, current and initial impulses along n, t, s
    float n, mu, b, c, Rn, Rt, prior_load, prior_error;  // n limits friction during the line search
    float w, dw, spin, initial, Rw, patch, rad;  // relative speed and impulse about n, inverse inertia, a^3 per normal impulse, cached Hertz traction radius for frozen load n
};

// On retry, extrapolate each friction disk from its own last two load
// errors. Bound the secant step and keep the normal nonnegative when a
// contact opens. Both rigid and cable rows refresh at fixed multipliers.
template<class Contact>
D float retry_load(Contact &t, float frozen, float load) {
    const float error = load-frozen;
    float next = load;
    if (t.prior_load >= 0 && error != t.prior_error) {
        const float beta = clamp(error/(error-t.prior_error), -2.f, 1.f);
        next = fmaxf(0.f, load-beta*(load-t.prior_load));
    }
    t.prior_load = load;
    t.prior_error = error;
    return next;
}

struct Rolling { V w, dw, lam, j0, only; float Rw, rr; };
struct Drive { V v, w, jv, jw; int hand; };              // a hand's speed when the solution begins, and the push of its servos then; its body, 0: it touches nothing
struct Joint { float v, saved, j, rub, back, drag, lf, dir, bias, ll, R, want, turn, less, most; int8_t stop, hand; };      // a joint or the gap of the jaws: its current and checkpoint speeds, its push when the solution begins; what rubs, at rest and by speed; the end of its way it is nearer to, and the pushes so far. want: the speed that what rubs goes with (a drive). turn, less, most: the push of a motor at rest, how it falls with the speed, its greatest
struct Clamp { short pair, elem; uint8_t nut, stud; V axis; float R, lo, hi, pull, sink, d, v, dv, lam, old, load, drag; };      // a screw under tension or in tapped plastic: the axis for the spin of the pair's first thing against its second, what rubs, and the thread that unwinds
// Each arm joint limits one linear combination of hand twist and elbow speed.
struct ArmStop { float lo, hi, rate, inv, lam, old, x, d, j; };
struct Whole {
    ArmStop limit[MAX_HAND][7];
    Drive drive[MAX_HAND]; Joint joint[WHOLE_MAX_MOVER]; float ends[2][WHOLE_MAX_MOVER][2];
    MechanismState mech;
    int nspan, nelem, nmine, nseg, nblock, nadd, n, nlevel;
    Span span[MOST_ELEM+1]; V centre[MOST_ELEM]; short of[MOST_ELEM+1]; Part part[MOST_PART];
    short was[MANY], came[MANY]; bool like[2]; V dj[2][MANY], dt[2][MANY]; alignas(16) V other[2][MANY]; float dx[2][WHOLE_MAX_MOVER][6];    // the change of every push and speed by the last solution of either kind; which contact before the search each one is; and for one of Warm
    short slot[MANY_PAIR], mine[MANY], home[MANY], sum_of[MANY], seg[MOST_SPAN+MANY/32+2];
    uint8_t who[WHOLE_MAX_MOVER], free[WHOLE_MAX_MOVER], level[WHOLE_MAX_MOVER+1]; bool still[WHOLE_MAX_MOVER];          // the things in the order they go, how many coordinates each has, where a level begins: those of one level do not meet
    short col[WHOLE_MAX_MOVER+1], where[WHOLE_MAX_MOVER][WHOLE_MAX_MOVER], adds[MOST_BLOCK+2], takes[MOST_BLOCK+2]; Block at[MOST_BLOCK]; Add add[MOST_ADD]; Take take[MOST_TAKE]; Twist way[MOST_PART];
    Touching touch[MANY]; Rolling roll[MANY];
    float ocache[MANY][10];  // cached law(t, u, w, share) from gather(true) so ws_err skips recomputing o
    Clamp clamp[MOST_CLAMP]; int nclamp; float wind[2][MANY_PAIR];
    float sums[MOST_SPAN+MANY/32+2][27], pair[MOST_ELEM][27], block[MOST_BLOCK][36];
    float mass[WHOLE_MAX_MOVER][7], least[WHOLE_MAX_MOVER][6], x[WHOLE_MAX_MOVER][6], d[WHOLE_MAX_MOVER][6], r[WHOLE_MAX_MOVER][6], held[WHOLE_MAX_MOVER];
    Twist gone[MAX_BODY], goes[MAX_BODY];
    // Velocities matching the last accepted impulses, including packed cable nodes.
    float accepted[WHOLE_MAX_MOVER][6], spin[MOST_CLAMP];
    Twist accepted_twist[MAX_BODY];
    bool at_body[MAX_BODY];     // a rigid element samples this body's twist
    int ext_nedge; WholeExtEdge ext_edge[EXT_MAX_EDGES];  // cached mechanism edges for whole_build reuse
    float pcgA[MOST_BLOCK][36], pcgV[4][WHOLE_MAX_MOVER][6];
};
