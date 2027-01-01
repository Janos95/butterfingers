// Coupled solver constants and plain data types shared by whole.h and tick_state.h.
//
// SIGN CONVENTION (matches whole_tick.h identically):
//   - W.r[m] is +NET IMPULSE pushing mover m (= -grad E); Newton solves H * d = +r.
//   - K[6x6] / W.block is +SPD Hessian (= -d(r_I)/d(v_J) = +d^2 E / (dv_I dv_J)), row-major.
//   - steep(alpha) / ext->line_dir_deriv is +d^T grad E(alpha) (NEGATIVE at alpha=0, 0 at minimum).
//   - ext->fall is +d^T r (POSITIVE at alpha=0; add soft d^T r on coupled_step).
#pragma once
#include "physics.h"

constexpr int WHOLE_MAX_EXTRA  = 120;                         // up to 240 cable nodes packed 2 per 6-DOF mover
constexpr int WHOLE_MAX_MOVER  = MAX_BODY + WHOLE_MAX_EXTRA; // 248 <= 255 (fits in uint8_t)
constexpr int EXT_MAX_ELEM     = 64;                         // condensed soft components, banks, cable/clamp/mech elems
constexpr int EXT_MAX_BODY     = 8;                          // max coupled movers per WholeExtElem
constexpr int EXT_MAX_BLOCKS   = 384;                        // pool of 6x6 blocks in WholeExtTable (~55 KB)
constexpr int EXT_MAX_EDGES    = 1024;                       // extra (mover_a, mover_b) sparsity edges before whole_build
constexpr int OWNER_BAD_BIT    = 1 << 10;                    // 1024: contact dropped (0) or duplicated (>1) in d[...,6]
constexpr int OWNER_MAX_SOFT   = 16384;                      // >= nspot*SPOT_ROWS + NEAR_CORNERS (1400*8 + 4096 = 15296)
constexpr int OWNER_MAX_CABLE  = 480;                        // MAX_CROW
constexpr int OWNER_MAX_MIXED  = 480;                        // 2 * MAX_NODE (240)

enum ExtKind : uint8_t {
    EXT_NONE           = 0,
    EXT_SOFT_CONDENSED = 1,   // small soft pad/clip/gasket/stopper (n <= 64 nodes, !mixed)
    EXT_FINGER_BANK    = 2,   // modal spring bank (Bank)
    EXT_CABLE          = 3,   // cable bend/stretch/glued/contact blocks
    EXT_THREAD_CLAMP   = 4,   // screw clamp (prevailing + elastic seat + 2nd row)
    EXT_MECHANISM      = 5,   // cam/bit/pinboard/forces/reel/chain/transmission
};

// One multi-body generalized element contributing to Whole's residual W.r and Hessian W.block.
//   - body[p] < MAX_BODY : r[p] is +impulse wrench [fx,fy,fz, tx,ty,tz] at s.kin[body[p]].x;
//     K[block0 + ext_tri_idx(nb,p,q)] is +SPD 6x6 tangent -d(r_p)/d(twist_q) at COMs, row-major (K_qp = K_pq^T).
//   - body[p] >= MAX_BODY: r[p] is +impulse [f_a, f_b] on packed 6-DOF cable node pair; K is 6x6 in those 6 coords.
struct WholeExtElem {
    ExtKind kind;
    uint8_t nb;                          // 1..EXT_MAX_BODY coupled movers/bodies
    short id;                            // producer-local component index
    uint8_t body[EXT_MAX_BODY];          // body indices (< MAX_BODY) or extra 6-DOF movers (>= MAX_BODY)
    int block0;                          // offset in WholeExtTable::K for nb*(nb+1)/2 blocks
    float r[EXT_MAX_BODY][6];            // +impulse wrench (matches W.r)
};

struct WholeExtEdge { uint8_t a, b; };

struct WholeExtTable {
    int nextra;                          // 0..WHOLE_MAX_EXTRA active extra 6-DOF blocks (MAX_BODY + 0..nextra-1)
    float extra_mass[WHOLE_MAX_EXTRA][2];// mass per half [m_a, m_b] for packed node pairs (3x m_a, 3x m_b)
    float extra_least[WHOLE_MAX_EXTRA][6];
    int nedge;                           // extra sparsity edges registered before whole_build
    WholeExtEdge edge[EXT_MAX_EDGES];
    int nelem;                           // 0..EXT_MAX_ELEM active condensed elements
    int nblock;                          // 0..EXT_MAX_BLOCKS used in K[]
    WholeExtElem elem[EXT_MAX_ELEM];
    float K[EXT_MAX_BLOCKS][36];         // row-major 6x6 SPD blocks (upper triangle per element; K_qp = K_pq^T)
    float line_dir_deriv;                // +d^T grad E_ext(alpha) (NEGATIVE at alpha=0), accumulated in X_steep
    float fall;                          // +d_s^T r_s (POSITIVE), accumulated in large_coupled_step
    float mesh_roundoff;                 // energy resolution of the current mesh velocities
    float max_res;                       // max internal residual across producers, updated in X_advance
    bool use_pcg;                        // true when large soft (>64 / sheet / shell) OR mixed cable-soft rows exist
};

enum ContactDomain : uint8_t {
    CDOM_RIGID = 0,   // s.row[0 .. s.nrow-1]
    CDOM_SOFT  = 1,   // soft.row[0 .. E.nrow-1]
    CDOM_CABLE = 2,   // cable.row[0 .. c.nrow-1]
    CDOM_MIXED = 3,   // cable.mixed[0 .. nmixed-1]
};

struct ContactOwner {
    unsigned int rigid[MANY];
    unsigned int soft[OWNER_MAX_SOFT];
    unsigned int cable[OWNER_MAX_CABLE];
    unsigned int mixed[OWNER_MAX_MIXED];
    int dropped, duplicated;
};
