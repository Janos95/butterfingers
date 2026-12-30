#pragma once

// A scalar speed J v between two free bodies, or two reduced coordinates.
// The second body may be the fixed world. R is inverse effective mass for
// a hard row, or compliance / h^2 for an elastic row.
struct MechanismRow {
    uint8_t a, b;
    bool joint, elastic;
    V force, ta, tb;                  // J = (force,ta,-force,tb), or (force.x,force.y)
    float bias, R, lo, hi;
    float lam, old;                    // AL multiplier and impulse already applied
};

// Frozen point-force row. J maps generalized velocities to closing speed.
// Each end can move with a full chain of joints.
struct ForceRow {
    int n;
    uint8_t mover[2*MAX_TIE];
    float J[2*MAX_TIE][6], impulse, slope;
};

struct MechanismState {
    // Five constrained coordinates per hinge, one per geared joint,
    // six per needle (shaft, four lateral springs, rigid backing).
    MechanismRow pins[MAX_BODY][5], gear[MAX_BODY], needle[MAX_BODY][6], reel;
    int gears;
};
