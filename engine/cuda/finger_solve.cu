// Elastic retainer/finger banks: compiled once.
#include "soft_shared.h"

namespace {
#include "finger_tick.h"
}

__device__ void finger_search_dev(Shared &s, const Bank &b, int en, const World &w, const Body *body, const EnvView &e, float h) {
    finger_search(s, b, en, w, body, e, h);
}
__device__ void finger_move_dev(Shared &s, const Soft &o, size_t en, const EnvView &e, float h) {
    finger_move(s, {o, en}, e, h);
}
