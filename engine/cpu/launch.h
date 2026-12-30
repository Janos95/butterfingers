#pragma once
#include <functional>

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x=1, unsigned y=1, unsigned z=1) : x(x), y(y), z(z) {}
    int size() const { return x*y*z; }
    dim3 index(int i) const { return {i%x, i/x%y, i/x/y}; }
};
inline thread_local dim3 blockIdx, gridDim, blockDim;

namespace cpu {
// Keep the active lane and its stack table together. One TLS lookup
// suffices for both, even when the engine is loaded dynamically.
struct Worker { dim3 index; void *lanes; unsigned scan[32]; };
inline thread_local Worker worker{};
#define threadIdx cpu::worker.index

struct Grid { dim3 grid, block; size_t bytes = 0; };
inline thread_local char *dynamic;
void blocks(int count, const std::function<void(int)> &run);
void fibers(int count, size_t bytes, const std::function<void()> &run);

template<bool sync, class F, class... Args>
void launch(Grid g, F kernel, Args... args) {
    blocks(g.grid.size(), [&](int i) {
        gridDim = g.grid;
        blockDim = g.block;
        blockIdx = g.grid.index(i);
        if constexpr (sync) fibers(g.block.size(), g.bytes, [&] { kernel(args...); });
        else for (int j = 0; j < g.block.size(); ++j) {
            threadIdx = g.block.index(j);
            kernel(args...);
        }
    });
}
}
