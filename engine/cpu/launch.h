#pragma once
#include <cstdint>
#include <functional>

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x=1, unsigned y=1, unsigned z=1) : x(x), y(y), z(z) {}
    int size() const { return x*y*z; }
    dim3 index(int i) const { return {i%x, i/x%y, i/x/y}; }
};

namespace cpu {
// Keep the active lane, its stack table, launch dimensions and exchange buffers
// together so one TLS lookup suffices for every barrier, vote and shuffle.
struct Worker {
    dim3 index;
    void *lanes;
    dim3 block, block_idx, grid_dim;
    unsigned votes[2], result[2];
    unsigned scan[32];
    uint64_t down[32];
    float up[64][32];
    uint64_t shfl[2][256];
    bool turn[256];
};
__attribute__((visibility("hidden"))) inline thread_local Worker worker{};
#define threadIdx cpu::worker.index
#define blockDim cpu::worker.block
#define blockIdx cpu::worker.block_idx
#define gridDim cpu::worker.grid_dim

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
