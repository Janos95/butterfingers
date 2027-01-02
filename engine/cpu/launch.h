#pragma once
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x=1, unsigned y=1, unsigned z=1) : x(x), y(y), z(z) {}
    int size() const { return x*y*z; }
    dim3 index(int i) const { return {i%x, i/x%y, i/x/y}; }
};

namespace cpu {
struct Worker { dim3 index, block, block_idx, grid_dim; };
inline thread_local Worker worker{};
#define threadIdx cpu::worker.index
#define blockDim cpu::worker.block
#define blockIdx cpu::worker.block_idx
#define gridDim cpu::worker.grid_dim

struct Grid { dim3 grid, block; size_t bytes = 0; };
inline thread_local char *dynamic;
void blocks(int count, const std::function<void(int)> &run);

inline char *scratch(size_t bytes) {
    static thread_local std::unique_ptr<char[]> buf;
    static thread_local size_t capacity;
    if (bytes > capacity) buf.reset(new char[capacity = bytes]);
    if (bytes) memset(buf.get(), 0, bytes);
    return buf.get();
}

template<class F, class... Args>
void launch(Grid g, F kernel, Args... args) {
    blocks(g.grid.size(), [&](int i) {
        dynamic = g.bytes ? scratch(g.bytes) : nullptr;
        gridDim = g.grid;
        blockDim = g.block;
        blockIdx = g.grid.index(i);
        for (int j = 0; j < g.block.size(); ++j) {
            threadIdx = g.block.index(j);
            kernel(args...);
        }
    });
}
}
