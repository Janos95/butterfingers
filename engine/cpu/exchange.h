#pragma once
// Each block runs on one worker. Only the render work list and the shared
// capacity counters can be updated from more than one block.
template<class T, class U> T atomicAdd(T *p, U x) { return __atomic_fetch_add(p, x, __ATOMIC_RELAXED); }
template<class T, class U> T atomicOr(T *p, U x) { T old = *p; *p |= x; return old; }
template<class T> T atomicExch(T *p, T x) { T old = *p; *p = x; return old; }
template<class T> T atomicCAS(T *p, T test, T x) { T old = *p; if (old == test) *p = x; return old; }
inline void atomicMax(int *p, int x) {
    int old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (x > old && !__atomic_compare_exchange_n(p, &old, x, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

namespace cpu {
__attribute__((visibility("hidden"))) void switch_lane(void *table, int from, int to);
inline void barrier(int width) {
    const int i = threadIdx.x;
    threadIdx.x = ((i+1)&(width-1)) ? i+1 : i+1-width;
    switch_lane(worker.lanes, i, threadIdx.x);
}

// A warp may ballot while the other warps are still leaving a block vote.
template<bool block> unsigned vote(bool p) {
    static thread_local unsigned votes, result;
    int width = block ? blockDim.x : 32;
    int i = threadIdx.x % width;
    if (!i) votes = 0;
    if (p) votes |= 1u << (i&31);
    if (i == width-1) result = votes;
    barrier(width);
    return result;
}

// Lanes resume in order. Keep two generations so a fast writer cannot
// overwrite the previous exchange before its neighbours have read it.
template<class T> T shuffle(T x, int source, int width) {
    static thread_local T data[2][256];
    static thread_local bool turn[256];
    const int i = threadIdx.x, first = i & -width;
    const bool slot = turn[first];
    data[slot][i] = x;
    if (i == first+width-1) turn[first] = !slot;
    barrier(width);
    return data[slot][source];
}
}
extern "C" inline void __nvvm_barrier_sync_cnt(unsigned, unsigned count) { cpu::barrier(count); }
inline void __syncthreads() { cpu::barrier(blockDim.x); }
inline bool __syncthreads_or(bool p) { return cpu::vote<true>(p); }
// Warp barriers use aligned groups of lanes (a pair for screw contacts).
inline void __syncwarp(unsigned mask = ~0u) { cpu::barrier(__builtin_popcount(mask)); }
inline unsigned __ballot_sync(unsigned, bool p) { return cpu::vote<false>(p); }
template<class T> T __shfl_down_sync(unsigned, T x, int d) {
    int i = threadIdx.x;
    // A higher lane cannot overwrite its value before this one reads it.
    static thread_local T values[32];
    const int lane = i&31;
    values[lane] = x;
    cpu::barrier(32);
    return lane+d < 32 ? values[lane+d] : x;
}
// The segmented scan reads only lower lanes. They have already run, so
// keep their last 64 inputs and wait only before reusing the buffer.
// No other warp executes until the last lane reaches the block barrier.
inline float __shfl_up_sync(unsigned, float x, int d) {
    static thread_local float input[32][64];
    const int lane = threadIdx.x & 31;
    const int slot = cpu::worker.scan[lane]++ & 63;
    if (!slot) cpu::barrier(32);
    input[lane][slot] = x;
    return lane >= d ? input[lane-d][slot] : x;
}
template<class T> T __shfl_sync(unsigned, T x, int lane) { return cpu::shuffle(x, (threadIdx.x&~31)+lane, 32); }
template<class T> T __shfl_xor_sync(unsigned, T x, int d, int width) { return cpu::shuffle(x, threadIdx.x^d, width); }
