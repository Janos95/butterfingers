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
__attribute__((visibility("hidden"))) void switch_lane(void *table, size_t from, size_t to);
inline void barrier(Worker &w, int width) {
    const unsigned i = w.index.x;
    const unsigned next = ((i+1)&(width-1)) ? i+1 : i+1-width;
    w.index.x = next;
    switch_lane(w.lanes, i, next);
}
inline void barrier(int width) { barrier(worker, width); }

// A warp may ballot while the other warps are still leaving a block vote.
template<bool block> unsigned vote(bool p) {
    Worker &w = worker;
    const int width = block ? int(w.block.x) : 32;
    const int i = w.index.x & (width-1);
    if (!i) w.votes[block] = 0;
    if (p) w.votes[block] |= 1u << (i&31);
    if (i == width-1) w.result[block] = w.votes[block];
    barrier(w, width);
    return w.result[block];
}

// Lanes resume in order. Keep two generations so a fast writer cannot
// overwrite the previous exchange before its neighbours have read it.
template<class T> T shuffle(T x, int source, int width) {
    static_assert(sizeof(T) <= sizeof(uint64_t));
    Worker &w = worker;
    const int i = w.index.x, first = i & -width;
    const bool slot = w.turn[first];
    memcpy(&w.shfl[slot][i], &x, sizeof(T));
    if (i == first+width-1) w.turn[first] = !slot;
    barrier(w, width);
    T out;
    memcpy(&out, &w.shfl[slot][source], sizeof(T));
    return out;
}
}
extern "C" inline void __nvvm_barrier_sync_cnt(unsigned, unsigned count) { cpu::barrier(count); }
inline void __syncthreads() { cpu::Worker &w = cpu::worker; cpu::barrier(w, w.block.x); }
inline bool __syncthreads_or(bool p) { return cpu::vote<true>(p); }
// Warp barriers use aligned groups of lanes (a pair for screw contacts).
inline void __syncwarp(unsigned mask = ~0u) { cpu::barrier(__builtin_popcount(mask)); }
inline unsigned __ballot_sync(unsigned, bool p) { return cpu::vote<false>(p); }
template<class T> T __shfl_down_sync(unsigned, T x, int d) {
    static_assert(sizeof(T) <= sizeof(uint64_t));
    cpu::Worker &w = cpu::worker;
    // A higher lane cannot overwrite its value before this one reads it.
    const int lane = w.index.x & 31;
    memcpy(&w.down[lane], &x, sizeof(T));
    cpu::barrier(w, 32);
    if (lane+d >= 32) return x;
    T out;
    memcpy(&out, &w.down[lane+d], sizeof(T));
    return out;
}
// The segmented scan reads only lower lanes. They have already run, so
// keep their last 64 inputs and wait only before reusing the buffer.
// No other warp executes until the last lane reaches the block barrier.
inline float __shfl_up_sync(unsigned, float x, int d) {
    cpu::Worker &w = cpu::worker;
    const int lane = w.index.x & 31;
    const int slot = w.scan[lane]++ & 63;
    if (!slot) cpu::barrier(w, 32);
    w.up[slot][lane] = x;
    return lane >= d ? w.up[slot][lane-d] : x;
}
template<class T> T __shfl_sync(unsigned, T x, int lane) { return cpu::shuffle(x, (threadIdx.x&~31)+lane, 32); }
template<class T> T __shfl_xor_sync(unsigned, T x, int d, int width) { return cpu::shuffle(x, threadIdx.x^d, width); }
