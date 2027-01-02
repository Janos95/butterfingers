#pragma once
// Each block runs on one worker with one lane for cooperative kernels.
// Only the render work list and shared capacity counters can be updated from more than one block.
template<class T, class U> T atomicAdd(T *p, U x) { return __atomic_fetch_add(p, x, __ATOMIC_RELAXED); }
template<class T, class U> T atomicOr(T *p, U x) { T old = *p; *p |= x; return old; }
template<class T> T atomicExch(T *p, T x) { T old = *p; *p = x; return old; }
template<class T> T atomicCAS(T *p, T test, T x) { T old = *p; if (old == test) *p = x; return old; }
inline void atomicMax(int *p, int x) {
    int old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (x > old && !__atomic_compare_exchange_n(p, &old, x, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

extern "C" inline void __nvvm_barrier_sync_cnt(unsigned, unsigned) {}
inline void __syncthreads() {}
inline bool __syncthreads_or(bool p) { return p; }
inline void __syncwarp(unsigned = ~0u) {}
inline unsigned __ballot_sync(unsigned, bool p) { return unsigned(p); }
template<class T> T __shfl_down_sync(unsigned, T x, int) { return x; }
inline float __shfl_up_sync(unsigned, float x, int) { return x; }
template<class T> T __shfl_sync(unsigned, T x, int) { return x; }
template<class T> T __shfl_xor_sync(unsigned, T x, int, int) { return x; }
