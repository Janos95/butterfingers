#if defined(__APPLE__) && !defined(__aarch64__)
#define _XOPEN_SOURCE 700
#endif
// One stack per CUDA thread. The kernels synchronize nested, aligned groups:
// a whole block, the first 128 threads, a warp, or a power-of-two part of it.
// Run each group in lane order. The last arrival resumes the first lane.
#include "launch.h"
#include <memory>
#include <cstring>
#include <cstdint>
#if !(defined(__x86_64__) && defined(__linux__)) && !(defined(__aarch64__) && (defined(__APPLE__) || defined(__linux__)))
#include <ucontext.h>
#endif

namespace cpu {
namespace {
constexpr int stack_size = 64*1024;
// Stagger neighbouring stacks so their tops don't all map to one cache set.
constexpr int stride = stack_size+320;

#if defined(__x86_64__) && defined(__linux__)
// SysV x86-64, same OS thread and FP mode. Save just the callee-saved
// registers and stack pointer. swapcontext also changes the signal mask.
using Context = void **;
__attribute__((naked, noinline)) void resume(Context *, Context *) {
    asm("push %rbp; push %rbx; push %r12; push %r13; push %r14; push %r15;"
        "mov %rsp, (%rdi); mov (%rsi), %rsp;"
        "pop %r15; pop %r14; pop %r13; pop %r12; pop %rbx; pop %rbp; ret");
}
void prepare(Context &c, char *base, void (*start)()) {
    c = reinterpret_cast<void **>(base+stack_size)-8;
    c[6] = reinterpret_cast<void *>(start);
}
#elif defined(__aarch64__) && (defined(__APPLE__) || defined(__linux__))
// AAPCS64: preserve x19-x30, the low halves of v8-v15 and sp.
// File-scope assembly works with both GCC and Clang on AArch64.
struct Context { uint64_t x[12], d[8], sp; };
extern "C" void resume(Context *, Context *) asm("mesh_resume");
asm(R"(
.text
.p2align 2
mesh_resume:
    stp x19, x20, [x0]
    stp x21, x22, [x0, #16]
    stp x23, x24, [x0, #32]
    stp x25, x26, [x0, #48]
    stp x27, x28, [x0, #64]
    stp x29, x30, [x0, #80]
    stp d8, d9, [x0, #96]
    stp d10, d11, [x0, #112]
    stp d12, d13, [x0, #128]
    stp d14, d15, [x0, #144]
    mov x9, sp
    str x9, [x0, #160]
    ldr x9, [x1, #160]
    mov sp, x9
    ldp x19, x20, [x1]
    ldp x21, x22, [x1, #16]
    ldp x23, x24, [x1, #32]
    ldp x25, x26, [x1, #48]
    ldp x27, x28, [x1, #64]
    ldp x29, x30, [x1, #80]
    ldp d8, d9, [x1, #96]
    ldp d10, d11, [x1, #112]
    ldp d12, d13, [x1, #128]
    ldp d14, d15, [x1, #144]
    ret
)");
void prepare(Context &c, char *base, void (*start)()) {
    c.x[10] = 0;
    c.x[11] = reinterpret_cast<uintptr_t>(start);
    c.sp = reinterpret_cast<uintptr_t>(base+stack_size);
}
#else
using Context = ucontext_t;
void resume(Context *from, Context *to) { swapcontext(from, to); }
void prepare(Context &c, char *base, void (*start)()) {
    getcontext(&c);
    c.uc_stack.ss_sp = base;
    c.uc_stack.ss_size = stack_size;
    c.uc_link = nullptr;
    makecontext(&c, start, 0);
}
#endif

thread_local Context lane[256], host;
thread_local const std::function<void()> *kernel;
void start() {
    (*kernel)();
    const int i = threadIdx.x++;
    resume(&lane[i], threadIdx.x == blockDim.x ? &host : &lane[i+1]);
}
}

#if defined(__x86_64__) && defined(__linux__)
__attribute__((visibility("hidden"), naked, noinline)) void switch_lane(void *, size_t, size_t) {
    asm("push %rbp; push %rbx; push %r12; push %r13; push %r14; push %r15;"
        "mov %rsp, (%rdi,%rsi,8); mov (%rdi,%rdx,8), %rsp;"
        "pop %r15; pop %r14; pop %r13; pop %r12; pop %rbx; pop %rbp; ret");
}
#else
__attribute__((visibility("hidden"))) void switch_lane(void *table, size_t from, size_t to) {
    auto *contexts = static_cast<Context *>(table);
    resume(&contexts[from], &contexts[to]);
}
#endif

void fibers(int count, size_t bytes, const std::function<void()> &run) {
    static thread_local std::unique_ptr<char[]> stacks(new char[stride*256]);
    static thread_local std::unique_ptr<char[]> scratch;
    static thread_local size_t capacity;
    if (bytes > capacity) scratch.reset(new char[capacity = bytes]);
    dynamic = scratch.get();
    if (bytes) memset(dynamic, 0, bytes);
    for (int i = 0; i < count; ++i) prepare(lane[i], stacks.get()+i*stride, start);
    worker.lanes = lane;
    memset(worker.scan, 0, sizeof worker.scan);
    kernel = &run;
    threadIdx = {0,0,0};
    resume(&host, &lane[0]);
}
}
