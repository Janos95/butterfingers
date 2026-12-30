#include "launch.h"
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

extern "C" int mesh_cpu_backend() { return 1; }

namespace cpu {
namespace {
struct Pool {
    std::mutex launches, lock;
    std::condition_variable ready, done;
    std::vector<std::thread> workers;
    const std::function<void(int)> *job;
    std::atomic<int> next;
    int end, grain, pending, generation = 0;
    bool stop = false;

    Pool() {
        const char *limit = std::getenv("OMP_NUM_THREADS");
        int n = limit ? std::atoi(limit) : int(std::thread::hardware_concurrency());
        for (int i = 1; i < std::min(n, 16); ++i) workers.emplace_back([this] {
            int seen = 0;
            std::unique_lock guard(lock);
            for (;;) {
                ready.wait(guard, [&] { return stop || generation != seen; });
                if (stop) return;
                seen = generation;
                guard.unlock();
                work();
                guard.lock();
                if (!--pending) done.notify_one();
            }
        });
    }
    void work() {
        for (int i; (i = next.fetch_add(grain)) < end;)
            for (int j = i; j < std::min(i+grain, end); ++j) (*job)(j);
    }
    ~Pool() {
        { std::lock_guard guard(lock); stop = true; }
        ready.notify_all();
        for (auto &t : workers) t.join();
    }
};
}

void blocks(int count, const std::function<void(int)> &run) {
    if (count == 1) return run(0);
    static Pool p;
    std::lock_guard launch(p.launches);
    std::unique_lock guard(p.lock);
    p.job = &run;
    p.next = 0;
    p.end = count;
    p.grain = std::max(1, count/(32*int(p.workers.size()+1)));
    p.pending = p.workers.size();
    ++p.generation;
    guard.unlock();
    p.ready.notify_all();
    p.work();
    guard.lock();
    p.done.wait(guard, [&] { return !p.pending; });
}
}
