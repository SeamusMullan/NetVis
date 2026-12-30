// SPDX-License-Identifier: Apache-2.0
// core/JobSystem.h — fixed thread pool + main-thread completion queue.
//
// DECISION (spec §4): the main thread NEVER blocks. Parsing, layout, search
// indexing, and tensor decode run on a small pool (hardware_concurrency-1,
// min 2). Each job, when done, pushes a completion callback onto a queue the
// main thread drains once per frame — so results land on the UI thread without
// the UI ever waiting on a lock held by a worker.
//
// A generation counter invalidates in-flight work when the user opens a new
// file: a job captures the generation it was queued under and checks it before
// publishing; stale results are dropped. This prevents a slow parse of file A
// from overwriting the view after the user has already opened file B.

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

namespace netvis {

/// Fixed thread pool plus a completion queue the main thread drains once per
/// frame, so no caller ever waits on a worker.
class JobSystem {
 public:
  /// Spawns max(2, hardware_concurrency - 1) workers.
  JobSystem() {
    unsigned hw = std::thread::hardware_concurrency();
    unsigned n = hw > 1 ? hw - 1 : 2;
    if (n < 2) n = 2;
    workers_.reserve(n);
    for (unsigned i = 0; i < n; ++i)
      workers_.emplace_back([this] { worker_loop(); });
  }

  ~JobSystem() { shutdown(); }

  JobSystem(const JobSystem&) = delete;             // owns its threads
  JobSystem& operator=(const JobSystem&) = delete;

  size_t worker_count() const { return workers_.size(); }

  /// Runs `job` once on a worker; it must not throw.
  void submit(std::function<void()> job) {
    // Counted BEFORE the push: a worker can only decrement a job that was
    // already counted (see idle()).
    in_flight_.fetch_add(1, std::memory_order_acq_rel);
    {
      std::lock_guard<std::mutex> lk(job_mu_);
      jobs_.push(std::move(job));
    }
    job_cv_.notify_one();
  }

  /// True when nothing is queued, nothing is running and no completion is left
  /// to drain. Only meaningful on the main thread after drain_completions(): a
  /// drained completion may submit more work, which is counted synchronously.
  /// The in-flight check comes first because a job queues its completion before
  /// the worker decrements, so seeing 0 cannot miss a pending completion.
  bool idle() const {
    if (in_flight_.load(std::memory_order_acquire) != 0) return false;
    std::lock_guard<std::mutex> lk(done_mu_);
    return completions_.empty();
  }

  /// Hand a result back to the main thread; `completion` runs there during
  /// drain_completions().
  void post_to_main(std::function<void()> completion) {
    std::lock_guard<std::mutex> lk(done_mu_);
    completions_.push(std::move(completion));
  }

  /// Main thread: run every pending completion. Once per frame.
  void drain_completions() {
    std::queue<std::function<void()>> local;
    {
      std::lock_guard<std::mutex> lk(done_mu_);
      std::swap(local, completions_);
    }
    while (!local.empty()) {
      local.front()();
      local.pop();
    }
  }

  /// Generation a job captures when queued and compares before publishing.
  uint64_t generation() const { return generation_.load(std::memory_order_acquire); }
  /// Advance the generation, invalidating in-flight work; returns the new value.
  uint64_t bump_generation() { return generation_.fetch_add(1, std::memory_order_acq_rel) + 1; }

  /// Stop accepting jobs, wake and join the workers. Idempotent.
  void shutdown() {
    {
      std::lock_guard<std::mutex> lk(job_mu_);
      if (stop_) return;
      stop_ = true;
    }
    job_cv_.notify_all();
    for (auto& t : workers_)
      if (t.joinable()) t.join();
    workers_.clear();
  }

 private:
  // One worker: wait for a job, run it, then decrement.
  void worker_loop() {
    for (;;) {
      std::function<void()> job;
      {
        std::unique_lock<std::mutex> lk(job_mu_);
        job_cv_.wait(lk, [this] { return stop_ || !jobs_.empty(); });
        if (stop_ && jobs_.empty()) return;
        job = std::move(jobs_.front());
        jobs_.pop();
      }
      job();
      // After job() returns: its completion (if any) is already queued.
      in_flight_.fetch_sub(1, std::memory_order_acq_rel);
    }
  }

  std::vector<std::thread> workers_;

  std::mutex job_mu_;                       // guards jobs_ and stop_
  std::condition_variable job_cv_;          // wakes workers for new work
  std::queue<std::function<void()>> jobs_;  // pending jobs, FIFO
  bool stop_ = false;                       // set by shutdown()

  mutable std::mutex done_mu_;  // guards completions_
  std::queue<std::function<void()>> completions_;

  // Submitted and not yet finished (queued + running). shutdown() drains the
  // queue before the workers exit, so the count stays consistent.
  std::atomic<size_t> in_flight_{0};

  std::atomic<uint64_t> generation_{0};
};

/// Coarse progress and cooperative cancellation for long jobs: workers report a
/// fraction in 0..1 plus a stage label, the UI polls the latest value.
class ProgressSink {
 public:
  /// Null `stage` is stored as the empty string.
  void set(float fraction, const char* stage) {
    fraction_.store(fraction, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(mu_);
    stage_ = stage ? stage : "";
  }
  float fraction() const { return fraction_.load(std::memory_order_relaxed); }
  /// Empty when none was set.
  std::string stage() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stage_;
  }

  /// Cooperative cancellation: a long job polls cancelled() at its checkpoints
  /// and bails out. set() never clears the flag, so a checkpoint can observe it;
  /// call reset_cancel() before submitting a fresh job.
  void request_cancel() { cancel_.store(true, std::memory_order_relaxed); }
  bool cancelled() const { return cancel_.load(std::memory_order_relaxed); }
  void reset_cancel() { cancel_.store(false, std::memory_order_relaxed); }

 private:
  std::atomic<float> fraction_{0.0f};  // 0..1
  mutable std::mutex mu_;              // guards stage_
  std::string stage_;
  std::atomic<bool> cancel_{false};
};

}  // namespace netvis
