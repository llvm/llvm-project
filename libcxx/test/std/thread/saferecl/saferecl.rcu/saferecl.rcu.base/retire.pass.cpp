//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// UNSUPPORTED: no-threads
// UNSUPPORTED: no-thread-local
// XFAIL: libcpp-has-no-experimental-rcu
// XFAIL: availability-rcu-missing
// XFAIL: !has-128-bit-atomics
// REQUIRES: std-at-least-c++26

// https://github.com/llvm/llvm-project/issues/52942
// XFAIL: tsan

// void retire(D d = D(), rcu_domain& dom = rcu_default_domain()) noexcept;

#include <atomic>
#include <cassert>
#include <concepts>
#include <latch>
#include <rcu>
#include <thread>
#include <vector>

#include "make_test_thread.h"
#include "test_macros.h"

class TestClass1 : public std::rcu_obj_base<TestClass1> {
  int& destruction_count_;

public:
  TestClass1(int& c) : destruction_count_(c) {}
  ~TestClass1() { ++destruction_count_; }
};

class TestClassAtomic : public std::rcu_obj_base<TestClassAtomic> {
  std::atomic<int>& destruction_count_;

public:
  TestClassAtomic(std::atomic<int>& c) : destruction_count_(c) {}
  ~TestClassAtomic() { destruction_count_.fetch_add(1, std::memory_order_relaxed); }
};

struct Deleter {
  int i = 0;
  template <class T>
  void operator()(T* ptr) const {
    ptr->i_ = i;
    delete ptr;
  }
};

struct WithCustomDeleter : std::rcu_obj_base<WithCustomDeleter, Deleter> {
  int& i_;
  int& destruction_count_;
  WithCustomDeleter(int& i, int& destruction_count) : i_(i), destruction_count_(destruction_count) {}
  ~WithCustomDeleter() { ++destruction_count_; }
};

// Test noexcept
template <class T, class... Args>
concept NothrowRetireableReturnVoid = requires(T t, Args... args) {
  { t.retire(args...) } noexcept -> std::same_as<void>;
};

static_assert(NothrowRetireableReturnVoid<TestClass1>);
static_assert(NothrowRetireableReturnVoid<WithCustomDeleter>);
static_assert(NothrowRetireableReturnVoid<WithCustomDeleter, Deleter>);
static_assert(NothrowRetireableReturnVoid<WithCustomDeleter, Deleter, std::rcu_domain>);

int main(int, char**) {
  {
    // retire();

    int destruction_count = 0;
    auto* ptr             = new TestClass1(destruction_count);
    ptr->retire();
    std::rcu_barrier();
    assert(destruction_count == 1);
  }

  {
    // retire(deleter);
    int i                 = 0;
    int destruction_count = 0;
    auto* ptr             = new WithCustomDeleter(i, destruction_count);
    ptr->retire(Deleter{42});
    std::rcu_barrier();
    assert(destruction_count == 1);
    assert(i == 42);
  }

  {
    // retire(deleter, domain);
    int i                 = 0;
    int destruction_count = 0;
    auto* ptr             = new WithCustomDeleter(i, destruction_count);
    ptr->retire(Deleter{42}, std::rcu_default_domain());
    std::rcu_barrier();
    assert(destruction_count == 1);
    assert(i == 42);
  }
  {
    // different thread
    std::latch unlock_latch(1);

    auto& dom = std::rcu_default_domain();
    dom.lock();

    auto t = support::make_test_jthread([&] {
      int destruction_count = 0;
      auto* ptr             = new TestClass1(destruction_count);
      ptr->retire();
      std::this_thread::sleep_for(std::chrono::milliseconds(10)); // increase the chances of failure in case of a bug

      // should not be destroyed yet as the main thread is still holding the lock
      assert(destruction_count == 0);

      unlock_latch.count_down();

      std::rcu_barrier();
      assert(destruction_count == 1);
    });

    unlock_latch.wait();

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    dom.unlock();
  }
  {
    // multiple reader threads
    constexpr int num_readers = 4;
    std::latch unlock_latch(1);
    std::atomic<int> reader_locked = 0;

    std::vector<std::jthread> reader_threads;
    for (int i = 0; i < num_readers; ++i) {
      reader_threads.emplace_back(support::make_test_jthread([&] {
        auto& dom = std::rcu_default_domain();
        dom.lock();
        ++reader_locked;
        unlock_latch.wait();

        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        dom.unlock();
      }));
    }

    auto writer_thread = support::make_test_jthread([&] {
      int destruction_count = 0;
      auto* ptr             = new TestClass1(destruction_count);
      ptr->retire();
      while (reader_locked.load() < 1) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }

      // should not be destroyed yet as the main thread is still holding the lock
      assert(destruction_count == 0);

      unlock_latch.count_down();

      std::rcu_barrier();
      assert(destruction_count == 1);
    });
  }
  {
    // multiple writer threads with writer protected
    constexpr int num_writers = 4;
    std::latch unlock_latch(num_writers);

    auto& dom = std::rcu_default_domain();
    dom.lock();

    std::vector<std::jthread> writer_threads;
    for (int i = 0; i < num_writers; ++i) {
      writer_threads.emplace_back(support::make_test_jthread([&] {
        int destruction_count = 0;
        auto* ptr             = new TestClass1(destruction_count);
        // note that with objects can be reclaimed by any threads
        // so the non atomic read of destruction_count==0 needs to be protected
        dom.lock();
        ptr->retire();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        // should not be destroyed yet as the main thread is still holding the lock
        assert(destruction_count == 0);
        dom.unlock();

        unlock_latch.count_down();

        std::rcu_barrier();
        assert(destruction_count == 1);
      }));
    }

    unlock_latch.wait();

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    dom.unlock();
  }
  {
    // multiple reader and writer threads with writer protected
    constexpr int num_readers = 4;
    constexpr int num_writers = 3;
    std::latch unlock_latch(num_writers);
    std::atomic<int> reader_locked = 0;

    std::vector<std::jthread> reader_threads;
    for (int i = 0; i < num_readers; ++i) {
      reader_threads.emplace_back(support::make_test_jthread([&] {
        auto& dom = std::rcu_default_domain();
        dom.lock();
        ++reader_locked;
        unlock_latch.wait();

        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        dom.unlock();
      }));
    };

    std::vector<std::jthread> writer_threads;
    for (int i = 0; i < num_writers; ++i) {
      writer_threads.emplace_back(support::make_test_jthread([&] {
        int destruction_count = 0;
        auto* ptr             = new TestClass1(destruction_count);
        // note that with objects can be reclaimed by any threads
        // so the non atomic read of destruction_count==0 needs to be protected
        auto& dom = std::rcu_default_domain();
        dom.lock();
        ptr->retire();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        // should not be destroyed yet as the main thread is still holding the lock
        assert(destruction_count == 0);
        dom.unlock();

        unlock_latch.count_down();

        std::rcu_barrier();
        assert(destruction_count == 1);
      }));
    }
  }
  {
    // multiple writer threads
    constexpr int num_writers = 4;
    std::latch unlock_latch(num_writers);

    auto& dom = std::rcu_default_domain();
    dom.lock();

    std::vector<std::jthread> writer_threads;
    for (int i = 0; i < num_writers; ++i) {
      writer_threads.emplace_back(support::make_test_jthread([&] {
        std::atomic<int> destruction_count = 0;
        auto* ptr                          = new TestClassAtomic(destruction_count);
        ptr->retire();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        // should not be destroyed yet as the main thread is still holding the lock
        assert(destruction_count.load(std::memory_order_relaxed) == 0);

        unlock_latch.count_down();

        std::rcu_barrier();
        assert(destruction_count.load(std::memory_order_relaxed) == 1);
      }));
    }

    unlock_latch.wait();

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    dom.unlock();
  }
  {
    // multiple reader and writer threads
    constexpr int num_readers = 4;
    constexpr int num_writers = 3;
    std::latch unlock_latch(num_writers);
    std::atomic<int> reader_locked = 0;

    std::vector<std::jthread> reader_threads;
    for (int i = 0; i < num_readers; ++i) {
      reader_threads.emplace_back(support::make_test_jthread([&] {
        auto& dom = std::rcu_default_domain();
        dom.lock();
        ++reader_locked;
        unlock_latch.wait();

        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        dom.unlock();
      }));
    };

    std::vector<std::jthread> writer_threads;
    for (int i = 0; i < num_writers; ++i) {
      writer_threads.emplace_back(support::make_test_jthread([&] {
        std::atomic<int> destruction_count = 0;
        auto* ptr                          = new TestClassAtomic(destruction_count);
        ptr->retire();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        // should not be destroyed yet as the main thread is still holding the lock
        assert(destruction_count.load(std::memory_order_relaxed) == 0);

        unlock_latch.count_down();

        std::rcu_barrier();
        assert(destruction_count.load(std::memory_order_relaxed) == 1);
      }));
    }
  }
  {
    // thread exit with retired objects
    int destroy_count = 0;
    auto t            = support::make_test_jthread([&] {
      auto obj = new TestClass1(destroy_count);
      obj->retire();
    });
    t.join();
    std::rcu_barrier();
    assert(destroy_count == 1);
  }

  return 0;
}
