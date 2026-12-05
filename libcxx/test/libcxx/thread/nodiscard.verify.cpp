//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: no-threads
// XFAIL: libcpp-has-no-experimental-rcu
// XFAIL: availability-rcu-missing

// Check that functions are marked [[nodiscard]]

#include <chrono>
#include <barrier>
#include <future>
#include <latch>
#include <mutex>
#include <rcu>
#include <semaphore>
#include <shared_mutex>
#include <thread>

#include "test_macros.h"

const auto timePoint = std::chrono::steady_clock::now();

void test() {
  std::chrono::time_point<std::chrono::steady_clock> time_point;
  std::chrono::milliseconds duration;

  // [futures]
  {
    {
      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      std::future_category();

      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      std::make_error_code(std::future_errc::no_state);

#if !defined(TEST_HAS_NO_EXCEPTIONS)
      try {
      } catch (std::future_error& ex) {
        // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
        ex.code();
        // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
        ex.what();
      }
#endif
    }

    { // [futures.unique.future]
      std::future<int> ftr;

      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      ftr.share();
      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      ftr.get();
      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      ftr.valid();

      std::future<int&> refFtr;

      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      refFtr.share();
      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      refFtr.get();
      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      refFtr.valid();

      std::future<void> voidFtr;

      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      voidFtr.valid();
    }

    { // [futures.promise]
      std::promise<int> pr;

      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      pr.get_future();

      std::promise<int&> refPr;

      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      refPr.get_future();

      std::promise<void> voidPr;

      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      voidPr.get_future();
    }

    { // [futures.shared.future]
      std::shared_future<int> ftr;

      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      ftr.get();
      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      ftr.valid();

      std::shared_future<int&> refFtr;

      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      refFtr.get();
      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      refFtr.valid();

      std::shared_future<void> voidFtr;

      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      voidFtr.valid();
    }

#if TEST_STD_VER >= 11
    { // [futures.async]
      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      std::async([]() {});
      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      std::async(std::launch::async | std::launch::deferred, []() {});
    }
#endif

    { // [futures.task]
      std::packaged_task<int()> task;

      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      task.valid();
      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      task.get_future();

      std::packaged_task<void()> voidTask;

      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      voidTask.valid();
      // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
      voidTask.get_future();
    }
  }

#if TEST_STD_VER >= 26

  { // [saferecl.rcu]
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    std::rcu_default_domain();

    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    std::rcu_default_domain().try_lock();
  }

#endif

  // std::scoped_lock
  {
#if TEST_STD_VER >= 17
    using M = std::mutex;
    M m0, m1, m2;
    // clang-format off
    std::scoped_lock<>{};                                   // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::scoped_lock<M>{m0};                                // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::scoped_lock<M, M>{m0, m1};                         // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::scoped_lock<M, M, M>{m0, m1, m2};                  // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}

    std::scoped_lock<>{std::adopt_lock};                    // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::scoped_lock<M>{std::adopt_lock, m0};               // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::scoped_lock<M, M>{std::adopt_lock, m0, m1};        // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::scoped_lock<M, M, M>{std::adopt_lock, m0, m1, m2}; // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    // clang-format on
#endif
  }

  // std::unique_lock
  {
    using M = std::timed_mutex; // necessary for the time_point and duration constructors
    M m;
    std::unique_lock<M> other;

    // clang-format off
    std::unique_lock<M>();                        // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    (std::unique_lock<M>)(m);                     // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::unique_lock<M>(m, std::defer_lock_t());  // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::unique_lock<M>(m, std::try_to_lock_t()); // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::unique_lock<M>(m, std::adopt_lock_t());  // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::unique_lock<M>(m, time_point);           // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::unique_lock<M>(m, duration);             // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::unique_lock<M>(std::move(other));        // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    // clang-format on

    std::unique_lock<M> lock;

    lock.try_lock(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    lock.try_lock_for(duration);
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    lock.try_lock_until(time_point);
    lock.owns_lock(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    lock.mutex();     // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
  }

  // std::lock_guard
  {
    std::mutex m;
    // clang-format off
    (std::lock_guard<std::mutex>)(m);                    // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::lock_guard<std::mutex>(m, std::adopt_lock_t()); // expected-warning {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    // clang-format on
  }

#if TEST_STD_VER >= 17
  // std::shared_mutex
  {
    std::shared_mutex m;

    m.try_lock();        // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    m.try_lock_shared(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
  }
#endif

#if TEST_STD_VER >= 14
  // std::shared_timed_mutex
  {
    std::shared_timed_mutex m;

    m.try_lock(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    m.try_lock_for(duration);
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    m.try_lock_until(time_point);
    m.try_lock_shared(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    m.try_lock_shared_for(duration);
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    m.try_lock_shared_until(time_point);
  }
  // std::shared_lock
  {
    using M = std::shared_timed_mutex;
    M m;
    std::shared_lock<M> other;

    // expected-warning@+1 {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::shared_lock<M>{};
    // expected-warning@+1 {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::shared_lock<M>{m};
    // expected-warning@+1 {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::shared_lock<M>{m, std::defer_lock};
    // expected-warning@+1 {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::shared_lock<M>{m, std::try_to_lock};
    // expected-warning@+1 {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::shared_lock<M>{m, std::adopt_lock};
    // expected-warning@+1 {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::shared_lock<M>{m, time_point};
    // expected-warning@+1 {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::shared_lock<M>{m, duration};
    // expected-warning@+1 {{ignoring temporary created by a constructor declared with 'nodiscard' attribute}}
    std::shared_lock<M>{std::move(other)};

    std::shared_lock<M> lock;

    lock.try_lock(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    lock.try_lock_for(duration);
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    lock.try_lock_until(time_point);
    lock.owns_lock(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    lock.mutex();     // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
  }
#endif

  // Threads
  {
    std::thread th;

    th.joinable();      // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    th.get_id();        // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    th.native_handle(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    th.hardware_concurrency(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
  }
#if TEST_STD_VER >= 20
  {
    std::jthread jt;

    jt.joinable();        // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    jt.get_id();          // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    jt.native_handle();   // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    jt.get_stop_source(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    jt.get_stop_token();  // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    jt.hardware_concurrency(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
  }
#endif

  // Mutual exclusion

  { // <mutex>
    std::mutex m;

    m.try_lock();      // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    m.native_handle(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
  }
  {
    std::recursive_mutex m;

    m.try_lock();      // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    m.native_handle(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
  }
  {
    std::timed_mutex m;

    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    m.try_lock();
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    m.try_lock_for(std::chrono::nanoseconds(82));
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    m.try_lock_until(timePoint);
  }
  {
    std::recursive_timed_mutex m;

    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    m.try_lock();
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    m.try_lock_for(std::chrono::nanoseconds(82));
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    m.try_lock_until(timePoint);
  }
  {
    std::mutex m1;
    std::mutex m2;

    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    std::try_lock(m1, m2);
#if TEST_STD_VER >= 11
    std::mutex m3;
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    std::try_lock(m1, m2, m3);
#endif
  }

  // Condition variables

  { // <condition_variable>
    std::condition_variable cv;

    cv.native_handle(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
  }

#if TEST_STD_VER >= 20

  // Semaphores

  { // <semaphore>
    std::counting_semaphore<> cs{0};

    cs.max(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}

    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    cs.try_acquire_for(std::chrono::nanoseconds{82});
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    cs.try_acquire();
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    cs.try_acquire_until(timePoint);

    std::binary_semaphore bs{0};

    bs.max(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}

    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    bs.try_acquire_for(std::chrono::nanoseconds{82});
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    bs.try_acquire();
    // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
    bs.try_acquire_until(timePoint);
  }

  // Latches and barriers

  { // <barrier>
    std::barrier<> b{94};

    b.max(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
  }
  { // <latch>
    std::latch l{94};

    l.max();      // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
    l.try_wait(); // expected-warning {{ignoring return value of function declared with 'nodiscard' attribute}}
  }

#endif
}
