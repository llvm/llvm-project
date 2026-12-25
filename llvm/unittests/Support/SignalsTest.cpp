//===-- llvm/unittest/Support/SignalsTest.cpp - Signals unit tests --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains unit tests for Signals.cpp and Signals.inc.
///
//===----------------------------------------------------------------------===//

#include "llvm/Support/Signals.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Config/config.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <atomic>
#include <cstdlib>
#include <thread>
#ifndef _WIN32
#include <csignal>
#include <time.h>
#include <unistd.h>
#endif

using namespace llvm;
using namespace llvm::sys;
using testing::MatchesRegex;
using testing::Not;

#define TAG_BEGIN "\\{\\{\\{"
#define TAG_END "\\}\\}\\}"
// %p in the Symbolizer Markup Format spec
#define P_REGEX "(0+|0x[0-9a-fA-F]+)"
// %i in the Symbolizer Markup Format spec
#define I_REGEX "(0x[0-9a-fA-F]+|0[0-7]+|[0-9]+)"

#if defined(HAVE_BACKTRACE) && ENABLE_BACKTRACES &&                            \
    (defined(__linux__) || defined(__FreeBSD__) ||                             \
     defined(__FreeBSD_kernel__) || defined(__NetBSD__))
// Test relies on the binary this test is linked into having a GNU build ID
// note, which is not universally enabled by default (even when using Clang).
// Disable until we can reliably detect whether this is the case and skip it if
// not. See https://github.com/llvm/llvm-project/issues/168891.
TEST(SignalsTest, PrintsSymbolizerMarkup) {
  scope_exit Exit([]() { unsetenv("LLVM_ENABLE_SYMBOLIZER_MARKUP"); });
  setenv("LLVM_ENABLE_SYMBOLIZER_MARKUP", "1", 1);
  std::string Res;
  raw_string_ostream RawStream(Res);
  PrintStackTrace(RawStream);
  if (!StringRef(Res).contains("SupportTests"))
    GTEST_SKIP() << "build ID could not be found for the main binary";
  EXPECT_THAT(Res, MatchesRegex(TAG_BEGIN "reset" TAG_END ".*"));
  // Module line for main binary
  EXPECT_THAT(Res,
              MatchesRegex(".*" TAG_BEGIN
                           "module:0:[^:]*SupportTests:elf:[0-9a-f]+" TAG_END
                           ".*"));
  // Text segment for main binary
  EXPECT_THAT(Res, MatchesRegex(".*" TAG_BEGIN "mmap:" P_REGEX ":" I_REGEX
                                ":load:0:rx:" P_REGEX TAG_END ".*"));
  // Backtrace line
  EXPECT_THAT(Res, MatchesRegex(".*" TAG_BEGIN "bt:0:" P_REGEX ".*"));
}

TEST(SignalsTest, SymbolizerMarkupDisabled) {
  scope_exit Exit([]() { unsetenv("LLVM_DISABLE_SYMBOLIZATION"); });
  setenv("LLVM_DISABLE_SYMBOLIZATION", "1", 1);
  std::string Res;
  raw_string_ostream RawStream(Res);
  PrintStackTrace(RawStream);
  EXPECT_THAT(Res, Not(MatchesRegex(TAG_BEGIN "reset" TAG_END ".*")));
}

#endif // defined(HAVE_BACKTRACE) && ...

TEST(SignalsTest, WaitForFatalSignalHandlerNoHandler) {
  // Must return immediately when no fatal signal handler is running.
  sys::WaitForFatalSignalHandler();
}

#if GTEST_HAS_DEATH_TEST && !defined(_WIN32)
TEST(SignalsTest, WaitForFatalSignalHandlerBlocksOtherThreads) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  auto Run = []() {
    struct State {
      std::atomic<bool> Ready{false};
      std::atomic<bool> Go{false};
      std::atomic<bool> Returned{false};
    } S;

    std::thread Worker([&]() {
      S.Ready.store(true, std::memory_order_release);
      while (!S.Go.load(std::memory_order_acquire))
        std::this_thread::yield();
      sys::WaitForFatalSignalHandler();
      S.Returned.store(true, std::memory_order_release);
    });

    while (!S.Ready.load(std::memory_order_acquire))
      std::this_thread::yield();

    sys::AddSignalHandler(
        [](void *Cookie) {
          // Must return immediately when called on the handler's own thread.
          sys::WaitForFatalSignalHandler();
          auto *ST = static_cast<State *>(Cookie);
          ST->Go.store(true, std::memory_order_release);
          struct timespec TS = {0, 300 * 1000 * 1000}; // 300 ms
          nanosleep(&TS, nullptr);
          if (ST->Returned.load(std::memory_order_acquire))
            _exit(42);
        },
        &S);

    Worker.detach();
    abort();
  };

  EXPECT_EXIT(Run(), ::testing::KilledBySignal(SIGABRT), "");
}
#endif
