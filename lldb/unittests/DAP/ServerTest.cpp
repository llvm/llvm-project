//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Server.h"
#include "DAPLog.h"
#include "lldb/Host/MainLoop.h"
#include "lldb/Host/MainLoopBase.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"
#include <chrono>
#include <memory>
#include <thread>

using namespace lldb_dap;
using lldb_private::MainLoop;
using lldb_private::MainLoopBase;
using namespace std::chrono_literals;

namespace {
class ServerTest : public testing::Test {
protected:
  std::shared_ptr<Server>
  MakeServer(std::optional<std::chrono::milliseconds> idle_timeout) {
    return Server::Create(SessionOptions(), log, idle_timeout);
  }

  /// Ends the server loop after `delay` and records that it did.
  void ForceTerminateAfter(MainLoopBase &loop,
                           std::chrono::milliseconds delay) {
    loop.AddCallback(
        [this](MainLoopBase &loop) {
          terminated_by_test = true;
          loop.RequestTermination();
        },
        delay);
  }

  Log::Mutex log_mutex;
  Log log{llvm::nulls(), log_mutex};
  bool terminated_by_test = false;
};
} // namespace

TEST_F(ServerTest, ShutsDownWhenIdleAtStart) {
  auto server = MakeServer(10ms);
  MainLoop loop;
  const auto started = std::chrono::steady_clock::now();

  server->ScheduleShutdown(loop);
  ForceTerminateAfter(loop, 5s);
  ASSERT_TRUE(loop.Run().Success());

  EXPECT_FALSE(terminated_by_test);
  EXPECT_GE(std::chrono::steady_clock::now() - started, 10ms);
}

TEST_F(ServerTest, AConnectedClientKeepsServerUp) {
  auto server = MakeServer(10ms);
  MainLoop loop;

  EXPECT_EQ(server->OnClientConnected(), 0U);
  server->ScheduleShutdown(loop);
  ForceTerminateAfter(loop, 100ms);
  ASSERT_TRUE(loop.Run().Success());

  EXPECT_TRUE(terminated_by_test);
}

TEST_F(ServerTest, IdleTimeoutResetsWhenClientDisconnects) {
  auto server = MakeServer(100ms);
  MainLoop loop;
  const auto started = std::chrono::steady_clock::now();

  server->ScheduleShutdown(loop);
  // A client comes and goes before the timeout: the deadline moves to 140ms,
  // and the first timer, due at 100ms, waits on.
  loop.AddCallback(
      [&](MainLoopBase &) { EXPECT_EQ(server->OnClientConnected(), 0U); },
      20ms);
  loop.AddCallback(
      [&](MainLoopBase &loop) { server->OnClientDisconnected(loop); }, 40ms);

  ForceTerminateAfter(loop, 5s);
  ASSERT_TRUE(loop.Run().Success());

  EXPECT_FALSE(terminated_by_test);
  EXPECT_GE(std::chrono::steady_clock::now() - started, 140ms);
}

TEST_F(ServerTest, NoIdleTimeoutServerRunsForever) {
  std::shared_ptr<Server> server = MakeServer(std::nullopt);
  MainLoop loop;

  server->ScheduleShutdown(loop);
  ForceTerminateAfter(loop, 50ms);
  EXPECT_FALSE(terminated_by_test);
  ASSERT_TRUE(loop.Run().Success());

  EXPECT_TRUE(terminated_by_test);
}

TEST_F(ServerTest, ZeroIdleTimeoutServerRunsForever) {
  std::shared_ptr<Server> server = MakeServer(0ms);
  MainLoop loop;

  server->ScheduleShutdown(loop);
  ForceTerminateAfter(loop, 50ms);
  EXPECT_FALSE(terminated_by_test);
  ASSERT_TRUE(loop.Run().Success());

  EXPECT_TRUE(terminated_by_test);
}

TEST_F(ServerTest, LastClientStopsTheServer) {
  std::shared_ptr<Server> server = MakeServer(10ms);
  MainLoop loop;

  server->OnClientConnected();
  std::thread session([&] { server->OnClientDisconnected(loop); });
  session.join();

  ForceTerminateAfter(loop, 5s);
  ASSERT_TRUE(loop.Run().Success());
  EXPECT_FALSE(terminated_by_test);
}
