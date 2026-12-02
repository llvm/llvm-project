//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TOOLS_LLDB_DAP_SERVER_H
#define LLDB_TOOLS_LLDB_DAP_SERVER_H

#include "DAP.h"
#include "DAPLog.h"
#include "lldb/Host/MainLoopBase.h"
#include "lldb/Host/Socket.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>

namespace lldb_dap {

/// Run the server on the provided protocol and name, and print
/// `Listening for: <uris>` on stdout once it accepts clients. Each session uses
/// the provided session options as default.
///
/// An empty or non-positive `idle_timeout` keeps the server running forever
/// even when all the clients have disconnected. If `idle_timeout` is provided,
/// the server stops when no client is connected and the `idle_timeout` has
/// elapsed after the last client disconnected. Each client runs on its own
/// thread.
///
/// Before returning, it disconnects the sessions still running and waits for
/// them, also when its loop fails. It returns early only if setting up fails.
llvm::Error RunServer(lldb_private::Socket::SocketProtocol protocol,
                      llvm::StringRef name, SessionOptions options, Log &log,
                      std::optional<std::chrono::milliseconds> idle_timeout);

class Server : public std::enable_shared_from_this<Server> {
public:
  /// The server is always owned by a std::shared_ptr.
  static std::shared_ptr<Server>
  Create(SessionOptions options, Log &log,
         std::optional<std::chrono::milliseconds> idle_timeout);

  /// Returns the unique number for this client starts from from 0.
  uint32_t OnClientConnected();

  void OnClientDisconnected(lldb_private::MainLoopBase &loop);

  /// No client is connected: with a timeout, the server shuts down when it
  /// passes, unless a client connects meanwhile.
  void ScheduleShutdown(lldb_private::MainLoopBase &loop);

  void Serve(lldb_private::MainLoopBase &loop,
             std::unique_ptr<lldb_private::Socket> client_socket);

  /// Disconnects the sessions still running, asks their loops to stop, and
  /// waits for them to end. Returns an error if any session fails to
  /// disconnect.
  llvm::Error DisconnectSessions();

private:
  Server(SessionOptions options, Log &log,
         std::optional<std::chrono::milliseconds> idle_timeout);

  /// The idle timer: if the deadline passed with no client connected, the
  /// server shuts down, ending its loop. For a later deadline (the server went
  /// idle again since the timer was set), it waits on.
  void ShutdownIfIdle(lldb_private::MainLoopBase &loop);

  /// Arms the idle timer to call `ShutdownIfIdle` after `delay`.
  void ArmIdleTimer(lldb_private::MainLoopBase &loop,
                    std::chrono::steady_clock::duration delay);

  void AddSession(lldb_private::MainLoop *loop, DAP *dap);
  /// Removes the session of \p loop, and signals `m_session_removed` once its
  /// thread has exited.
  void RemoveSession(lldb_private::MainLoop *loop);

  struct State {
    size_t connected_clients = 0;
    /// The total number of clients that ever connected. Only grows, unlike
    /// `connected_clients`.
    uint32_t next_client_number = 0;
    /// The time point to shut down the server.
    std::chrono::steady_clock::time_point deadline;
    /// True if the idle timer is armed; see `ShutdownIfIdle`.
    bool timer_armed = false;
  };

  SessionOptions m_options;
  Log &m_log;
  std::optional<std::chrono::milliseconds> m_idle_timeout;

  std::mutex m_state_mutex;
  State m_state;

  std::mutex m_sessions_mutex;
  std::map<lldb_private::MainLoop *, DAP *> m_active_sessions;
  /// Signalled when a session is removed from `m_active_sessions`.
  std::condition_variable m_session_removed;
};

} // namespace lldb_dap

#endif // LLDB_TOOLS_LLDB_DAP_SERVER_H
