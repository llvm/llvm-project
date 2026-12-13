//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Server.h"
#include "Handler/RequestHandler.h"
#include "Handler/ResponseHandler.h"
#include "Transport.h"
#include "lldb/Host/MainLoop.h"
#include "lldb/Utility/Status.h"
#include "lldb/lldb-forward.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Signals.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"
#include <cassert>
#include <chrono>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

using namespace lldb_dap;
using lldb_private::MainLoop;
using lldb_private::MainLoopBase;
using lldb_private::Socket;
using lldb_private::Status;

llvm::Error
lldb_dap::RunServer(Socket::SocketProtocol protocol, llvm::StringRef name,
                    SessionOptions options, Log &log,
                    std::optional<std::chrono::milliseconds> idle_timeout) {
  std::shared_ptr<Server> server =
      Server::Create(std::move(options), log, idle_timeout);

  Status status;
  std::unique_ptr<Socket> listener = Socket::Create(protocol, status);
  if (status.Fail())
    return status.takeError();

  status = listener->Listen(name, /*backlog=*/5);
  if (status.Fail())
    return status.takeError();

  static MainLoop server_loop;
  auto accept_handles = listener->Accept(
      server_loop, [server](std::unique_ptr<Socket> client_socket) {
        server->Serve(server_loop, std::move(client_socket));
      });
  if (!accept_handles)
    return accept_handles.takeError();

  llvm::sys::SetInterruptFunction([] {
    server_loop.AddPendingCallback(
        [](MainLoopBase &loop) { loop.RequestTermination(); });
  });

  // Print the address only once an interrupt shuts the server down cleanly:
  // whoever started the server may stop it as soon as it reads this line.
  std::string listening_uris =
      llvm::join(listener->GetListeningConnectionURI(), ", ");
  DAP_LOG(log, "started with connection listeners {0}", listening_uris);
  llvm::outs() << "Listening for: " << listening_uris << "\n";
  // Ensure listening address are flushed for calles to retrieve the resolve
  // address.
  llvm::outs().flush();

  server->ScheduleShutdown(server_loop);
  Status run_status = server_loop.Run();

  llvm::sys::SetInterruptFunction(nullptr);

  DAP_LOG(log, "server shutting down, disconnecting remaining clients");
  // Even when the loop failed, the sessions are disconnected first.
  llvm::Error disconnect_error = server->DisconnectSessions();
  if (run_status.Fail())
    return llvm::joinErrors(run_status.takeError(),
                            std::move(disconnect_error));
  return disconnect_error;
}

std::shared_ptr<Server>
Server::Create(SessionOptions options, Log &log,
               std::optional<std::chrono::milliseconds> idle_timeout) {
  // A timeout that isn't positive is none.
  if (idle_timeout && idle_timeout->count() <= 0)
    idle_timeout.reset();

  return std::shared_ptr<Server>(
      new Server(std::move(options), log, idle_timeout));
}

Server::Server(SessionOptions options, Log &log,
               std::optional<std::chrono::milliseconds> idle_timeout)
    : m_options(std::move(options)), m_log(log), m_idle_timeout(idle_timeout) {}

uint32_t Server::OnClientConnected() {
  std::lock_guard<std::mutex> guard(m_state_mutex);
  ++m_state.connected_clients;
  return m_state.next_client_number++;
}

void Server::OnClientDisconnected(MainLoopBase &loop) {
  {
    std::lock_guard<std::mutex> guard(m_state_mutex);
    assert(m_state.connected_clients > 0 &&
           "a client left that never connected.");

    --m_state.connected_clients;
    if (m_state.connected_clients > 0)
      return;
  }
  ScheduleShutdown(loop);
}

void Server::ScheduleShutdown(MainLoopBase &loop) {
  if (!m_idle_timeout) // Nothing to schedule.
    return;

  std::lock_guard<std::mutex> guard(m_state_mutex);
  std::chrono::milliseconds idle_timeout = *m_idle_timeout;
  m_state.deadline = std::chrono::steady_clock::now() + idle_timeout;

  if (!m_state.timer_armed) {
    m_state.timer_armed = true;
    DAP_LOG(m_log,
            "idle timer armed: shutting down in {0} if no client connects",
            idle_timeout);

    ArmIdleTimer(loop, idle_timeout);
  }
}

void Server::ArmIdleTimer(MainLoopBase &loop,
                          std::chrono::steady_clock::duration delay) {
  loop.AddCallback([server = shared_from_this()](
                       MainLoopBase &loop) { server->ShutdownIfIdle(loop); },
                   delay);
}

void Server::ShutdownIfIdle(MainLoopBase &loop) {
  std::lock_guard<std::mutex> guard(m_state_mutex);
  m_state.timer_armed = false;
  // A client connected: the next one to leave sets a new deadline.
  if (m_state.connected_clients > 0) {
    DAP_LOG(m_log, "idle timer stopped: a client connected");
    return;
  }

  const auto time_now = std::chrono::steady_clock::now();
  if (time_now < m_state.deadline) {
    m_state.timer_armed = true;

    const auto time_left = m_state.deadline - time_now;
    DAP_LOG(m_log,
            "idle timer re-armed: shutting down in {0} if no client connects",
            std::chrono::duration_cast<std::chrono::milliseconds>(time_left));
    ArmIdleTimer(loop, time_left);
    return;
  }

  DAP_LOG(m_log, "server requested shutdown: no client connected for {0}",
          *m_idle_timeout);
  loop.RequestTermination();
}

void Server::Serve(MainLoopBase &loop, std::unique_ptr<Socket> client_socket) {
  const uint32_t client_number = OnClientConnected();
  const std::string client_name = llvm::formatv("conn{0}", client_number);
  lldb::IOObjectSP client_io(std::move(client_socket));

  // Move the client into a background thread to unblock accepting the next
  // client.
  std::thread session_thread([this, keep_server_alive = shared_from_this(),
                              &server_loop = loop, client_name, client_io] {
    const llvm::scope_exit notify_disconnected(
        [this, &server_loop] { OnClientDisconnected(server_loop); });

    llvm::set_thread_name(client_name + ".runloop");
    DAP_LOG(m_log, "client `{}` connected", client_name);

    Log client_log = m_log.WithPrefix("(" + client_name + ")");
    MainLoop client_loop;
    Transport transport(client_log, client_loop, client_io, client_io);
    DAP dap(client_name, m_options, client_log, transport, client_loop);

    if (llvm::Error err = dap.ConfigureIO()) {
      DAP_LOG(client_log, "error: Failed to configure stdout redirect: {}",
              llvm::toStringWithoutConsuming(err));
      llvm::logAllUnhandledErrors(std::move(err), llvm::errs(),
                                  "Failed to configure stdout redirect: ");
      return;
    }

    AddSession(&client_loop, &dap);

    if (llvm::Error err = dap.Loop()) {
      DAP_LOG(client_log, "error: {}", llvm::toStringWithoutConsuming(err));
      llvm::logAllUnhandledErrors(std::move(err), llvm::errs(),
                                  "DAP session (" + client_name + ") error: ");
    }

    DAP_LOG(m_log, "client `{}` disconnected", client_name);
    RemoveSession(&client_loop);
  });
  session_thread.detach();
}

void Server::AddSession(MainLoop *loop, DAP *dap) {
  std::lock_guard<std::mutex> guard(m_sessions_mutex);
  m_active_sessions[loop] = dap;
}

void Server::RemoveSession(MainLoop *loop) {
  std::unique_lock<std::mutex> lock(m_sessions_mutex);
  m_active_sessions.erase(loop);
  std::notify_all_at_thread_exit(m_session_removed, std::move(lock));
}

llvm::Error Server::DisconnectSessions() {
  std::unique_lock<std::mutex> lock(m_sessions_mutex);
  bool disconnect_failed = false;
  for (auto [loop, dap] : m_active_sessions) {
    if (llvm::Error err = dap->Disconnect()) {
      disconnect_failed = true;
      llvm::WithColor::error() << "DAP client disconnected failed: "
                               << llvm::toString(std::move(err)) << "\n";
    }
    loop->AddPendingCallback(
        [](MainLoopBase &loop) { loop.RequestTermination(); });
  }

  m_session_removed.wait(lock, [this] { return m_active_sessions.empty(); });
  if (disconnect_failed)
    return llvm::createStringError("disconnecting all clients failed");
  return llvm::Error::success();
}
