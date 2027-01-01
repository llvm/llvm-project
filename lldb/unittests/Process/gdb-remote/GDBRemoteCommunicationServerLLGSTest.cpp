//===-- GDBRemoteCommunicationServerLLGSTest.cpp --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Process/gdb-remote/GDBRemoteCommunicationServerLLGS.h"
#include "GDBRemoteTestUtils.h"
#include "Plugins/Process/gdb-remote/LLDBServerAcceleratorPlugin.h"
#include "lldb/Host/MainLoop.h"
#include "lldb/Host/common/NativeProcessProtocol.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/StringExtractorGDBRemote.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Process.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <memory>
#include <string>
#include <vector>

using namespace lldb_private;
using namespace lldb_private::process_gdb_remote;

class TestGDBRemoteCommunicationServerLLGS
    : public GDBRemoteCommunicationServerLLGS {
public:
  using GDBRemoteCommunicationServerLLGS::GDBRemoteCommunicationServerLLGS;
  using GDBRemoteCommunicationServerLLGS::Handle_qProcessInfo;
  using GDBRemoteCommunicationServerLLGS::XMLEncodeAttributeValue;

  void SetCurrentProcess(NativeProcessProtocol *process) {
    m_current_process = process;
  }

  void DisableAcks() { m_send_acks = false; }
};

TEST(GDBRemoteCommunicationServerLLGSTest, XMLEncodeAttributeValue) {
  EXPECT_EQ(TestGDBRemoteCommunicationServerLLGS::XMLEncodeAttributeValue(
                "type<>&\"'"),
            "type&lt;&gt;&amp;&quot;&apos;");
}

TEST(GDBRemoteCommunicationServerLLGSTest, LLGSArgToURL) {
  // LLGS new-style URLs should be passed through (indepenently of
  // --reverse-connect)
  EXPECT_EQ(LLGSArgToURL("listen://127.0.0.1:1234", false),
            "listen://127.0.0.1:1234");
  EXPECT_EQ(LLGSArgToURL("listen://127.0.0.1:1234", true),
            "listen://127.0.0.1:1234");
  EXPECT_EQ(LLGSArgToURL("connect://127.0.0.1:1234", false),
            "connect://127.0.0.1:1234");
  EXPECT_EQ(LLGSArgToURL("connect://127.0.0.1:1234", true),
            "connect://127.0.0.1:1234");

  // LLGS legacy listen URLs should be converted if !reverse_connect
  EXPECT_EQ(LLGSArgToURL("tcp://127.0.0.1:1234", false),
            "listen://127.0.0.1:1234");
  EXPECT_EQ(LLGSArgToURL("unix:///tmp/foo", false), "unix-accept:///tmp/foo");
  EXPECT_EQ(LLGSArgToURL("unix-abstract://foo", false),
            "unix-abstract-accept://foo");

  // LLGS legacy listen URLs carrying a Windows drive-letter path (in RFC 8089
  // "/C:/..." form) should be converted, keeping the path intact.
  EXPECT_EQ(LLGSArgToURL("unix:///C:/Users/a/foo", false),
            "unix-accept:///C:/Users/a/foo");

  // Same for a Windows UNC path (in "//server/share/..." form).
  EXPECT_EQ(LLGSArgToURL("unix:////server/share/foo", false),
            "unix-accept:////server/share/foo");

  // LLGS listen host:port pairs should be converted to listen://
  EXPECT_EQ(LLGSArgToURL("127.0.0.1:1234", false), "listen://127.0.0.1:1234");
  EXPECT_EQ(LLGSArgToURL("[::1]:1234", false), "listen://[::1]:1234");
  EXPECT_EQ(LLGSArgToURL("localhost:1234", false), "listen://localhost:1234");
  EXPECT_EQ(LLGSArgToURL("*:1234", false), "listen://*:1234");

  // LLGS listen :port special-case should be converted to listen://
  EXPECT_EQ(LLGSArgToURL(":1234", false), "listen://localhost:1234");

  // LLGS listen UNIX sockets should be converted to unix-accept://
  EXPECT_EQ(LLGSArgToURL("/tmp/foo", false), "unix-accept:///tmp/foo");
  EXPECT_EQ(LLGSArgToURL("127.0.0.1", false), "unix-accept://127.0.0.1");
  EXPECT_EQ(LLGSArgToURL("[::1]", false), "unix-accept://[::1]");
  EXPECT_EQ(LLGSArgToURL("[[::1]:1234]", false), "unix-accept://[[::1]:1234]");
  EXPECT_EQ(LLGSArgToURL("localhost", false), "unix-accept://localhost");
  EXPECT_EQ(LLGSArgToURL(":frobnicate", false), "unix-accept://:frobnicate");

  // LLGS reverse connect host:port pairs should be converted to connect://
  EXPECT_EQ(LLGSArgToURL("127.0.0.1:1234", true), "connect://127.0.0.1:1234");
  EXPECT_EQ(LLGSArgToURL("[::1]:1234", true), "connect://[::1]:1234");
  EXPECT_EQ(LLGSArgToURL("localhost:1234", true), "connect://localhost:1234");

  // with LLGS reverse connect, anything else goes as unix-connect://
  EXPECT_EQ(LLGSArgToURL("/tmp/foo", true), "unix-connect:///tmp/foo");
  EXPECT_EQ(LLGSArgToURL("127.0.0.1", true), "unix-connect://127.0.0.1");
  EXPECT_EQ(LLGSArgToURL("[::1]", true), "unix-connect://[::1]");
  EXPECT_EQ(LLGSArgToURL("[[::1]:1234]", true), "unix-connect://[[::1]:1234]");
  EXPECT_EQ(LLGSArgToURL("localhost", true), "unix-connect://localhost");
  EXPECT_EQ(LLGSArgToURL(":frobnicate", true), "unix-connect://:frobnicate");
}

TEST(GDBRemoteCommunicationServerLLGSTest, qProcessInfoAccelerator) {
  class DummyManager : public NativeProcessProtocol::Manager {
  public:
    using Manager::Manager;
    llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
    Launch(ProcessLaunchInfo &,
           NativeProcessProtocol::NativeDelegate &) override {
      return llvm::createStringError("unimplemented");
    }
    llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
    Attach(lldb::pid_t, NativeProcessProtocol::NativeDelegate &) override {
      return llvm::createStringError("unimplemented");
    }
  };

  class DummyPlugin : public lldb_server::LLDBServerAcceleratorPlugin {
  public:
    using LLDBServerAcceleratorPlugin::LLDBServerAcceleratorPlugin;
    llvm::StringRef GetPluginName() override { return "dummy-accel"; }
    std::optional<AcceleratorActions> GetInitializeActions() override {
      return std::nullopt;
    }
    llvm::Expected<AcceleratorBreakpointHitResponse>
    BreakpointWasHit(AcceleratorBreakpointHitArgs &) override {
      return llvm::createStringError("unimplemented");
    }
    void NativeProcessDidExit(const WaitStatus &) override {}
  };

  class DummyDelegate : public NativeProcessProtocol::NativeDelegate {
  public:
    void InitializeDelegate(NativeProcessProtocol *) override {}
    void ProcessStateChanged(NativeProcessProtocol *,
                             lldb::StateType) override {}
    void DidExec(NativeProcessProtocol *) override {}
    void NewSubprocess(NativeProcessProtocol *,
                       std::unique_ptr<NativeProcessProtocol>) override {}
  };

  class DummyNativeProcess : public NativeProcessProtocol {
  public:
    DummyNativeProcess(lldb::pid_t pid, const ArchSpec &arch,
                       NativeDelegate &delegate)
        : NativeProcessProtocol(pid, -1, delegate), m_arch(arch) {}
    Status Resume(const ResumeActionList &) override { return Status(); }
    Status Halt() override { return Status(); }
    Status Detach() override { return Status(); }
    Status Signal(int) override { return Status(); }
    Status Kill() override { return Status(); }
    Status ReadMemory(const ProcessAddress &, void *, size_t,
                      size_t &) override {
      return Status();
    }
    Status DoWriteMemory(lldb::addr_t, const void *, size_t,
                         size_t &) override {
      return Status();
    }
    lldb::addr_t GetSharedLibraryInfoAddress() override {
      return LLDB_INVALID_ADDRESS;
    }
    size_t UpdateThreads() override { return 0; }
    const ArchSpec &GetArchitecture() const override { return m_arch; }
    Status SetBreakpoint(lldb::addr_t, uint32_t, bool) override {
      return Status();
    }
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
    GetAuxvData() const override {
      return std::make_error_code(std::errc::not_supported);
    }
    Status GetLoadedModuleFileSpec(const char *, FileSpec &) override {
      return Status();
    }
    Status GetFileLoadAddress(const llvm::StringRef &,
                              lldb::addr_t &) override {
      return Status();
    }

  private:
    ArchSpec m_arch;
  };

  MainLoop mainloop;
  DummyManager manager(mainloop);
  TestGDBRemoteCommunicationServerLLGS server(mainloop, manager, "test.llgs");
  server.DisableAcks();
  std::vector<std::string> packets;
  server.SetConnection(std::make_unique<MockConnection>(packets));

  DummyDelegate delegate;
  constexpr lldb::pid_t kSyntheticPid = 0x7ffffffe;
  DummyNativeProcess process(kSyntheticPid, ArchSpec("riscv64-unknown-unknown"),
                             delegate);
  server.SetCurrentProcess(&process);

  // Without an accelerator plugin, an unresolvable PID returns E01.
  StringExtractorGDBRemote packet("qProcessInfo");
  server.Handle_qProcessInfo(packet);
  ASSERT_EQ(packets.size(), 1u);
  EXPECT_THAT(packets[0], testing::StartsWith("$E01#"));

  // With an accelerator plugin, qProcessInfo uses the accelerator's PID and
  // architecture instead of probing the host process table (even if the PID
  // matches a live host process).
  const std::string expected_triple =
      "triple:" +
      llvm::toHex(process.GetArchitecture().GetTriple().getTriple(),
                  /*LowerCase=*/true) +
      ";";
  packets.clear();
  DummyPlugin plugin(server, mainloop);
  server.SetConnectionAcceleratorPlugin(plugin);
  server.Handle_qProcessInfo(packet);
  ASSERT_EQ(packets.size(), 1u);
  EXPECT_THAT(packets[0], testing::HasSubstr("pid:7ffffffe;"));
  EXPECT_THAT(packets[0], testing::HasSubstr(expected_triple));

  packets.clear();
  DummyNativeProcess colliding_process(llvm::sys::Process::getProcessId(),
                                       ArchSpec("riscv64-unknown-unknown"),
                                       delegate);
  server.SetCurrentProcess(&colliding_process);
  server.Handle_qProcessInfo(packet);
  ASSERT_EQ(packets.size(), 1u);
  EXPECT_THAT(packets[0], testing::HasSubstr(expected_triple));
}
