//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PLATFORM_GDBSTUBLAUNCHER_PLATFORMGDBSTUBLAUNCHER_H
#define LLDB_SOURCE_PLUGINS_PLATFORM_GDBSTUBLAUNCHER_PLATFORMGDBSTUBLAUNCHER_H

#include "lldb/Host/HostInfo.h"
#include "lldb/Host/HostThread.h"
#include "lldb/Target/RemoteAwarePlatform.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

namespace lldb_private {

/// Platform that, as one `process launch`, starts a local program serving a
/// gdb-remote stub and attaches to what it serves: a simulator, an emulator in
/// system mode, or a hypervisor with a gdb stub. The program is a shell command
/// with the chosen port substituted in, or passed in an environment variable.
///
/// Once the program is up, the platform connects ProcessGDBRemote to its stub,
/// or, for a program that serves a gdb-remote platform, attaches to one process
/// it lists. The program's process group is terminated when the debugged
/// process is killed, exits or is replaced by another launch. `process detach`
/// leaves it running.
///
/// One target at a time can have a program running: launching from another
/// target fails until the first target's process is killed, exits or detaches.
///
/// A platform for one kind of program derives from this one and overrides
/// GetLaunchConfig and SetUpLaunch to describe it, in place of the
/// platform.plugin.gdb-stub-launcher settings.
class PlatformGDBStubLauncher : public RemoteAwarePlatform {
public:
  enum class ConnectMode { GDBStub, RemotePlatform };

  /// Where the program's stdin, stdout and stderr go.
  enum class Output {
    /// stdin from /dev/null, stdout and stderr to a log file.
    Log,
    /// The debugged process's terminal, for a program whose output is the
    /// debugged process's output.
    Terminal,
  };

  /// The settings for one launch.
  struct LaunchConfig {
    /// Used only by the default SetUpLaunch.
    /// @{
    std::string command;
    std::string working_dir;
    std::string port_env_var;
    /// @}
    ConnectMode connect = ConnectMode::GDBStub;
    std::string connect_url;
    std::string attach;
    std::string ready_log;
    std::string ready_pattern;
    /// With ConnectMode::GDBStub, the process plugin that connects to the stub.
    std::string process_plugin = "gdb-remote";
    /// With ConnectMode::GDBStub, whether to wait until the stub listens before
    /// connecting, rather than relying on the process plugin's connect retry.
    bool wait_for_listen = true;
    Output output = Output::Log;
    /// With Output::Log, the log file. If empty, <plugin name>-<lldb pid>.log
    /// in the temporary directory.
    std::string log;
    bool require_hardware_breakpoints = false;
    /// How long, from launch, the program has to show ready_pattern, listen
    /// with wait_for_listen, and, with ConnectMode::RemotePlatform, list the
    /// process to attach to. For ServeRemotePlatform, how long it has to
    /// accept the platform connection.
    std::chrono::seconds timeout = std::chrono::seconds(120);
  };

  static void Initialize();
  static void Terminate();

  static llvm::StringRef GetPluginNameStatic() { return "gdb-stub-launcher"; }
  static llvm::StringRef GetPluginDescriptionStatic();

  llvm::StringRef GetPluginName() override { return GetPluginNameStatic(); }
  llvm::StringRef GetDescription() override {
    return GetPluginDescriptionStatic();
  }

  UserIDResolver &GetUserIDResolver() override {
    return HostInfo::GetUserIDResolver();
  }

  std::vector<ArchSpec>
  GetSupportedArchitectures(const ArchSpec &process_host_arch) override;

  lldb::ProcessSP DebugProcess(ProcessLaunchInfo &launch_info,
                               Debugger &debugger, Target &target,
                               Status &error) override;

  /// Check that \p config names everything its connect mode needs, naming every
  /// missing setting in one error.
  static llvm::Error CheckConfig(const LaunchConfig &config);

  /// \p command with every {port} replaced by \p port and every {executable} by
  /// \p executable, shell quoted.
  static std::string ExpandCommand(llvm::StringRef command, uint16_t port,
                                   llvm::StringRef executable);

  lldb::ProcessSP Attach(ProcessAttachInfo &attach_info, Debugger &debugger,
                         Target *target, Status &status) override {
    status = Status::FromErrorString("Not supported");
    return nullptr;
  }

  /// These list the processes of the platform server the last remote-platform
  /// launch attached through, so `platform process list` works, or else of the
  /// remote platform this platform is connected to. Without either, they list
  /// none.
  /// @{
  uint32_t FindProcesses(const ProcessInstanceInfoMatch &match_info,
                         ProcessInstanceInfoList &proc_infos) override;
  bool GetProcessInfo(lldb::pid_t pid, ProcessInstanceInfo &proc_info) override;
  /// @}

  void CalculateTrapHandlerSymbolNames() override {}

  /// The modules are files on the host, so the scripting resources in their
  /// dSYMs (Contents/Resources/Python) are found on the host filesystem,
  /// whatever OS the debugged process runs. Only PlatformDarwin looks for them.
  llvm::SmallDenseMap<FileSpec, LoadScriptFromSymFile>
  LocateExecutableScriptingResourcesForPlatform(
      Target *target, Module &module, Stream &feedback_stream) override {
    return Platform::GetHostPlatform()
        ->LocateExecutableScriptingResourcesForPlatform(target, module,
                                                        feedback_stream);
  }

  ~PlatformGDBStubLauncher() override;

protected:
  explicit PlatformGDBStubLauncher(bool is_host);

  /// The settings for the next launch. By default, the
  /// platform.plugin.gdb-stub-launcher settings, checked with CheckConfig.
  virtual llvm::Expected<LaunchConfig> GetLaunchConfig();

  /// Make \p launch_info start the program \p config describes, serving on
  /// \p port. \p launch_info arrives with the arguments, environment and
  /// working directory of \p target's launch, or none if \p target is null,
  /// and is launched in its own process group. By default, runs
  /// \p config.command with `/bin/sh -c`, in \p config.working_dir if set, with
  /// the launch environment plus \p config.port_env_var.
  virtual llvm::Error SetUpLaunch(const LaunchConfig &config,
                                  ProcessLaunchInfo &launch_info,
                                  Target *target, uint16_t port);

  /// A new, unconnected platform to connect to a gdb-remote platform server
  /// with. By default, remote-gdb-server.
  virtual lldb::PlatformSP CreateRemotePlatform();

  /// Launch the program GetLaunchConfig describes and connect
  /// m_remote_platform_sp to the gdb-remote platform server it serves on
  /// localhost at the chosen port, for a platform whose processes are attached
  /// to rather than launched. The program runs until this platform is destroyed
  /// or serves again; a previous program is terminated first. The config's
  /// connect mode, connect_url and attach are not used.
  llvm::Error ServeRemotePlatform();

private:
  class LauncherWatch;
  struct StartedProgram;
  using Deadline = std::chrono::steady_clock::time_point;

  /// Read the settings into a LaunchConfig.
  static LaunchConfig ReadConfig();

  /// Launch \p launch_info, set up by SetUpLaunch, in its own process group
  /// with the output \p config describes, and wait for \p config's ready log,
  /// filling in \p program.
  Status StartProgram(const LaunchConfig &config,
                      ProcessLaunchInfo &launch_info, StartedProgram &program);

  /// Terminate \p program, which never served, and return \p error with how it
  /// exited and where its output went.
  Status FailProgram(const StartedProgram &program, Status error);

  /// Connect \p config.process_plugin to the gdb stub on localhost:\p port.
  lldb::ProcessSP ConnectGDBStub(const LaunchConfig &config,
                                 ProcessLaunchInfo &launch_info, Target &target,
                                 uint16_t port, Status &error);

  /// Connect a remote platform to the program and attach to the process in
  /// \p config, once the program lists it, or fail at \p deadline.
  lldb::ProcessSP AttachRemotePlatform(const LaunchConfig &config,
                                       ProcessLaunchInfo &launch_info,
                                       Debugger &debugger, Target &target,
                                       Deadline deadline, Status &error);

  /// Poll until localhost:\p port is listening, the launched \p pid exits, or
  /// \p deadline passes. A boot can take far longer than ProcessGDBRemote's own
  /// connect retry (~5s), so we wait here first.
  static Status WaitForPortOpen(uint16_t port, lldb::pid_t pid,
                                Deadline deadline);

  /// Poll until text written to \p path after byte \p offset contains
  /// \p pattern, the launched \p pid exits, or \p deadline passes.
  static Status WaitForLogLine(llvm::StringRef path, uint64_t offset,
                               llvm::StringRef pattern, lldb::pid_t pid,
                               Deadline deadline);

  /// SIGTERM the program's process group. It is launched as a group leader, so
  /// this reaps everything it started, not just the `sh` wrapper.
  static void TerminateLaunched(lldb::pid_t pid);

  /// Take ownership of the program \p pid, terminating it once \p process_sp
  /// exits or goes away. A detach leaves it running.
  void WatchLauncher(lldb::pid_t pid, const lldb::ProcessSP &process_sp);

  /// Terminate the current program, unless its process detached, and wait up
  /// to \p wait for its process group to exit.
  void ReleaseLauncher(std::chrono::seconds wait);

  /// Whether the current program still serves a live process of a target
  /// other than \p target.
  bool LauncherServesOtherTarget(const Target &target);

  static lldb::PlatformSP CreateInstance(bool force, const ArchSpec *arch);
  static void DebuggerInitialize(Debugger &debugger);

  std::unique_ptr<LauncherWatch> m_launcher;
  /// Runs m_launcher's watcher; joined before m_launcher is destroyed.
  HostThread m_launcher_thread;
  /// The platform server the last remote-platform launch attached through. It
  /// only lists processes: files and shells stay with this platform.
  lldb::PlatformSP m_attach_platform_sp;
  /// The program ServeRemotePlatform launched.
  lldb::pid_t m_server_pid = LLDB_INVALID_PROCESS_ID;
};

} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_PLATFORM_GDBSTUBLAUNCHER_PLATFORMGDBSTUBLAUNCHER_H
