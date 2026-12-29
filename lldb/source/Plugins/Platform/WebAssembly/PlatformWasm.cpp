//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Platform/WebAssembly/PlatformWasm.h"
#include "Plugins/Platform/WebAssembly/PlatformWasmRemoteGDBServer.h"
#include "Plugins/Platform/WebAssembly/PlatformWebInspectorWasm.h"
#include "Plugins/Process/wasm/ProcessWasm.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/Host.h"
#include "lldb/Host/ProcessLaunchInfo.h"
#include "lldb/Interpreter/OptionValueProperties.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/Environment.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/ErrorExtras.h"

using namespace lldb;
using namespace lldb_private;

LLDB_PLUGIN_DEFINE(PlatformWasm)

namespace {
#define LLDB_PROPERTIES_platformwasm
#include "PlatformWasmProperties.inc"

enum {
#define LLDB_PROPERTIES_platformwasm
#include "PlatformWasmPropertiesEnum.inc"
};

class PluginProperties : public Properties {
public:
  PluginProperties() {
    m_collection_sp = std::make_shared<OptionValueProperties>(
        PlatformWasm::GetPluginNameStatic());
    m_collection_sp->Initialize(g_platformwasm_properties_def);
  }

  FileSpec GetRuntimePath() const {
    return GetPropertyAtIndexAs<FileSpec>(ePropertyRuntimePath, {});
  }

  Args GetRuntimeArgs() const {
    Args result;
    m_collection_sp->GetPropertyAtIndexAsArgs(ePropertyRuntimeArgs, result);
    return result;
  }

  llvm::StringRef GetPortArg() const {
    return GetPropertyAtIndexAs<llvm::StringRef>(ePropertyPortArg, {});
  }

  llvm::StringRef GetEnvArg() const {
    return GetPropertyAtIndexAs<llvm::StringRef>(ePropertyEnvArg, {});
  }
};

} // namespace

static PluginProperties &GetGlobalProperties() {
  static PluginProperties g_settings;
  return g_settings;
}

llvm::StringRef PlatformWasm::GetPluginDescriptionStatic() {
  return "Platform for debugging Wasm";
}

void PlatformWasm::Initialize() {
  PlatformWebInspectorWasm::Initialize();
  PluginManager::RegisterPlugin(
      GetPluginNameStatic(), GetPluginDescriptionStatic(),
      PlatformWasm::CreateInstance, PlatformWasm::DebuggerInitialize);
}

void PlatformWasm::Terminate() {
  PluginManager::UnregisterPlugin(PlatformWasm::CreateInstance);
  PlatformWebInspectorWasm::Terminate();
}

void PlatformWasm::DebuggerInitialize(Debugger &debugger) {
  if (!PluginManager::GetSettingForPlatformPlugin(debugger,
                                                  GetPluginNameStatic())) {
    PluginManager::CreateSettingForPlatformPlugin(
        debugger, GetGlobalProperties().GetValueProperties(),
        "Properties for the wasm platform plugin.",
        /*is_global_property=*/true);
  }
}

PlatformSP PlatformWasm::CreateInstance(bool force, const ArchSpec *arch) {
  Log *log = GetLog(LLDBLog::Platform);
  LLDB_LOG(log, "force = {0}, arch = ({1}, {2})", force,
           arch ? arch->GetArchitectureName() : "<null>",
           arch ? arch->GetTriple().getTriple() : "<null>");

  bool create = force;
  if (!create && arch && arch->IsValid()) {
    const llvm::Triple &triple = arch->GetTriple();
    switch (triple.getArch()) {
    case llvm::Triple::wasm32:
    case llvm::Triple::wasm64:
      create = true;
      break;
    default:
      break;
    }
  }

  LLDB_LOG(log, "create = {0}", create);
  return create ? PlatformSP(new PlatformWasm()) : PlatformSP();
}

std::vector<ArchSpec>
PlatformWasm::GetSupportedArchitectures(const ArchSpec &process_host_arch) {
  return {ArchSpec("wasm32"), ArchSpec("wasm64")};
}

lldb::ProcessSP PlatformWasm::Attach(ProcessAttachInfo &attach_info,
                                     Debugger &debugger, Target *target,
                                     Status &status) {
  if (m_remote_platform_sp)
    return m_remote_platform_sp->Attach(attach_info, debugger, target, status);

  status = Status::FromErrorString(
      "attaching is only supported when connected to a remote Wasm platform");
  return nullptr;
}

Args PlatformWasm::MakeRuntimeCommand(llvm::StringRef runtime_path,
                                      const Args &runtime_args,
                                      llvm::StringRef port_arg, uint16_t port,
                                      llvm::StringRef env_arg,
                                      const Environment &env,
                                      llvm::StringRef module_path,
                                      const Args &inferior_args) {
  Args args({runtime_path});
  args.AppendArguments(runtime_args);
  args.AppendArgument(llvm::formatv("{0}{1}", port_arg, port).str());

  if (!env_arg.empty())
    for (const auto &kv : env)
      args.AppendArgument(
          llvm::formatv("{0}{1}", env_arg, Environment::compose(kv)).str());

  // The runtime resolves the module as a host path, while arg0 is the name the
  // platform reports for the executable and need not resolve here.
  Args module_args = inferior_args;
  if (!module_path.empty()) {
    if (module_args.GetArgumentCount() > 0)
      module_args.ReplaceArgumentAtIndex(0, module_path);
    else
      module_args.AppendArgument(module_path);
  }
  args.AppendArguments(module_args);

  return args;
}

llvm::Expected<PlatformGDBStubLauncher::LaunchConfig>
PlatformWasm::GetLaunchConfig() {
  LaunchConfig config;
  config.process_plugin = wasm::ProcessWasm::GetPluginNameStatic().str();
  // ProcessGDBRemote's connect retry covers a runtime's startup.
  config.wait_for_listen = false;
  // The runtime's output is the module's output.
  config.output = Output::Terminal;
  return config;
}

llvm::Error PlatformWasm::SetUpLaunch(const LaunchConfig &config,
                                      ProcessLaunchInfo &launch_info,
                                      Target *target, uint16_t port) {
  const PluginProperties &properties = GetGlobalProperties();

  FileSpec runtime = properties.GetRuntimePath();
  FileSystem::Instance().ResolveExecutableLocation(runtime);
  if (!FileSystem::Instance().Exists(runtime))
    return llvm::createStringErrorV("WebAssembly runtime does not exist: {0}",
                                    runtime.GetPath());

  std::string module_path;
  if (target)
    if (ModuleSP exe_module_sp = target->GetExecutableModule())
      module_path = exe_module_sp->GetFileSpec().GetPath();

  Args args = MakeRuntimeCommand(
      runtime.GetPath(), properties.GetRuntimeArgs(), properties.GetPortArg(),
      port, properties.GetEnvArg(), launch_info.GetEnvironment(), module_path,
      launch_info.GetArguments());
  launch_info.SetArguments(args, true);
  // The runtime itself runs with the host environment.
  launch_info.GetEnvironment() = Host::GetEnvironment();
  return llvm::Error::success();
}

PlatformSP PlatformWasm::CreateRemotePlatform() {
  return std::make_shared<PlatformWasmRemoteGDBServer>();
}

lldb::ProcessSP PlatformWasm::DebugProcess(ProcessLaunchInfo &launch_info,
                                           Debugger &debugger, Target &target,
                                           Status &error) {
  if (m_remote_platform_sp)
    return m_remote_platform_sp->DebugProcess(launch_info, debugger, target,
                                              error);
  return PlatformGDBStubLauncher::DebugProcess(launch_info, debugger, target,
                                               error);
}

Status PlatformWasm::ConnectRemote(Args &args) {
  if (IsHost())
    return Status::FromErrorString(
        "can't connect to the host platform, always connected");

  if (!m_remote_platform_sp)
    m_remote_platform_sp = CreateRemotePlatform();

  return m_remote_platform_sp->ConnectRemote(args);
}
