//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PROCESS_WASM_PROCESSWASM_H
#define LLDB_SOURCE_PLUGINS_PROCESS_WASM_PROCESSWASM_H

#include "Plugins/ObjectFile/wasm/WasmAddress.h"
#include "Plugins/Process/gdb-remote/ProcessGDBRemote.h"
#include "Utility/WasmVirtualRegisters.h"
#include <map>
#include <mutex>
#include <vector>

namespace lldb_private {
namespace wasm {

/// ProcessWasm provides the access to the Wasm program state
/// retrieved from the Wasm engine.
class ProcessWasm : public process_gdb_remote::ProcessGDBRemote {
public:
  ProcessWasm(lldb::TargetSP target_sp, lldb::ListenerSP listener_sp);
  ~ProcessWasm() override = default;

  static lldb::ProcessSP CreateInstance(lldb::TargetSP target_sp,
                                        lldb::ListenerSP listener_sp,
                                        const FileSpec *crash_file_path,
                                        bool can_connect);

  static void Initialize();
  static void DebuggerInitialize(Debugger &debugger);
  static void Terminate();

  static llvm::StringRef GetPluginNameStatic() { return "wasm"; }
  static llvm::StringRef GetPluginDescriptionStatic();

  llvm::StringRef GetPluginName() override;

  bool ShouldUseMemoryCache(const ProcessAddress &process_addr) override;

  size_t DoReadMemory(const ProcessAddress &vm_addr, void *buf, size_t size,
                      Status &error) override;

  size_t DoWriteMemory(lldb::addr_t vm_addr, const void *buf, size_t size,
                       Status &error) override;

  /// Values read out of a module's linear memory are plain 32-bit offsets:
  /// nothing in the wasm value itself says which module's memory it belongs
  /// to. LLDB, however, maps every module's data at a module-tagged address so
  /// that two modules cannot collide. Tag such an address so that it can be
  /// resolved against the section map - without this, no pointer read from
  /// memory resolves to a symbol, which is what makes dynamic (RTTI) type
  /// resolution and function-pointer naming fail.
  lldb::addr_t FixDataAddress(lldb::addr_t addr) override;
  lldb::addr_t FixAnyAddress(lldb::addr_t addr) override;

  bool CanDebug(lldb::TargetSP target_sp,
                bool plugin_specified_by_name) override;

  CFAComparison CompareCFAs(const StackID &lhs, const StackID &rhs) override;

  /// Retrieve the current call stack from the WebAssembly remote process.
  llvm::Expected<std::vector<lldb::addr_t>> GetWasmCallStack(lldb::tid_t tid);

  /// Query the value of a frame-scoped WebAssembly variable, which is a local
  /// or a value on the operand stack.
  llvm::Expected<lldb::DataBufferSP>
  GetWasmVariable(WasmVirtualRegisterKinds kind, uint32_t frame_index,
                  uint32_t index);

  /// Query the value of the global at \a index in the global index space of the
  /// module instance \a module_id names. An index only names a global together
  /// with an instance. Only a stub that advertises "qWasmInstance+" can be told
  /// which instance to read, so see CanNameInstance first.
  llvm::Expected<lldb::DataBufferSP> GetWasmGlobalForModule(uint32_t module_id,
                                                            uint32_t index);

  /// Query the value of a WebAssembly global through the frame at \a
  /// frame_index, which reaches only the globals of the module instance that
  /// frame is executing. This is the only scope a stub that cannot be told
  /// which instance to read offers.
  llvm::Expected<lldb::DataBufferSP> GetWasmGlobalForFrame(uint32_t frame_index,
                                                           uint32_t index);

  /// Whether the instance holding a global can be named to the stub, which
  /// needs both a valid id to name it by and a stub that accepts one. Where it
  /// cannot, a frame executing that instance has to stand in for it.
  bool CanNameInstance(uint32_t module_id);

protected:
  std::shared_ptr<process_gdb_remote::ThreadGDBRemote>
  CreateThread(lldb::tid_t tid) override;

private:
  friend class UnwindWasm;
  friend class ThreadWasm;

  /// Ask the WebAssembly stub for a single value, which comes back as the
  /// hex-encoded bytes of the whole value.
  llvm::Expected<lldb::DataBufferSP> SendWasmValueQuery(llvm::StringRef packet);

  /// Read a WebAssembly global of the module instance \a module_id names,
  /// through whichever scope that stub can be asked for it in.
  size_t ReadGlobal(uint32_t module_id, uint32_t index, void *buf, size_t size,
                    Status &error);

  /// The frame to read a global of \a module_id through, for a stub that cannot
  /// be told which instance to read. Fails when no frame is executing that
  /// module, which leaves its globals out of reach.
  llvm::Expected<uint32_t> GetFallbackFrameIndex(uint32_t module_id);

  /// The module whose linear memory an untagged address should be read from.
  /// Returns 0 when it cannot be determined.
  uint32_t GetCurrentModuleID();

  /// The module of the selected frame of the selected thread, or 0 if there is
  /// none. It asks the engine for the call stack of this stop if nothing has
  /// yet. It never builds or locks the frame list, so it is safe to call while
  /// frames are being built.
  uint32_t GetSelectedFrameModuleID();

  /// Add the current module's tag to a Memory-space address that does not
  /// already carry one. Code (Object-space) addresses are left alone.
  lldb::addr_t TagDataAddress(lldb::addr_t addr);

  /// The call stack of a thread as last fetched from the engine, and the stop
  /// it was fetched at.
  struct CachedCallStack {
    uint32_t stop_id = 0;
    std::vector<lldb::addr_t> pcs;
  };

  /// Guards m_call_stacks and m_current_module_id. It is a leaf lock: nothing
  /// else is acquired while holding it.
  std::mutex m_call_stack_mutex;
  std::map<lldb::tid_t, CachedCallStack> m_call_stacks;

  /// The module we last saw executing, taken from the top of the Wasm call
  /// stack. Used to disambiguate untagged addresses when the selected frame
  /// cannot be determined.
  uint32_t m_current_module_id = 0;

  lldb::DynamicRegisterInfoSP &GetRegisterInfo() { return m_register_info_sp; }

  ProcessWasm(const ProcessWasm &);
  const ProcessWasm &operator=(const ProcessWasm &) = delete;
};

} // namespace wasm
} // namespace lldb_private

#endif
