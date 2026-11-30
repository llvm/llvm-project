//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ProcessWasm.h"
#include "ThreadWasm.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Section.h"
#include "lldb/Core/Value.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Target/StackFrame.h"
#include "lldb/Target/StackFrameList.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/Thread.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/State.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/ErrorExtras.h"
#include <cstring>
#include <optional>

#include "lldb/Target/UnixSignals.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::process_gdb_remote;
using namespace lldb_private::wasm;

LLDB_PLUGIN_DEFINE(ProcessWasm)

ProcessWasm::ProcessWasm(lldb::TargetSP target_sp, ListenerSP listener_sp)
    : ProcessGDBRemote(target_sp, listener_sp) {
  assert(target_sp);
  // Wasm doesn't have any Unix-like signals as a platform concept, but pretend
  // like it does to appease LLDB.
  m_unix_signals_sp = UnixSignals::Create(target_sp->GetArchitecture());
  // FIXME: LLVM's RuntimeDyld doesn't support the Wasm object format, so we
  // can't JIT expressions for this target.
  SetCanJIT(false);
}

void ProcessWasm::Initialize() {
  PluginManager::RegisterPlugin(GetPluginNameStatic(),
                                GetPluginDescriptionStatic(), CreateInstance,
                                DebuggerInitialize);
}

void ProcessWasm::DebuggerInitialize(Debugger &debugger) {
  ProcessGDBRemote::DebuggerInitialize(debugger);
}

llvm::StringRef ProcessWasm::GetPluginName() { return GetPluginNameStatic(); }

llvm::StringRef ProcessWasm::GetPluginDescriptionStatic() {
  return "GDB Remote protocol based WebAssembly debugging plug-in.";
}

void ProcessWasm::Terminate() {
  PluginManager::UnregisterPlugin(ProcessWasm::CreateInstance);
}

lldb::ProcessSP ProcessWasm::CreateInstance(lldb::TargetSP target_sp,
                                            ListenerSP listener_sp,
                                            const FileSpec *crash_file_path,
                                            bool can_connect) {
  if (crash_file_path == nullptr)
    return std::make_shared<ProcessWasm>(target_sp, listener_sp);
  return {};
}

bool ProcessWasm::CanDebug(lldb::TargetSP target_sp,
                           bool plugin_specified_by_name) {
  if (plugin_specified_by_name)
    return true;

  if (Module *exe_module = target_sp->GetExecutableModulePointer()) {
    if (ObjectFile *exe_objfile = exe_module->GetObjectFile())
      return exe_objfile->GetArchitecture().GetTriple().isWasm();
  }

  // However, if there is no wasm module, we return false, otherwise,
  // we might use ProcessWasm to attach gdb remote.
  return false;
}

CFAComparison ProcessWasm::CompareCFAs(const StackID &lhs, const StackID &rhs) {
  const wasm_addr_t lhs_cfa = lhs.GetCallFrameAddressWithoutMetadata();
  const wasm_addr_t rhs_cfa = rhs.GetCallFrameAddressWithoutMetadata();
  // UnwindWasm numbers engine frames from the outermost one.
  if (lhs_cfa.GetType() != WasmAddressType::Invalid ||
      rhs_cfa.GetType() != WasmAddressType::Invalid ||
      lhs_cfa.GetOffset() == rhs_cfa.GetOffset())
    return CFAComparison::NoOpinion;
  return lhs_cfa.GetOffset() > rhs_cfa.GetOffset() ? CFAComparison::Younger
                                                   : CFAComparison::Older;
}

std::shared_ptr<ThreadGDBRemote> ProcessWasm::CreateThread(lldb::tid_t tid) {
  if (!GetTarget().GetArchitecture().GetTriple().isWasm())
    return ProcessGDBRemote::CreateThread(tid);

  return std::make_shared<ThreadWasm>(*this, tid);
}

static size_t CopyGlobal(llvm::Expected<lldb::DataBufferSP> global, void *buf,
                         size_t size, Status &error) {
  if (!global) {
    error = Status::FromError(global.takeError());
    return 0;
  }

  // A global comes back whole. Reading more than it holds would have to come
  // from somewhere else, and the next index is not adjacent storage.
  const size_t global_size = (*global)->GetByteSize();
  if (size > global_size) {
    error = Status::FromErrorStringWithFormatv(
        "Wasm global read failed: requested {0} bytes from a {1}-byte global",
        size, global_size);
    return 0;
  }

  std::memcpy(buf, (*global)->GetBytes(), size);
  return size;
}

size_t ProcessWasm::ReadGlobal(uint32_t module_id, uint32_t index, void *buf,
                               size_t size, Status &error) {
  if (CanNameInstance(module_id))
    return CopyGlobal(GetWasmGlobalForModule(module_id, index), buf, size,
                      error);

  // Looking for a frame drives the unwinder, so only pay for it where the
  // instance cannot be named.
  llvm::Expected<uint32_t> frame_index = GetFallbackFrameIndex(module_id);
  if (!frame_index) {
    error = Status::FromError(frame_index.takeError());
    return 0;
  }

  return CopyGlobal(GetWasmGlobalForFrame(*frame_index, index), buf, size,
                    error);
}

llvm::Expected<uint32_t>
ProcessWasm::GetFallbackFrameIndex(uint32_t module_id) {
  if (module_id == kWasmInvalidModuleID)
    return llvm::createStringError(
        "the global belongs to no known module instance");

  // Use the real thread list in case an OS plugin is providing threads.
  if (ThreadSP thread = m_thread_list_real.GetSelectedThread()) {
    ThreadWasm &wasm_thread = static_cast<ThreadWasm &>(*thread);
    // A frame can only stand in for the module the stub reports it executing.
    for (uint32_t frame_index = 0;; ++frame_index) {
      lldb::addr_t pc = wasm_thread.GetConcreteFramePC(frame_index);
      if (pc == LLDB_INVALID_ADDRESS)
        break;
      if (GetWasmModuleID(pc) == module_id)
        return frame_index;
    }
  }

  return llvm::createStringErrorV(
      "the Wasm stub can only read a global through a frame, and no frame is "
      "executing module {0:x}",
      module_id);
}

bool ProcessWasm::ShouldUseMemoryCache(const ProcessAddress &process_addr) {
  wasm_addr_t wasm_addr(process_addr.GetValue());

  switch (wasm_addr.GetType()) {
  case WasmAddressType::Memory:
  case WasmAddressType::Object:
    return ProcessGDBRemote::ShouldUseMemoryCache(process_addr);
  case WasmAddressType::Global:
  case WasmAddressType::Invalid:
    // A global's address holds an index, not an offset into addressable
    // storage, so the cache's aligned reads would name a different global.
    return false;
  }
  llvm_unreachable("Fully covered switch above!");
}

size_t ProcessWasm::DoReadMemory(const ProcessAddress &process_addr, void *buf,
                                 size_t size, Status &error) {
  lldb::addr_t vm_addr = process_addr.GetValue();
  wasm_addr_t wasm_addr(vm_addr);

  switch (wasm_addr.GetType()) {
  case WasmAddressType::Memory:
  case WasmAddressType::Object:
    return ProcessGDBRemote::DoReadMemory(vm_addr, buf, size, error);
  case WasmAddressType::Global:
    return ReadGlobal(wasm_addr.GetModuleID(), wasm_addr.GetOffset(), buf, size,
                      error);
  case WasmAddressType::Invalid:
    break;
  }

  error = Status::FromErrorStringWithFormatv(
      "Wasm read failed for invalid address {0:x} (type = {1:x}, module = "
      "{2:x}, offset = {3:x})",
      vm_addr, wasm_addr.GetType(), wasm_addr.GetModuleID(),
      wasm_addr.GetOffset());
  return 0;
}

size_t ProcessWasm::DoWriteMemory(lldb::addr_t vm_addr, const void *buf,
                                  size_t size, Status &error) {
  wasm_addr_t wasm_addr(vm_addr);

  if (wasm_addr.GetType() == WasmAddressType::Invalid) {
    error.FromErrorStringWithFormatv(
        "Wasm write failed for invalid address {0:x} (type = {1:x}, module = "
        "{2:x}, offset = {3:x})",
        vm_addr, wasm_addr.GetType(), wasm_addr.GetModuleID(),
        wasm_addr.GetOffset());
    return 0;
  }

  // Wasm has no ABI plugin, so Process::WriteMemory flushed the memory cache at
  // the address as the caller spelled it, and ReadMemory caches the tagged one.
  // A write from the expression interpreter arrives untagged and would leave
  // the cache line holding the tagged address stale.
  const lldb::addr_t tagged_addr = TagDataAddress(vm_addr);
  m_memory_cache.Flush(tagged_addr, size);
  return ProcessGDBRemote::DoWriteMemory(tagged_addr, buf, size, error);
}

lldb::addr_t ProcessWasm::FixDataAddress(lldb::addr_t addr) {
  return TagDataAddress(addr);
}

lldb::addr_t ProcessWasm::FixAnyAddress(lldb::addr_t addr) {
  return TagDataAddress(addr);
}

lldb::addr_t ProcessWasm::TagDataAddress(lldb::addr_t addr) {
  wasm_addr_t wasm_addr(addr);
  // Only untagged linear-memory addresses are ambiguous. Code addresses are
  // built by the engine and already name their module, and an address that
  // carries a module id is either already correct or deliberately points at
  // another module.
  if (wasm_addr.GetType() != WasmAddressType::Memory ||
      wasm_addr.GetModuleID() != 0)
    return addr;

  uint32_t module_id = GetCurrentModuleID();
  if (module_id == 0)
    return addr;

  return wasm_addr_t(WasmAddressType::Memory, module_id, wasm_addr.GetOffset());
}

/// The module id is the high half of the address any of this module's sections
/// was loaded at (see ObjectFileWasm::SetLoadAddress).
static uint32_t GetModuleIDForModule(Target &target,
                                     const lldb::ModuleSP &module_sp) {
  if (!module_sp)
    return 0;
  ObjectFile *object_file = module_sp->GetObjectFile();
  if (!object_file ||
      object_file->GetArchitecture().GetMachine() != llvm::Triple::wasm32)
    return 0;
  SectionList *sections = object_file->GetSectionList();
  if (!sections || sections->GetSize() == 0)
    return 0;
  lldb::addr_t load_addr =
      sections->GetSectionAtIndex(0)->GetLoadBaseAddress(&target);
  if (load_addr == LLDB_INVALID_ADDRESS)
    return 0;
  return wasm_addr_t(load_addr).GetModuleID();
}

uint32_t ProcessWasm::GetSelectedFrameModuleID() {
  if (!StateIsStoppedState(GetPrivateState(), /*must_exist=*/true))
    return 0;

  // `thread select` records the user's choice in the public thread list, not in
  // the real one.
  ThreadSP thread_sp = GetThreadList().GetSelectedThread();
  if (!thread_sp)
    return 0;

  // This is reached from memory reads, including those made while the frame
  // list is being built, and the frame list is locked for writing for as long
  // as that takes. Asking the thread for its selected frame would wait for a
  // lock this thread already holds. Take only the concrete index of the
  // selected frame: it needs no frame, and it indexes the call stack fetched at
  // this stop, which has one pc per concrete frame and none per inlined one.
  const uint32_t frame_index =
      thread_sp->GetStackFrameList()->GetSelectedConcreteFrameIndex();

  const lldb::tid_t tid = thread_sp->GetID();
  const uint32_t stop_id = GetLastNaturalStopID();
  auto cached_module_id = [&]() -> std::optional<uint32_t> {
    std::lock_guard<std::mutex> guard(m_call_stack_mutex);
    auto it = m_call_stacks.find(tid);
    if (it == m_call_stacks.end() || it->second.stop_id != stop_id)
      return std::nullopt;
    if (frame_index >= it->second.pcs.size())
      return 0;
    return wasm_addr_t(it->second.pcs[frame_index]).GetModuleID();
  };
  if (std::optional<uint32_t> module_id = cached_module_id())
    return *module_id;

  // Nothing has asked for the call stack since the process stopped, so what is
  // cached is from an earlier stop. Ask for this one, and remember an answer
  // that is none so that a stub which cannot give a call stack is asked once
  // per stop and not once per read.
  if (llvm::Error error = GetWasmCallStack(tid).takeError()) {
    llvm::consumeError(std::move(error));
    std::lock_guard<std::mutex> guard(m_call_stack_mutex);
    m_call_stacks[tid] = {stop_id, {}};
    return 0;
  }
  return cached_module_id().value_or(0);
}

uint32_t ProcessWasm::GetCurrentModuleID() {
  // Reading a module's sections can itself read memory, which comes straight
  // back here. Anything re-entrant must be left untagged rather than recurse.
  static thread_local bool resolving = false;
  if (resolving)
    return 0;
  resolving = true;
  auto reset = llvm::scope_exit([&]() { resolving = false; });

  Target &target = GetTarget();
  const ModuleList &images = target.GetImages();

  // With a single module loaded there is no ambiguity.
  uint32_t only_module_id = 0;
  size_t num_wasm_modules = 0;
  const size_t num_modules = images.GetSize();
  for (size_t i = 0; i < num_modules; ++i) {
    if (uint32_t id =
            GetModuleIDForModule(target, images.GetModuleAtIndex(i))) {
      only_module_id = id;
      ++num_wasm_modules;
    }
  }
  if (num_wasm_modules == 1)
    return only_module_id;

  // With several, the best guess is the module of the frame the user is
  // looking at: that is where the values being inspected come from.
  if (uint32_t selected_module_id = GetSelectedFrameModuleID())
    return selected_module_id;

  // When there is no frame to ask (the process is running, or the engine gave
  // no call stack), use the module we last saw executing.
  std::lock_guard<std::mutex> guard(m_call_stack_mutex);
  return m_current_module_id;
}

llvm::Expected<std::vector<lldb::addr_t>>
ProcessWasm::GetWasmCallStack(lldb::tid_t tid) {
  StreamString packet;
  packet.Printf("qWasmCallStack:");
  packet.Printf("%" PRIx64, tid);

  StringExtractorGDBRemote response;
  if (m_gdb_comm.SendPacketAndWaitForResponse(packet.GetString(), response) !=
      GDBRemoteCommunication::PacketResult::Success)
    return llvm::createStringError("failed to send qWasmCallStack");

  if (!response.IsNormalResponse())
    return llvm::createStringError("failed to get response for qWasmCallStack");

  WritableDataBufferSP data_buffer_sp =
      std::make_shared<DataBufferHeap>(response.GetStringRef().size() / 2, 0);
  const size_t bytes = response.GetHexBytes(data_buffer_sp->GetData(), '\xcc');
  if (bytes == 0 || bytes % sizeof(uint64_t) != 0)
    return llvm::createStringError("invalid response for qWasmCallStack");

  // To match the Wasm specification, the addresses are encoded in little endian
  // byte order.
  DataExtractor data(data_buffer_sp, lldb::eByteOrderLittle,
                     GetAddressByteSize());
  lldb::offset_t offset = 0;
  std::vector<lldb::addr_t> call_stack_pcs;
  while (offset < bytes)
    call_stack_pcs.push_back(data.GetU64(&offset));

  // Remember the call stack, for GetSelectedFrameModuleID, and which module we
  // are executing in, for when no frame is selected (see GetCurrentModuleID).
  // This costs no extra packet.
  {
    std::lock_guard<std::mutex> guard(m_call_stack_mutex);
    m_call_stacks[tid] = {GetLastNaturalStopID(), call_stack_pcs};
    if (!call_stack_pcs.empty())
      m_current_module_id = wasm_addr_t(call_stack_pcs.front()).GetModuleID();
  }

  return call_stack_pcs;
}

llvm::Expected<lldb::DataBufferSP>
ProcessWasm::SendWasmValueQuery(llvm::StringRef packet) {
  StringExtractorGDBRemote response;
  if (m_gdb_comm.SendPacketAndWaitForResponse(packet, response) !=
      GDBRemoteCommunication::PacketResult::Success)
    return llvm::createStringErrorV("failed to send {0}", packet);

  if (!response.IsNormalResponse())
    return llvm::createStringErrorV("failed to get response for {0}", packet);

  WritableDataBufferSP buffer_sp(
      new DataBufferHeap(response.GetStringRef().size() / 2, 0));
  response.GetHexBytes(buffer_sp->GetData(), '\xcc');
  return buffer_sp;
}

llvm::Expected<lldb::DataBufferSP>
ProcessWasm::GetWasmVariable(WasmVirtualRegisterKinds kind,
                             uint32_t frame_index, uint32_t index) {
  switch (kind) {
  case eWasmTagLocal:
    return SendWasmValueQuery(
        llvm::formatv("qWasmLocal:{0};{1}", frame_index, index).str());
  case eWasmTagOperandStack:
    return SendWasmValueQuery(
        llvm::formatv("qWasmStackValue:{0};{1}", frame_index, index).str());
  case eWasmTagGlobal:
    return llvm::createStringError("a Wasm global does not belong to a frame");
  case eWasmTagNotAWasmLocation:
    return llvm::createStringError("not a Wasm location");
  }
  llvm_unreachable("unhandled Wasm virtual register kind");
}

llvm::Expected<lldb::DataBufferSP>
ProcessWasm::GetWasmGlobalForModule(uint32_t module_id, uint32_t index) {
  return SendWasmValueQuery(
      llvm::formatv("qWasmGlobal:{0};instance:{1};", index, module_id).str());
}

llvm::Expected<lldb::DataBufferSP>
ProcessWasm::GetWasmGlobalForFrame(uint32_t frame_index, uint32_t index) {
  return SendWasmValueQuery(
      llvm::formatv("qWasmGlobal:{0};{1}", frame_index, index).str());
}

bool ProcessWasm::CanNameInstance(uint32_t module_id) {
  return module_id != kWasmInvalidModuleID &&
         m_gdb_comm.GetWasmInstanceSupported();
}
