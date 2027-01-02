//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PROCESS_OPENBSD_KERNEL_CORE_PROCESSOPENBSDKERNELCORE_H
#define LLDB_SOURCE_PLUGINS_PROCESS_OPENBSD_KERNEL_CORE_PROCESSOPENBSDKERNELCORE_H

#include "lldb/Symbol/CompilerType.h"
#include "lldb/Target/PostMortemProcess.h"
#include "llvm/ADT/StringMap.h"

#include <kvm.h>
#include <mutex>
#include <optional>

/// The offset of \a field in struct \a type in the kernel being debugged. See
/// ProcessOpenBSDKernelCore::GetFieldOffset().
#define OPENBSD_KERNEL_FIELD_OFFSET(process, type, field)                      \
  (process)->GetFieldOffset(#type, #field, offsetof(struct type, field))

class ProcessOpenBSDKernelCore : public lldb_private::PostMortemProcess {
public:
  ProcessOpenBSDKernelCore(lldb::TargetSP target_sp, lldb::ListenerSP listener,
                           const lldb_private::FileSpec &core_file);

  ~ProcessOpenBSDKernelCore() override;

  static lldb::ProcessSP
  CreateInstance(lldb::TargetSP target_sp, lldb::ListenerSP listener,
                 const lldb_private::FileSpec *crash_file_path,
                 bool can_connect);

  static void Initialize();

  static void Terminate();

  static llvm::StringRef GetPluginNameStatic() { return "openbsd-kernel-core"; }

  static llvm::StringRef GetPluginDescriptionStatic() {
    return "OpenBSD kernel core debugging plug-in.";
  }

  llvm::StringRef GetPluginName() override { return GetPluginNameStatic(); }

  lldb_private::Status DoDestroy() override;

  bool CanDebug(lldb::TargetSP target_sp,
                bool plugin_specified_by_name) override;

  void RefreshStateAfterStop() override;

  lldb_private::Status DoLoadCore() override;

  lldb_private::DynamicLoader *GetDynamicLoader() override;

  /// Return the offset in bytes of \a field in struct \a type. The layout of
  /// kernel structures can change between OpenBSD releases, so use the
  /// kernel's debug info when it is loaded and \a fallback, the offset in the
  /// headers LLDB was built with, otherwise.
  uint64_t GetFieldOffset(llvm::StringRef type, llvm::StringRef field,
                          uint64_t fallback);

  /// Return the size in bytes of struct \a type, like GetFieldOffset().
  uint64_t GetTypeSize(llvm::StringRef type, uint64_t fallback);

  /// Read a pointer-sized word from the kernel's memory.
  std::optional<lldb::addr_t> ReadWord(lldb::addr_t addr);

  /// Return the address of the kernel symbol \a name, or
  /// LLDB_INVALID_ADDRESS if there is none.
  lldb::addr_t FindSymbol(const char *name);

protected:
  bool DoUpdateThreadList(lldb_private::ThreadList &old_thread_list,
                          lldb_private::ThreadList &new_thread_list) override;

  lldb::addr_t ReadPointer(lldb::addr_t addr);

  size_t DoReadMemory(const lldb_private::ProcessAddress &addr, void *buf,
                      size_t size, lldb_private::Status &error) override;

private:
  static kvm_t *OpenKVM(const lldb::ModuleSP &kernel_module,
                        const lldb_private::FileSpec &core_file, char *errbuf);

  const char *GetError();

  void PrintUnreadMessage();

  std::optional<lldb_private::CompilerType>
  FindKernelType(llvm::StringRef type);

  kvm_t *m_kvm = nullptr;

  bool m_printed_unread_message = false;

  std::mutex m_kernel_types_mutex;
  llvm::StringMap<std::optional<lldb_private::CompilerType>> m_kernel_types;
};

#endif // LLDB_SOURCE_PLUGINS_PROCESS_OPENBSD_KERNEL_CORE_PROCESSOPENBSDKERNELCORE_H
