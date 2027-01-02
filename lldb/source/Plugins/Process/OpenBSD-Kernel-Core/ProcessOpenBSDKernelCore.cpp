//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Symbol/Type.h"
#include "lldb/Symbol/TypeMap.h"
#include "lldb/Target/DynamicLoader.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "llvm/ADT/STLExtras.h"

#include "Plugins/DynamicLoader/Static/DynamicLoaderStatic.h"
#include "ProcessOpenBSDKernelCore.h"
#include "ThreadOpenBSDKernelCore.h"

#include <algorithm>
#include <climits>
#include <set>
#include <vector>

// The kernels that link the cpu_info of every CPU on cpu_info_list through
// ci_next.
#if defined(__aarch64__) || defined(__amd64__) || defined(__arm__) ||          \
    defined(__i386__) || defined(__mips64__) || defined(__riscv)
#define HAVE_CPU_INFO_LIST 1
#endif

// struct cpu_info and USPACE are only defined for the kernel. Some kernel
// headers are not valid C++, so only include them where they are needed.
#ifdef HAVE_CPU_INFO_LIST
#define _KERNEL
#include <machine/cpu.h>
#include <machine/param.h>
#undef _KERNEL
#endif
#define __need_process
#include <sys/core.h>
#include <sys/exec.h>
#include <sys/kcore.h>
#include <sys/msgbuf.h>
#include <sys/param.h>
#include <sys/proc.h>

using namespace lldb;
using namespace lldb_private;

LLDB_PLUGIN_DEFINE(ProcessOpenBSDKernelCore)

ProcessOpenBSDKernelCore::ProcessOpenBSDKernelCore(lldb::TargetSP target_sp,
                                                   ListenerSP listener_sp,
                                                   const FileSpec &core_file)
    : PostMortemProcess(target_sp, listener_sp, core_file) {}

ProcessOpenBSDKernelCore::~ProcessOpenBSDKernelCore() {
  m_thread_list.Clear();

  // We need to call finalize on the process before destroying ourselves to
  // make sure all of the broadcaster cleanup goes as planned. If we destruct
  // this class, then Process::~Process() might have problems trying to fully
  // destroy the broadcaster.
  Finalize(/*destructing=*/true);
}

lldb::ProcessSP ProcessOpenBSDKernelCore::CreateInstance(
    lldb::TargetSP target_sp, ListenerSP listener_sp,
    const FileSpec *crash_file, bool can_connect) {
  ModuleSP executable = target_sp->GetExecutableModule();
  if (!crash_file || can_connect || !executable)
    return nullptr;

  // kvm_openfiles() does not fail for a file without a valid dump header, so
  // check the header as libkvm does. This also leaves ELF cores to elf-core.
  kcore_hdr_t kcore_hdr;
  lldb::DataBufferSP header_sp = FileSystem::Instance().CreateDataBuffer(
      *crash_file, sizeof(kcore_hdr), 0);
  if (!header_sp || header_sp->GetByteSize() != sizeof(kcore_hdr))
    return nullptr;
  memcpy(&kcore_hdr, header_sp->GetBytes(), sizeof(kcore_hdr));
  if (CORE_GETMAGIC(kcore_hdr) != KCORE_MAGIC ||
      CORE_GETMID(kcore_hdr) != MID_MACHINE || kcore_hdr.c_nseg != 2)
    return nullptr;

  char errbuf[_POSIX2_LINE_MAX] = "";
  kvm_t *kvm = OpenKVM(executable, *crash_file, errbuf);
  if (!kvm) {
    LLDB_LOGF(GetLog(LLDBLog::Process), "OpenBSD-Kernel-Core: %s", errbuf);
    return nullptr;
  }

  // Keep the handle, so that DoLoadCore() does not open the dump again.
  auto process = std::make_shared<ProcessOpenBSDKernelCore>(
      target_sp, listener_sp, *crash_file);
  process->m_kvm = kvm;
  return process;
}

void ProcessOpenBSDKernelCore::Initialize() {
  PluginManager::RegisterPlugin(GetPluginNameStatic(),
                                GetPluginDescriptionStatic(), CreateInstance);
}

void ProcessOpenBSDKernelCore::Terminate() {
  PluginManager::UnregisterPlugin(ProcessOpenBSDKernelCore::CreateInstance);
}

Status ProcessOpenBSDKernelCore::DoDestroy() {
  if (m_kvm) {
    kvm_close(m_kvm);
    m_kvm = nullptr;
  }
  return Status();
}

bool ProcessOpenBSDKernelCore::CanDebug(lldb::TargetSP target_sp,
                                        bool plugin_specified_by_name) {
  return true;
}

void ProcessOpenBSDKernelCore::RefreshStateAfterStop() {
  if (!m_printed_unread_message) {
    PrintUnreadMessage();
    m_printed_unread_message = true;
  }
}

bool ProcessOpenBSDKernelCore::DoUpdateThreadList(ThreadList &old_thread_list,
                                                  ThreadList &new_thread_list) {
  if (old_thread_list.GetSize(false) == 0) {
    // Make up the thread the first time this is called so we can set our one
    // and only core thread state up.

    // We cannot construct a thread without a register context as that crashes
    // LLDB but we can construct a process without threads to provide minimal
    // memory reading support.
    switch (GetTarget().GetArchitecture().GetMachine()) {
    default:
      return false;
    }

    Status error;
    lldb::addr_t dumppcb = FindSymbol("dumppcb");
    uint64_t offset_p_list = OPENBSD_KERNEL_FIELD_OFFSET(this, proc, p_list);
    uint64_t offset_p_addr = OPENBSD_KERNEL_FIELD_OFFSET(this, proc, p_addr);
    uint64_t offset_p_tid = OPENBSD_KERNEL_FIELD_OFFSET(this, proc, p_tid);
    uint64_t offset_p_p = OPENBSD_KERNEL_FIELD_OFFSET(this, proc, p_p);
    uint64_t offset_p_name = OPENBSD_KERNEL_FIELD_OFFSET(this, proc, p_name);
    uint64_t offset_ps_comm =
        OPENBSD_KERNEL_FIELD_OFFSET(this, process, ps_comm);
    uint64_t offset_ps_pid = OPENBSD_KERNEL_FIELD_OFFSET(this, process, ps_pid);

    // panic() points panicstr to the ci_panicbuf of the CPU that panicked
    // first.
    lldb::addr_t panicstr = ReadPointer(FindSymbol("panicstr"));
    if (panicstr == 0)
      panicstr = LLDB_INVALID_ADDRESS;

    // Record the thread each CPU was running and the CPU's id, and find the
    // thread that panicked. No OpenBSD architecture has more than 256 CPUs,
    // which also stops the walk if the list is corrupt.
    std::vector<std::pair<lldb::addr_t, uint64_t>> cpu_procs;
    lldb::addr_t crashed_proc = LLDB_INVALID_ADDRESS;
#ifdef HAVE_CPU_INFO_LIST
    uint64_t offset_ci_curproc =
        OPENBSD_KERNEL_FIELD_OFFSET(this, cpu_info, ci_curproc);
    uint64_t offset_ci_next =
        OPENBSD_KERNEL_FIELD_OFFSET(this, cpu_info, ci_next);
    uint64_t offset_ci_cpuid =
        OPENBSD_KERNEL_FIELD_OFFSET(this, cpu_info, ci_cpuid);
    uint64_t offset_ci_panicbuf =
        OPENBSD_KERNEL_FIELD_OFFSET(this, cpu_info, ci_panicbuf);
    constexpr int max_cpus = 256;
    lldb::addr_t ci = ReadPointer(FindSymbol("cpu_info_list"));
    for (int n = 0; n < max_cpus && ci != 0 && ci != LLDB_INVALID_ADDRESS;
         n++) {
      uint64_t cpuid = ReadUnsignedIntegerFromMemory(
          ci + offset_ci_cpuid, sizeof(cpu_info::ci_cpuid), n, error);
      lldb::addr_t curproc = ReadPointer(ci + offset_ci_curproc);
      cpu_procs.emplace_back(curproc, cpuid);
      if (panicstr != LLDB_INVALID_ADDRESS &&
          ci + offset_ci_panicbuf == panicstr)
        crashed_proc = curproc;
      ci = ReadPointer(ci + offset_ci_next);
    }
#endif

    // dumpsys() saves the context of the thread that writes the dump in
    // dumppcb with savectx(). That thread was running on a CPU, and the stack
    // pointer that savectx() saved is on its kernel stack, in the u-area that
    // p_addr points to.
    lldb::addr_t dump_proc = LLDB_INVALID_ADDRESS;
    if (dumppcb != LLDB_INVALID_ADDRESS) {
#ifdef HAVE_CPU_INFO_LIST
      if (std::optional<lldb::addr_t> sp =
              ThreadOpenBSDKernelCore::ReadSavedStackPointer(*this, dumppcb)) {
        for (const auto &[curproc, cpuid] : cpu_procs) {
          if (curproc == 0 || curproc == LLDB_INVALID_ADDRESS)
            continue;
          lldb::addr_t uarea = ReadPointer(curproc + offset_p_addr);
          if (uarea != LLDB_INVALID_ADDRESS && *sp >= uarea &&
              *sp - uarea < USPACE) {
            dump_proc = curproc;
            break;
          }
        }
      }
#endif
      // The dump may have been written on another stack, for example after
      // a double fault. Then assume that the thread that panicked wrote it.
      if (dump_proc == LLDB_INVALID_ADDRESS)
        dump_proc = crashed_proc;
    }

    std::string crash_reason;
    if (panicstr != LLDB_INVALID_ADDRESS) {
      char panic_msg[1024];
      if (ReadCStringFromMemory(panicstr, panic_msg, sizeof(panic_msg), error) >
          0)
        crash_reason = llvm::formatv("kernel panic: {0}", panic_msg);
      else
        crash_reason = "kernel panic";
    } else if (dumppcb != LLDB_INVALID_ADDRESS) {
      // Without a panic, select the thread that wrote the dump.
      crash_reason = "kernel dump";
    }

    // Create a thread for a struct proc and add it to threads. Return false if
    // its details cannot be read.
    std::vector<std::pair<int32_t, ThreadSP>> threads;
    lldb::addr_t stop_proc =
        crashed_proc != LLDB_INVALID_ADDRESS ? crashed_proc : dump_proc;
    bool stop_thread_added = false;
    bool dump_thread_added = false;
    auto add_thread = [&](lldb::addr_t proc) {
      int32_t tid =
          ReadSignedIntegerFromMemory(proc + offset_p_tid, 4, -1, error);
      if (error.Fail() || tid == -1)
        return false;

      lldb::addr_t process = ReadPointer(proc + offset_p_p);
      if (process == 0 || process == LLDB_INVALID_ADDRESS)
        return false;

      int32_t pid =
          ReadSignedIntegerFromMemory(process + offset_ps_pid, 4, -1, error);
      if (error.Fail())
        return false;

      char comm[_MAXCOMLEN];
      ReadCStringFromMemory(process + offset_ps_comm, comm, sizeof(comm),
                            error);
      if (error.Fail())
        return false;

      // The thread name is optional.
      char thread_name[_MAXCOMLEN];
      ReadCStringFromMemory(proc + offset_p_name, thread_name,
                            sizeof(thread_name), error);
      if (error.Fail())
        thread_name[0] = '\0';

      lldb::addr_t pcb = ReadPointer(proc + offset_p_addr);
      bool savectx = false;
      auto cpu = llvm::find_if(
          cpu_procs, [proc](const auto &c) { return c.first == proc; });
      std::string thread_desc = llvm::formatv("(pid {0}) {1}", pid, comm);
      if (*thread_name && strcmp(thread_name, comm)) {
        thread_desc += '/';
        thread_desc += thread_name;
      }
      if (cpu != cpu_procs.end())
        thread_desc += llvm::formatv(" (on CPU {0})", cpu->second);

      if (proc == crashed_proc)
        thread_desc += " (crashed)";

      if (proc == dump_proc) {
        pcb = dumppcb;
        savectx = true;
      } else if (cpu != cpu_procs.end()) {
        // The pcb of a thread that was running is stale, and OpenBSD does not
        // save the registers of the other CPUs when it stops them.
        pcb = LLDB_INVALID_ADDRESS;
      }

      auto thread_sp = std::make_shared<ThreadOpenBSDKernelCore>(
          *this, tid, pcb, thread_desc, savectx);
      if (proc == stop_proc) {
        thread_sp->SetCrashReason(crash_reason);
        stop_thread_added = true;
      }
      if (proc == dump_proc)
        dump_thread_added = true;
      threads.emplace_back(pid, thread_sp);
      return true;
    };

    // allproc is a list of all threads, newest first. Skip threads whose
    // details cannot be read, and stop if the list loops.
    std::set<lldb::addr_t> visited;
    for (lldb::addr_t proc = ReadPointer(FindSymbol("allproc"));
         proc != 0 && proc != LLDB_INVALID_ADDRESS &&
         visited.insert(proc).second;
         proc = ReadPointer(proc + offset_p_list))
      add_thread(proc);

    // The thread that panicked or wrote the dump may no longer be on allproc,
    // for example if it was exiting. Add it on its own.
    for (lldb::addr_t proc : {crashed_proc, dump_proc})
      if (proc != LLDB_INVALID_ADDRESS && visited.insert(proc).second)
        add_thread(proc);

    // If the thread that wrote the dump is not known, show the context
    // dumpsys() saved in dumppcb as a thread of its own. p_tid is a pid_t, so
    // a tid above INT32_MAX cannot clash with the tid of a thread.
    if (!dump_thread_added && dumppcb != LLDB_INVALID_ADDRESS) {
      auto thread_sp = std::make_shared<ThreadOpenBSDKernelCore>(
          *this, static_cast<lldb::tid_t>(INT32_MAX) + 1, dumppcb, "(dumppcb)",
          /*savectx=*/true);
      if (!stop_thread_added && !crash_reason.empty())
        thread_sp->SetCrashReason(crash_reason);
      new_thread_list.AddThread(thread_sp);
    }

    // Sort the threads by pid so that the threads of a process are grouped
    // together.
    std::stable_sort(
        threads.begin(), threads.end(),
        [](const auto &a, const auto &b) { return a.first < b.first; });
    for (const auto &[pid, thread_sp] : threads)
      new_thread_list.AddThread(thread_sp);
  } else {
    const uint32_t num_threads = old_thread_list.GetSize(false);
    for (uint32_t i = 0; i < num_threads; ++i)
      new_thread_list.AddThread(old_thread_list.GetThreadAtIndex(i, false));
  }
  return new_thread_list.GetSize(false) > 0;
}

Status ProcessOpenBSDKernelCore::DoLoadCore() {
  ModuleSP executable = GetTarget().GetExecutableModule();
  if (!executable)
    return Status::FromErrorString(
        "ProcessOpenBSDKernelCore: no executable module set on target");

  // CreateInstance() already opened the dump.
  if (m_kvm)
    return Status();

  char errbuf[_POSIX2_LINE_MAX] = "";
  m_kvm = OpenKVM(executable, GetCoreFile(), errbuf);
  if (!m_kvm)
    return Status::FromErrorStringWithFormat(
        "ProcessOpenBSDKernelCore: cannot open core '%s' with kernel '%s': %s",
        GetCoreFile().GetPath().c_str(),
        executable->GetFileSpec().GetPath().c_str(), errbuf);

  return Status();
}

DynamicLoader *ProcessOpenBSDKernelCore::GetDynamicLoader() {
  if (m_dyld_up.get() == nullptr)
    m_dyld_up.reset(DynamicLoader::FindPlugin(
        this, DynamicLoaderStatic::GetPluginNameStatic()));
  return m_dyld_up.get();
}

lldb::addr_t ProcessOpenBSDKernelCore::FindSymbol(const char *name) {
  ModuleSP mod_sp = GetTarget().GetExecutableModule();
  const Symbol *sym = mod_sp->FindFirstSymbolWithNameAndType(ConstString(name));
  return sym ? sym->GetLoadAddress(&GetTarget()) : LLDB_INVALID_ADDRESS;
}

std::optional<lldb::addr_t>
ProcessOpenBSDKernelCore::ReadWord(lldb::addr_t addr) {
  return llvm::expectedToOptional(ReadPointerFromMemory(addr));
}

lldb::addr_t ProcessOpenBSDKernelCore::ReadPointer(lldb::addr_t addr) {
  return ReadWord(addr).value_or(LLDB_INVALID_ADDRESS);
}

std::optional<CompilerType>
ProcessOpenBSDKernelCore::FindKernelType(llvm::StringRef type) {
  std::lock_guard<std::mutex> guard(m_kernel_types_mutex);
  auto [it, inserted] = m_kernel_types.try_emplace(type);
  if (!inserted)
    return it->second;

  TypeQuery query(type);
  TypeResults results;
  GetTarget().GetImages().FindTypes(nullptr, query, results);
  if (TypeSP type_sp = results.GetTypeMap().GetTypeAtIndex(0))
    it->second = type_sp->GetFullCompilerType();
  else
    LLDB_LOG(GetLog(LLDBLog::Process),
             "OpenBSD-Kernel-Core: no debug info for struct {0}, using the "
             "layout LLDB was built with",
             type);
  return it->second;
}

uint64_t ProcessOpenBSDKernelCore::GetFieldOffset(llvm::StringRef type,
                                                  llvm::StringRef field,
                                                  uint64_t fallback) {
  std::optional<CompilerType> compiler_type = FindKernelType(type);
  if (!compiler_type)
    return fallback;

  for (uint32_t i = 0, e = compiler_type->GetNumFields(); i < e; ++i) {
    std::string name;
    uint64_t bit_offset = 0;
    compiler_type->GetFieldAtIndex(i, name, &bit_offset, nullptr, nullptr);
    if (name == field)
      return bit_offset / 8;
  }

  LLDB_LOG(GetLog(LLDBLog::Process),
           "OpenBSD-Kernel-Core: no field {0} in struct {1} in the debug info, "
           "using the offset LLDB was built with",
           field, type);
  return fallback;
}

uint64_t ProcessOpenBSDKernelCore::GetTypeSize(llvm::StringRef type,
                                               uint64_t fallback) {
  std::optional<CompilerType> compiler_type = FindKernelType(type);
  if (!compiler_type)
    return fallback;
  return llvm::expectedToOptional(compiler_type->GetByteSize(nullptr))
      .value_or(fallback);
}

void ProcessOpenBSDKernelCore::PrintUnreadMessage() {
  lldb::StreamSP stream_sp = GetTarget().GetDebugger().GetAsyncOutputStream();
  if (!stream_sp)
    return;

  Status error;

  // The unread portion of the kernel message buffer runs from the read
  // pointer (msg_bufr) to the write pointer (msg_bufx) and may wrap around
  // the end of the ring buffer.
  lldb::addr_t msgbufp = ReadPointer(FindSymbol("msgbufp"));
  if (msgbufp != 0 && msgbufp != LLDB_INVALID_ADDRESS) {
    // The msgbuf header fields are all longs.
    const uint32_t long_size = GetAddressByteSize();
    auto read_long = [&](uint64_t offset) {
      return ReadSignedIntegerFromMemory(msgbufp + offset, long_size, -1,
                                         error);
    };
    int64_t magic =
        read_long(OPENBSD_KERNEL_FIELD_OFFSET(this, msgbuf, msg_magic));
    int64_t bufx =
        read_long(OPENBSD_KERNEL_FIELD_OFFSET(this, msgbuf, msg_bufx));
    int64_t bufr =
        read_long(OPENBSD_KERNEL_FIELD_OFFSET(this, msgbuf, msg_bufr));
    int64_t bufs =
        read_long(OPENBSD_KERNEL_FIELD_OFFSET(this, msgbuf, msg_bufs));
    lldb::addr_t bufc =
        msgbufp + OPENBSD_KERNEL_FIELD_OFFSET(this, msgbuf, msg_bufc);

    if (magic == MSG_MAGIC && bufs > 0 && bufr >= 0 && bufr < bufs &&
        bufx >= 0 && bufx < bufs && bufr != bufx) {
      auto print_range = [&](int64_t start, int64_t end) {
        std::string buf(end - start, '\0');
        size_t bytes_read =
            ReadMemory(bufc + start, buf.data(), buf.size(), error);
        buf.resize(bytes_read);
        *stream_sp << buf;
      };

      stream_sp->PutCString("\nUnread portion of the kernel message buffer:\n");
      if (bufr < bufx) {
        print_range(bufr, bufx);
      } else {
        print_range(bufr, bufs);
        print_range(0, bufx);
      }
      stream_sp->PutChar('\n');
    }
  }

  // panicstr points to the panic message of the CPU that panicked first.
  lldb::addr_t panicstr = ReadPointer(FindSymbol("panicstr"));
  if (panicstr != 0 && panicstr != LLDB_INVALID_ADDRESS) {
    char panic_msg[1024];
    if (ReadCStringFromMemory(panicstr, panic_msg, sizeof(panic_msg), error))
      stream_sp->Printf("panic: %s\n", panic_msg);
  }

  stream_sp->Flush();
}

size_t ProcessOpenBSDKernelCore::DoReadMemory(const ProcessAddress &addr,
                                              void *buf, size_t size,
                                              Status &error) {
  if (!m_kvm) {
    error = Status::FromErrorString("kvm is not open");
    return 0;
  }

  ssize_t rd = kvm_read(m_kvm, addr.GetValue(), buf, size);
  if (rd < 0 || static_cast<size_t>(rd) != size) {
    error = Status::FromErrorStringWithFormat("Reading memory failed: %s",
                                              GetError());
    return rd > 0 ? rd : 0;
  }
  return rd;
}

kvm_t *ProcessOpenBSDKernelCore::OpenKVM(const ModuleSP &kernel_module,
                                         const FileSpec &core_file,
                                         char *errbuf) {
  return kvm_openfiles(kernel_module->GetFileSpec().GetPath().c_str(),
                       core_file.GetPath().c_str(), nullptr, O_RDONLY, errbuf);
}

const char *ProcessOpenBSDKernelCore::GetError() { return kvm_geterr(m_kvm); }
