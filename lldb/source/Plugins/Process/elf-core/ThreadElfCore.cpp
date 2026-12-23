//===-- ThreadElfCore.cpp -------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARM32/FreeBSD.h"
#include "lldb/Register/ARM32/Linux.h"
#include "lldb/Target/StopInfo.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/ThreadRegisterContext.h"
#include "lldb/Target/UnixSignals.h"
#include "lldb/Target/Unwind.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/ProcessInfo.h"

#include "ELFCoreRegisterContext.h"
#include "Plugins/Register/Core/ThreadRegisterContextCore.h"
#include "ProcessElfCore.h"
#include "RegisterContextELFCore_arm.h"
#include "RegisterContextELFCore_arm64.h"
#include "RegisterContextELFCore_loongarch64.h"
#include "RegisterContextELFCore_ppc.h"
#include "RegisterContextELFCore_ppc64.h"
#include "RegisterContextELFCore_ppc64le.h"
#include "RegisterContextELFCore_riscv32.h"
#include "RegisterContextELFCore_riscv64.h"
#include "RegisterContextELFCore_s390x.h"
#include "RegisterContextELFCore_x86.h"
#include "ThreadElfCore.h"
#include "lldb/Register/ARM32/OpenBSD.h"
#include "lldb/Register/PPC32/FreeBSD.h"
#include "lldb/Register/PPC32/OpenBSD.h"
#include "lldb/Register/PPC64/FreeBSD.h"
#include "lldb/Register/PPC64/Linux.h"
#include "lldb/Register/PPC64/OpenBSD.h"
#include "lldb/Register/S390X/Linux.h"
#include "lldb/Register/X86_32/FreeBSD.h"
#include "lldb/Register/X86_32/Linux.h"
#include "lldb/Register/X86_32/NetBSD.h"
#include "lldb/Register/X86_32/OpenBSD.h"
#include "lldb/Register/X86_64/FreeBSD.h"
#include "lldb/Register/X86_64/Linux.h"
#include "lldb/Register/X86_64/NetBSD.h"
#include "lldb/Register/X86_64/OpenBSD.h"

#include "llvm/ADT/SmallVector.h"

#include <memory>

using namespace lldb;
using namespace lldb_private;

// Construct a Thread object with given data
ThreadElfCore::ThreadElfCore(Process &process, const ThreadData &td)
    : Thread(process, td.tid), m_thread_name(td.name), m_thread_reg_ctx_sp(),
      m_gpregset_data(td.gpregset), m_notes(td.notes),
      m_siginfo_bytes(std::move(td.siginfo_bytes)), m_signo(td.signo) {}

ThreadElfCore::~ThreadElfCore() { DestroyThread(); }

void ThreadElfCore::RefreshStateAfterStop() {
  if (auto context = GetRegisterContext())
    context->InvalidateIfNeeded(false);
}

ThreadRegisterContextSP ThreadElfCore::GetRegisterContext() {
  if (!m_reg_context_sp) {
    m_reg_context_sp = CreateRegisterContextForFrame(nullptr);
  }
  return m_reg_context_sp;
}

static ThreadRegisterContextSP
CreateFreeBSDPowerPC64Context(Thread &thread, const ArchSpec &arch,
                              const DataExtractor &gp,
                              llvm::ArrayRef<CoreNote> notes) {
  using namespace registers::ppc64;
  const auto &triple = arch.GetTriple();
  auto fp = getRegset(notes, triple, FPR_Desc);
  auto vmx = getRegset(notes, triple, PPC_VMX_Desc);
  auto vsx = getRegset(notes, triple, PPC_VSX_Desc);
  // FreeBSD saves VMX and the low VSX doublewords independently.
  const bool has_vmx = vmx.GetByteSize() >= 528;
  const bool has_vsx = vsx.GetByteSize() >= 256 && fp.GetByteSize() >= 256;
  auto vectors =
      has_vmx ? (has_vsx ? VectorState::VSX : VectorState::VMX)
              : (has_vsx ? VectorState::VSXWithoutVMX : VectorState::None);
  auto layout = registers::ppc64::freebsd::CreateLayout(
      {arch.GetByteOrder(), vectors, Presentation::PowerPC});
  if (!layout) {
    LLDB_LOG_ERROR(GetLog(LLDBLog::Thread), layout.takeError(),
                   "elf-core: {0}");
    return nullptr;
  }
  llvm::SmallVector<ELFCoreRegisterContext::Buffer, 4> buffers{
      {registers::ppc64::freebsd::buffer::GPR, gp},
      {registers::ppc64::freebsd::buffer::FPR, fp}};
  if (has_vmx)
    buffers.push_back({registers::ppc64::freebsd::buffer::VMX, vmx});
  if (has_vsx)
    buffers.push_back({registers::ppc64::freebsd::buffer::VSX, vsx});
  return std::make_shared<ThreadRegisterContextCore>(
      thread,
      std::make_unique<ELFCoreRegisterContext>(std::move(*layout), buffers));
}

ThreadRegisterContextSP
ThreadElfCore::CreateRegisterContextForFrame(StackFrame *frame) {
  ThreadRegisterContextSP reg_ctx_sp;
  uint32_t concrete_frame_idx = 0;
  Log *log = GetLog(LLDBLog::Thread);

  if (frame)
    concrete_frame_idx = frame->GetConcreteFrameIndex();

  if (concrete_frame_idx == 0) {
    if (m_thread_reg_ctx_sp)
      return m_thread_reg_ctx_sp;

    ProcessElfCore *process = static_cast<ProcessElfCore *>(GetProcess().get());
    ArchSpec arch = process->GetArchitecture();
    std::optional<RegisterLayout> model;
    auto set_layout = [&](llvm::Expected<RegisterLayout> layout) {
      if (!layout) {
        LLDB_LOG_ERROR(log, layout.takeError(), "elf-core: {0}");
        return false;
      }
      model.emplace(std::move(*layout));
      return true;
    };

    switch (arch.GetTriple().getOS()) {
    case llvm::Triple::FreeBSD: {
      switch (arch.GetMachine()) {
      case llvm::Triple::aarch64:
        break;
      case llvm::Triple::arm:
        if (!set_layout(
                registers::arm32::freebsd::CreateLayout({arch.GetByteOrder()})))
          return nullptr;
        break;
      case llvm::Triple::ppc:
        if (!set_layout(
                registers::ppc32::freebsd::CreateLayout({arch.GetByteOrder()})))
          return nullptr;
        break;
      case llvm::Triple::ppc64:
      case llvm::Triple::ppc64le:
        m_thread_reg_ctx_sp = CreateFreeBSDPowerPC64Context(
            *this, arch, m_gpregset_data, m_notes);
        return m_thread_reg_ctx_sp;
      case llvm::Triple::x86:
        if (!set_layout(registers::x86_32::freebsd::CreateLayout(
                {registers::x86::TagWordView::Abridged})))
          return nullptr;
        break;
      case llvm::Triple::x86_64:
        if (!set_layout(registers::x86_64::freebsd::CreateLayout(
                {registers::x86::TagWordView::Abridged})))
          return nullptr;
        break;
      default:
        break;
      }
      break;
    }

    case llvm::Triple::NetBSD: {
      switch (arch.GetMachine()) {
      case llvm::Triple::aarch64:
        break;
      case llvm::Triple::x86:
        if (!set_layout(registers::x86_32::netbsd::CreateLayout(
                {registers::x86::TagWordView::Abridged})))
          return nullptr;
        break;
      case llvm::Triple::x86_64:
        if (!set_layout(registers::x86_64::netbsd::CreateLayout(
                {registers::x86::TagWordView::Abridged})))
          return nullptr;
        break;
      default:
        break;
      }
      break;
    }

    case llvm::Triple::Linux: {
      switch (arch.GetMachine()) {
      case llvm::Triple::aarch64:
        break;
      case llvm::Triple::arm:
        if (!set_layout(
                registers::arm32::linux_::CreateLayout({arch.GetByteOrder()})))
          return nullptr;
        break;
      case llvm::Triple::ppc64le:
        if (!set_layout(registers::ppc64::linux_::CreateLayout()))
          return nullptr;
        break;
      case llvm::Triple::systemz:
        if (!set_layout(registers::s390x::linux_::CreateLayout()))
          return nullptr;
        break;
      case llvm::Triple::x86:
        if (!set_layout(registers::x86_32::linux_::CreateLayout(
                {registers::x86::TagWordView::Abridged})))
          return nullptr;
        break;
      case llvm::Triple::x86_64:
        if (!set_layout(registers::x86_64::linux_::CreateLayout(
                {registers::x86::TagWordView::Abridged})))
          return nullptr;
        break;
      default:
        break;
      }
      break;
    }

    case llvm::Triple::OpenBSD: {
      switch (arch.GetMachine()) {
      case llvm::Triple::arm:
        if (!set_layout(registers::arm32::openbsd::CreateLayout()))
          return nullptr;
        break;
      case llvm::Triple::ppc:
        if (!set_layout(registers::ppc32::openbsd::CreateLayout()))
          return nullptr;
        break;
      case llvm::Triple::ppc64:
        if (!set_layout(registers::ppc64::openbsd::CreateLayout()))
          return nullptr;
        break;
      case llvm::Triple::aarch64:
        break;
      case llvm::Triple::x86:
        if (!set_layout(registers::x86_32::openbsd::CreateLayout(
                {registers::x86::TagWordView::Abridged})))
          return nullptr;
        break;
      case llvm::Triple::x86_64:
        if (!set_layout(registers::x86_64::openbsd::CreateLayout(
                {registers::x86::TagWordView::Abridged})))
          return nullptr;
        break;
      default:
        break;
      }
      break;
    }

    case llvm::Triple::UnknownOS:
      if (arch.GetMachine() == llvm::Triple::riscv32)
        break;
      [[fallthrough]];
    default:
      LLDB_LOGF(log, "elf-core::%s:: OS(%d) not supported", __FUNCTION__,
                arch.GetTriple().getOS());

      return nullptr;
    }

    if (!model && arch.GetMachine() != llvm::Triple::aarch64 &&
        arch.GetMachine() != llvm::Triple::loongarch64 &&
        arch.GetMachine() != llvm::Triple::riscv64 &&
        arch.GetMachine() != llvm::Triple::riscv32) {
      LLDB_LOGF(log, "elf-core::%s:: Architecture(%d) or OS(%d) not supported",
                __FUNCTION__, arch.GetMachine(), arch.GetTriple().getOS());

      return nullptr;
    }

    auto set_context = [&](auto context) {
      if (!context) {
        LLDB_LOG_ERROR(log, context.takeError(), "elf-core: {0}");
        return false;
      }

      m_thread_reg_ctx_sp = std::move(*context);

      return true;
    };

    switch (arch.GetMachine()) {
    case llvm::Triple::aarch64:
      if (!set_context(RegisterContextELFCore_arm64::Create(
              *this, arch, m_gpregset_data, m_notes)))
        return nullptr;
      break;
    case llvm::Triple::arm:
      m_thread_reg_ctx_sp = std::make_shared<RegisterContextELFCore_arm>(
          *this, std::move(*model), m_gpregset_data, m_notes);
      break;
    case llvm::Triple::loongarch64:
      if (!set_context(RegisterContextELFCore_loongarch64::Create(
              *this, arch, m_gpregset_data, m_notes)))
        return nullptr;
      break;
    case llvm::Triple::riscv32:
      if (!set_context(
              CreateRISCV32CoreContext(*this, arch, m_gpregset_data, m_notes)))
        return nullptr;
      break;
    case llvm::Triple::riscv64:
      if (!set_context(
              CreateRISCV64CoreContext(*this, arch, m_gpregset_data, m_notes)))
        return nullptr;
      break;
    case llvm::Triple::ppc:
      m_thread_reg_ctx_sp = std::make_shared<RegisterContextELFCore_ppc>(
          *this, std::move(*model), m_gpregset_data, m_notes);
      break;
    case llvm::Triple::ppc64:
      m_thread_reg_ctx_sp = std::make_shared<RegisterContextELFCore_ppc64>(
          *this, std::move(*model), m_gpregset_data, m_notes);
      break;
    case llvm::Triple::ppc64le:
      m_thread_reg_ctx_sp = std::make_shared<RegisterContextELFCore_ppc64le>(
          *this, std::move(*model), m_gpregset_data, m_notes);
      break;
    case llvm::Triple::systemz:
      m_thread_reg_ctx_sp = std::make_shared<RegisterContextELFCore_s390x>(
          *this, std::move(*model), m_gpregset_data, m_notes);
      break;
    case llvm::Triple::x86:
    case llvm::Triple::x86_64:
      m_thread_reg_ctx_sp = std::make_shared<RegisterContextELFCore_x86>(
          *this, std::move(*model), m_gpregset_data, m_notes);
      break;
    default:
      break;
    }

    reg_ctx_sp = m_thread_reg_ctx_sp;
  } else {
    reg_ctx_sp = GetUnwinder().CreateRegisterContextForFrame(frame);
  }
  return reg_ctx_sp;
}

llvm::Expected<std::unique_ptr<llvm::MemoryBuffer>>
ThreadElfCore::GetSiginfo(size_t max_size) const {
  if (m_siginfo_bytes.empty())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "no siginfo note");

  return llvm::MemoryBuffer::getMemBufferCopy(m_siginfo_bytes,
                                              "siginfo note bytes");
}

bool ThreadElfCore::CalculateStopInfo() {
  ProcessSP process_sp(GetProcess());
  if (!process_sp)
    return false;

  PlatformSP platform_sp = process_sp->GetTarget().GetPlatform();
  if (platform_sp) {
    lldb::StopInfoSP stopinfo_sp = platform_sp->GetStopInfoFromSiginfo(*this);
    // The platform SP can optionally handle creating the stop info from the
    // siginfo value however it's not guaraunteed to be implemented on every
    // platform, so if we fall through this case, we create from just the signo.
    if (stopinfo_sp) {
      SetStopInfo(std::move(stopinfo_sp));
      return true;
    }
  }

  // The above code references the siginfo_t bytes from the NT_SIGINFO note.
  // This is not the only way to get a signo in an ELF core, and so
  // ThreadELFCore has a m_signo variable for these cases, which is populated
  // with a non-zero value when there is no NT_SIGINFO note. However if this is
  // 0, it's the default value and we have no valid signal and should not report
  // a stop info.
  if (m_signo == 0 && m_siginfo_bytes.empty())
    return false;

  SetStopInfo(StopInfo::CreateStopReasonWithSignal(*this, m_signo));
  return true;
}

// Parse PRSTATUS from NOTE entry
ELFLinuxPrStatus::ELFLinuxPrStatus() {
  memset(this, 0, sizeof(ELFLinuxPrStatus));
}

size_t ELFLinuxPrStatus::GetSize(const lldb_private::ArchSpec &arch) {
  constexpr size_t num_ptr_size_members = 10;
  switch (arch.GetCore()) {
  case lldb_private::ArchSpec::eCore_x86_32_i386:
  case lldb_private::ArchSpec::eCore_x86_32_i486:
    return 72;
  default:
    if (arch.GetAddressByteSize() == 8)
      return sizeof(ELFLinuxPrStatus);
    else
      return sizeof(ELFLinuxPrStatus) - num_ptr_size_members * 4;
  }
}

Status ELFLinuxPrStatus::Parse(const DataExtractor &data,
                               const ArchSpec &arch) {
  Status error;
  if (GetSize(arch) > data.GetByteSize()) {
    error = Status::FromErrorStringWithFormat(
        "NT_PRSTATUS size should be %zu, but the remaining bytes are: %" PRIu64,
        GetSize(arch), data.GetByteSize());
    return error;
  }

  // Read field by field to correctly account for endianess of both the core
  // dump and the platform running lldb.
  offset_t offset = 0;
  si_signo = data.GetU32(&offset);
  si_code = data.GetU32(&offset);
  si_errno = data.GetU32(&offset);

  pr_cursig = data.GetU16(&offset);
  offset += 2; // pad

  pr_sigpend = data.GetAddress(&offset);
  pr_sighold = data.GetAddress(&offset);

  pr_pid = data.GetU32(&offset);
  pr_ppid = data.GetU32(&offset);
  pr_pgrp = data.GetU32(&offset);
  pr_sid = data.GetU32(&offset);

  pr_utime.tv_sec = data.GetAddress(&offset);
  pr_utime.tv_usec = data.GetAddress(&offset);

  pr_stime.tv_sec = data.GetAddress(&offset);
  pr_stime.tv_usec = data.GetAddress(&offset);

  pr_cutime.tv_sec = data.GetAddress(&offset);
  pr_cutime.tv_usec = data.GetAddress(&offset);

  pr_cstime.tv_sec = data.GetAddress(&offset);
  pr_cstime.tv_usec = data.GetAddress(&offset);

  return error;
}

static struct compat_timeval
copy_timespecs(const ProcessInstanceInfo::timespec &oth) {
  using sec_t = decltype(compat_timeval::tv_sec);
  using usec_t = decltype(compat_timeval::tv_usec);
  return {static_cast<sec_t>(oth.tv_sec), static_cast<usec_t>(oth.tv_usec)};
}

std::optional<ELFLinuxPrStatus>
ELFLinuxPrStatus::Populate(const lldb::ThreadSP &thread_sp) {
  ELFLinuxPrStatus prstatus{};
  prstatus.pr_pid = thread_sp->GetID();
  lldb::ProcessSP process_sp = thread_sp->GetProcess();
  ProcessInstanceInfo info;
  if (!process_sp->GetProcessInfo(info))
    return std::nullopt;

  prstatus.pr_ppid = info.GetParentProcessID();
  prstatus.pr_pgrp = info.GetProcessGroupID();
  prstatus.pr_sid = info.GetProcessSessionID();
  prstatus.pr_utime = copy_timespecs(info.GetUserTime());
  prstatus.pr_stime = copy_timespecs(info.GetSystemTime());
  prstatus.pr_cutime = copy_timespecs(info.GetCumulativeUserTime());
  prstatus.pr_cstime = copy_timespecs(info.GetCumulativeSystemTime());
  return prstatus;
}

// Parse PRPSINFO from NOTE entry
ELFLinuxPrPsInfo::ELFLinuxPrPsInfo() {
  memset(this, 0, sizeof(ELFLinuxPrPsInfo));
}

size_t ELFLinuxPrPsInfo::GetSize(const lldb_private::ArchSpec &arch) {
  switch (arch.GetCore()) {
  case lldb_private::ArchSpec::eCore_s390x_generic:
  case lldb_private::ArchSpec::eCore_x86_64_x86_64:
    return sizeof(ELFLinuxPrPsInfo);
  case lldb_private::ArchSpec::eCore_x86_32_i386:
  case lldb_private::ArchSpec::eCore_x86_32_i486:
    return 124;
  default:
    return 0;
  }
}

Status ELFLinuxPrPsInfo::Parse(const DataExtractor &data,
                               const ArchSpec &arch) {
  Status error;
  ByteOrder byteorder = data.GetByteOrder();
  if (GetSize(arch) > data.GetByteSize()) {
    error = Status::FromErrorStringWithFormat(
        "NT_PRPSINFO size should be %zu, but the remaining bytes are: %" PRIu64,
        GetSize(arch), data.GetByteSize());
    return error;
  }
  size_t size = 0;
  offset_t offset = 0;

  pr_state = data.GetU8(&offset);
  pr_sname = data.GetU8(&offset);
  pr_zomb = data.GetU8(&offset);
  pr_nice = data.GetU8(&offset);
  if (data.GetAddressByteSize() == 8) {
    // Word align the next field on 64 bit.
    offset += 4;
  }

  pr_flag = data.GetAddress(&offset);

  // 16 bit on 32 bit platforms, 32 bit on 64 bit platforms
  pr_uid = data.GetMaxU64(&offset, data.GetAddressByteSize() >> 1);
  pr_gid = data.GetMaxU64(&offset, data.GetAddressByteSize() >> 1);

  pr_pid = data.GetU32(&offset);
  pr_ppid = data.GetU32(&offset);
  pr_pgrp = data.GetU32(&offset);
  pr_sid = data.GetU32(&offset);

  size = 16;
  data.ExtractBytes(offset, size, byteorder, pr_fname);
  offset += size;

  size = 80;
  data.ExtractBytes(offset, size, byteorder, pr_psargs);
  offset += size;

  return error;
}

std::optional<ELFLinuxPrPsInfo>
ELFLinuxPrPsInfo::Populate(const lldb::ProcessSP &process_sp) {
  ProcessInstanceInfo info;
  if (!process_sp->GetProcessInfo(info))
    return std::nullopt;

  return Populate(info, process_sp->GetState());
}

std::optional<ELFLinuxPrPsInfo>
ELFLinuxPrPsInfo::Populate(const lldb_private::ProcessInstanceInfo &info,
                           lldb::StateType process_state) {
  ELFLinuxPrPsInfo prpsinfo{};
  prpsinfo.pr_pid = info.GetProcessID();
  prpsinfo.pr_nice = info.GetPriorityValue().value_or(0);
  prpsinfo.pr_zomb = 0;
  if (auto zombie_opt = info.IsZombie(); zombie_opt.value_or(false)) {
    prpsinfo.pr_zomb = 1;
  }
  /**
   * In the linux kernel this comes from:
   * state = READ_ONCE(p->__state);
   * i = state ? ffz(~state) + 1 : 0;
   * psinfo->pr_sname = (i > 5) ? '.' : "RSDTZW"[i];
   *
   * So we replicate that here. From proc_pid_stats(5)
   * R = Running
   * S = Sleeping on uninterrutible wait
   * D = Waiting on uninterruptable disk sleep
   * T = Tracing stop
   * Z = Zombie
   * W = Paging
   */
  switch (process_state) {
  case lldb::StateType::eStateSuspended:
    prpsinfo.pr_sname = 'S';
    prpsinfo.pr_state = 1;
    break;
  case lldb::StateType::eStateStopped:
    [[fallthrough]];
  case lldb::StateType::eStateStepping:
    prpsinfo.pr_sname = 'T';
    prpsinfo.pr_state = 3;
    break;
  case lldb::StateType::eStateUnloaded:
    [[fallthrough]];
  case lldb::StateType::eStateRunning:
    prpsinfo.pr_sname = 'R';
    prpsinfo.pr_state = 0;
    break;
  default:
    break;
  }

  /**
   * pr_flags is left as 0. The values (in linux) are specific
   * to the kernel. We recover them from the proc filesystem
   * but don't put them in ProcessInfo because it would really
   * become very linux specific and the utility here seems pretty
   * dubious
   */

  if (info.EffectiveUserIDIsValid())
    prpsinfo.pr_uid = info.GetUserID();

  if (info.EffectiveGroupIDIsValid())
    prpsinfo.pr_gid = info.GetGroupID();

  if (info.ParentProcessIDIsValid())
    prpsinfo.pr_ppid = info.GetParentProcessID();

  if (info.ProcessGroupIDIsValid())
    prpsinfo.pr_pgrp = info.GetProcessGroupID();

  if (info.ProcessSessionIDIsValid())
    prpsinfo.pr_sid = info.GetProcessSessionID();

  constexpr size_t fname_len = std::extent_v<decltype(prpsinfo.pr_fname)>;
  static_assert(fname_len > 0, "This should always be non zero");
  const llvm::StringRef fname = info.GetName();
  auto fname_begin = fname.begin();
  std::copy_n(fname_begin, std::min(fname_len, fname.size()),
              prpsinfo.pr_fname);
  prpsinfo.pr_fname[fname_len - 1] = '\0';
  auto args = info.GetArguments();
  auto argentry_iterator = std::begin(args);
  char *psargs = prpsinfo.pr_psargs;
  char *psargs_end = std::end(prpsinfo.pr_psargs);
  while (psargs < psargs_end && argentry_iterator != args.end()) {
    llvm::StringRef argentry = argentry_iterator->ref();
    size_t len =
        std::min<size_t>(std::distance(psargs, psargs_end), argentry.size());
    auto arg_iterator = std::begin(argentry);
    psargs = std::copy_n(arg_iterator, len, psargs);
    if (psargs != psargs_end)
      *(psargs++) = ' ';
    ++argentry_iterator;
  }
  *(psargs - 1) = '\0';
  return prpsinfo;
}
