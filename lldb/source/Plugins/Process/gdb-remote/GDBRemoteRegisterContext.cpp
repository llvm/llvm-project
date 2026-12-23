//===-- GDBRemoteRegisterContext.cpp --------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "GDBRemoteRegisterContext.h"
#include "ProcessGDBRemote.h"
#include "ProcessGDBRemoteLog.h"
#include "ThreadGDBRemote.h"
#include "lldb/Core/Architecture.h"
#include "lldb/Register/ARM32/DWARF.h"
#include "lldb/Register/RegisterLayout.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Target/ExecutionContext.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/Scalar.h"
#include "lldb/Utility/StreamString.h"
#include "lldb/Utility/StringExtractorGDBRemote.h"
#include "llvm/ADT/STLExtras.h"

#include <functional>
#include <memory>
#include <set>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::process_gdb_remote;

// GDBRemoteRegisterContext constructor
GDBRemoteRegisterContext::GDBRemoteRegisterContext(
    ThreadGDBRemote &thread, uint32_t concrete_frame_idx,
    std::shared_ptr<const RegisterLayout> layout_sp, bool read_all_at_once,
    bool write_all_at_once)
    : ThreadRegisterContext(thread, concrete_frame_idx),
      m_register_layout_sp(std::move(layout_sp)), m_reg_valid(), m_reg_data(),
      m_read_all_at_once(read_all_at_once),
      m_write_all_at_once(write_all_at_once), m_gpacket_cached(false) {
  SetRegisterSchema(m_register_layout_sp->GetSchema());

  // Resize our vector of bools to contain one bool for every register. We will
  // use these boolean values to know when a register value is valid in
  // m_reg_data.
  m_reg_valid.resize(m_register_layout_sp->GetSchema()->GetRegisters().size());
  SetAllRegistersValidState(eLazyBoolCalculate);

  // Make a heap based buffer that is big enough to store all registers
  DataBufferSP reg_data_sp(new DataBufferHeap(
      m_register_layout_sp->GetBufferSize(RegisterImageBuffer), 0));
  m_reg_data.SetData(reg_data_sp);
  m_reg_data.SetByteOrder(thread.GetProcess()->GetByteOrder());
}

// Destructor
GDBRemoteRegisterContext::~GDBRemoteRegisterContext() = default;

void GDBRemoteRegisterContext::SetAllRegistersValidState(LazyBool valid) {
  m_gpacket_cached = (valid == eLazyBoolYes);
  for (auto &reg : m_reg_valid)
    reg = valid;
}

LazyBool GDBRemoteRegisterContext::GetRegisterValidState(uint32_t reg) const {
  assert(reg < m_reg_valid.size());
  if (reg < m_reg_valid.size())
    return m_reg_valid[reg];
  return eLazyBoolNo;
}

void GDBRemoteRegisterContext::SetRegisterIsValidState(
    const RegisterDescriptor *reg_info, LazyBool valid) {
  if (reg_info)
    SetRegisterIsValidState(
        *m_register_layout_sp->GetSchema()->GetIndex(reg_info->id), valid);
}

void GDBRemoteRegisterContext::SetRegisterIsValidState(uint32_t reg,
                                                       LazyBool valid) {
  assert(reg < m_reg_valid.size());
  if (reg < m_reg_valid.size())
    m_reg_valid[reg] = valid;
}

llvm::Expected<RegisterValue>
GDBRemoteRegisterContext::ReadRegister(RegisterID id) {
  auto layout = m_register_layout_sp;
  if (!ReadRegisterBytes(*layout, id)) {
    // A synchronous fetch can process a stop that replaces the register
    // image. Resolve the ID again, never reuse an index from the old layout.
    if (layout == m_register_layout_sp)
      return llvm::createStringError("register value is unavailable");
    layout = m_register_layout_sp;
    if (!ReadRegisterBytes(*layout, id))
      return llvm::createStringError("register value is unavailable");
  }

  return layout->Read(
      id, {{RegisterImageBuffer,
            {m_reg_data.GetDataStart(), m_reg_data.GetByteSize()}}});
}

bool GDBRemoteRegisterContext::PrivateSetRegisterValue(
    RegisterID id, llvm::ArrayRef<uint8_t> data) {
  InvalidateIfNeeded(false);
  const auto &layout = *m_register_layout_sp;
  auto schema = layout.GetSchema();
  auto index = schema->GetIndex(id);
  if (!index || m_reg_data.GetByteOrder() == eByteOrderInvalid)
    return false;

  const uint32_t size = schema->GetRegisterAtIndex(*index)->byte_size;
  if (data.size() < size) {
    if (!data.empty())
      SetRegisterIsUnfetched(*index);
    return false;
  }

  // Stop replies and p packets supply bytes in target order. Recording
  // these bytes must not apply the write effects of a register alias.
  auto image = llvm::MutableArrayRef<uint8_t>(
      const_cast<uint8_t *>(m_reg_data.GetDataStart()),
      m_reg_data.GetByteSize());
  if (auto error = layout.StoreRegisterBytes(id, data.take_front(size),
                                             {{RegisterImageBuffer, image}})) {
    llvm::consumeError(std::move(error));
    return false;
  }
  SetRegisterIsValid(*index);
  return true;
}

bool GDBRemoteRegisterContext::PrivateSetRegisterValue(RegisterID id,
                                                       uint64_t value) {
  const RegisterDescriptor *reg = GetSchema()->Find(id);
  if (!reg || m_reg_data.GetByteOrder() == eByteOrderInvalid)
    return false;

  DataExtractor encoded;
  if (!RegisterValue(value).GetData(encoded, reg->byte_size,
                                    m_reg_data.GetByteOrder()))
    return false;

  return PrivateSetRegisterValue(
      id, {encoded.GetDataStart(), encoded.GetByteSize()});
}

bool GDBRemoteRegisterContext::ReadRegisterBytes(const RegisterLayout &layout,
                                                 RegisterID id) {
  InvalidateIfNeeded(false);
  const auto schema = layout.GetSchema();
  auto index = schema->GetIndex(id);
  if (!index)
    return false;
  if (auto state = GetRegisterValidState(*index); state != eLazyBoolCalculate)
    return state == eLazyBoolYes;

  auto process = std::static_pointer_cast<ProcessGDBRemote>(CalculateProcess());
  if (!process)
    return false;
  auto &gdb_comm = process->GetGDBRemote();

  if (m_read_all_at_once && !m_gpacket_cached) {
    auto image = gdb_comm.ReadAllRegisters(m_thread.GetProtocolID());
    if (&layout != m_register_layout_sp.get())
      return false;
    if (image) {
      const auto size = image->GetByteSize();
      if (!size)
        return false;
      memcpy(const_cast<uint8_t *>(m_reg_data.GetDataStart()),
             image->GetBytes(), std::min(size, m_reg_data.GetByteSize()));
      if (size >= m_reg_data.GetByteSize()) {
        SetAllRegistersValid();
        return true;
      }

      // A short g reply can still satisfy registers wholly inside it.
      for (auto [i, reg] : llvm::enumerate(schema->GetRegisters())) {
        uint64_t offset = GetRegisterImageOffset(layout, reg.id);
        if (offset != LLDB_INVALID_INDEX32 && offset + reg.byte_size <= size)
          SetRegisterIsValid(i);
        else
          SetRegisterIsUnfetched(i);
      }
      m_gpacket_cached = true;
      if (GetRegisterIsValid(*index))
        return true;
    }
  }

  const auto &reg = *schema->GetRegisterAtIndex(*index);
  if (reg.value_registers.empty()) {
    auto bytes = gdb_comm.ReadRegister(m_thread.GetProtocolID(),
                                       reg.numbers[eRegisterKindProcessPlugin]);
    if (&layout != m_register_layout_sp.get() || !bytes)
      return false;
    return PrivateSetRegisterValue(id, bytes->GetData());
  }

  for (RegisterID parent : reg.value_registers)
    if (!ReadRegisterBytes(layout, parent))
      return false;
  SetRegisterIsValid(*index);
  return true;
}

llvm::Error
GDBRemoteRegisterContext::WriteRegister(RegisterID id,
                                        const RegisterValue &value) {
  auto description = GetSchema();
  const auto *reg_info = description ? description->Find(id) : nullptr;
  if (!reg_info)
    return llvm::createStringError("unknown register ID");

  if (!reg_info || !m_register_layout_sp.get())
    return llvm::createStringError("register write is unavailable");

  auto process = std::static_pointer_cast<ProcessGDBRemote>(CalculateProcess());
  if (!process)
    return llvm::createStringError("register write is unavailable");

  InvalidateIfNeeded(false);

  // Retain this exact metadata generation throughout encoding and transport.
  auto snapshot = m_register_layout_sp;
  const auto &layout = *snapshot;
  const auto *reg = layout.GetSchema()->Find(reg_info->id);
  if (!reg)
    return llvm::createStringError("register write is unavailable");

  const bool reconfigure = RegisterWriteCausesReconfigure(reg->name);
  std::set<RegisterID> primary;
  std::function<void(RegisterID)> collect = [&](RegisterID id) {
    const auto &value = *layout.GetSchema()->Find(id);
    if (value.value_registers.empty())
      primary.insert(id);
    else
      for (RegisterID parent : value.value_registers)
        collect(parent);
  };

  collect(reg->id);

  // Preserve the remaining bytes of aliased parents. G writes use the cached
  // image, which can include slots the stub does not allow us to read.
  if (!reg->value_registers.empty()) {
    for (RegisterID id : primary)
      if (!ReadRegisterBytes(layout, id))
        return llvm::createStringError("register write is unavailable");
  }

  auto &communication = process->GetGDBRemote();
  GDBRemoteClientBase::Lock lock(communication);
  if (!lock)
    return llvm::createStringError("register write is unavailable");

  auto bytes = llvm::MutableArrayRef<uint8_t>(
      const_cast<uint8_t *>(m_reg_data.GetDataStart()),
      m_reg_data.GetByteSize());
  if (auto error =
          layout.Write(reg->id, value, {{RegisterImageBuffer, bytes}})) {
    llvm::consumeError(std::move(error));
    return llvm::createStringError("register write is unavailable");
  }

  bool success = true;
  if (m_write_all_at_once) {
    success = communication.WriteAllRegisters(m_thread.GetProtocolID(), bytes);
    InvalidateAllRegisters();
  } else {
    for (RegisterID id : primary) {
      const auto *info = layout.GetSchema()->Find(id);
      if (!SetPrimordialRegister(info, communication)) {
        success = false;
        break;
      }
    }

    SetRegisterIsUnfetched(reg_info);

    for (RegisterID id : reg->invalidate_registers)
      SetRegisterIsUnfetched(*layout.GetSchema()->GetIndex(id));
  }

  if (!success) {
    // A failed packet sequence can have written some parents already.
    InvalidateAllRegisters();

    return llvm::createStringError("register write is unavailable");
  }

  process->BumpRegisterID();
  if (reconfigure && ReconfigureRegisterLayout())
    InvalidateAllRegisters();

  return llvm::Error::success();
}

// Send one primary value from the real packet image.
bool GDBRemoteRegisterContext::SetPrimordialRegister(
    const RegisterDescriptor *reg_info,
    GDBRemoteCommunicationClient &gdb_comm) {
  const uint32_t reg =
      *m_register_layout_sp->GetSchema()->GetIndex(reg_info->id);
  // Invalidate just this register
  SetRegisterIsUnfetched(reg);

  return gdb_comm.WriteRegister(
      m_thread.GetProtocolID(), reg_info->numbers[eRegisterKindProcessPlugin],
      {m_reg_data.PeekData(
           GetRegisterImageOffset(*m_register_layout_sp, reg_info->id),
           reg_info->byte_size),
       reg_info->byte_size});
}

llvm::Expected<RegisterCheckpoint> GDBRemoteRegisterContext::SaveCheckpoint() {
  auto process = std::static_pointer_cast<ProcessGDBRemote>(CalculateProcess());
  if (!process)
    return llvm::createStringError("process is unavailable");

  uint32_t save_id = 0;
  if (!process->GetGDBRemote().SaveRegisterState(m_thread.GetProtocolID(),
                                                 save_id)) {
    WritableDataBufferSP data;
    std::vector<RegisterID> unavailable;
    if (!ReadRegisterImage(data, unavailable))
      return llvm::createStringError(
          "could not capture remote register values");

    auto layout = m_register_layout_sp;
    auto description = GetSchema();
    std::vector<std::pair<RegisterID, RegisterValue>> controls;

    for (const auto &reg : layout->GetSchema()->GetRegisters()) {
      if (!RegisterWriteCausesReconfigure(reg.name) ||
          llvm::is_contained(unavailable, reg.id))
        continue;

      auto value = layout->Read(
          reg.id,
          {{RegisterImageBuffer, {data->GetBytes(), data->GetByteSize()}}});
      if (value)
        controls.emplace_back(reg.id, std::move(*value));
      else
        llvm::consumeError(value.takeError());
    }

    return CreateCheckpoint(
        [source = std::static_pointer_cast<GDBRemoteRegisterContext>(
             shared_from_this()),
         data = std::move(data), layout, description,
         unavailable = std::move(unavailable),
         controls = std::move(controls)]() -> llvm::Error {
          auto &context = *source;
          if (!layout->HasSameStorage(*context.m_register_layout_sp))
            for (const auto &[id, value] : controls)
              if (auto error = context.WriteRegister(id, value))
                return error;

          if (!layout->HasSameStorage(*context.m_register_layout_sp))
            return llvm::createStringError(
                "remote register format changed since checkpoint");

          if (!context.WriteRegisterImage(data, unavailable))
            return llvm::createStringError(
                "could not restore remote register values");

          context.SetRegisterSchema(description);

          return llvm::Error::success();
        });
  }

  auto layout = m_register_layout_sp;
  auto description = GetSchema();

  return CreateCheckpoint(
      [source = std::static_pointer_cast<GDBRemoteRegisterContext>(
           shared_from_this()),
       save_id, layout, description]() -> llvm::Error {
        auto &context = *source;
        auto process = std::static_pointer_cast<ProcessGDBRemote>(
            context.CalculateProcess());
        if (!process || !process->GetGDBRemote().RestoreRegisterState(
                            context.m_thread.GetProtocolID(), save_id))
          return llvm::createStringError(
              "could not restore remote register state");

        process->BumpRegisterID();
        context.m_register_layout_sp = layout;
        context.SetRegisterSchema(description);
        context.m_reg_valid.resize(layout->GetSchema()->GetRegisters().size());
        context.m_reg_data.SetData(std::make_shared<DataBufferHeap>(
            layout->GetBufferSize(RegisterImageBuffer), 0));
        context.InvalidateAllRegisters();

        return llvm::Error::success();
      });
}

bool GDBRemoteRegisterContext::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data_sp) {
  std::vector<RegisterID> unavailable;
  return ReadRegisterImage(data_sp, unavailable);
}

bool GDBRemoteRegisterContext::ReadRegisterImage(
    lldb::WritableDataBufferSP &data_sp, std::vector<RegisterID> &unavailable) {
  ExecutionContext exe_ctx(CalculateThread());

  Process *process = exe_ctx.GetProcessPtr();
  Thread *thread = exe_ctx.GetThreadPtr();
  if (process == nullptr || thread == nullptr)
    return false;

  GDBRemoteCommunicationClient &gdb_comm(
      ((ProcessGDBRemote *)process)->GetGDBRemote());

  const bool use_g_packet =
      !gdb_comm.AvoidGPackets((ProcessGDBRemote *)process);

  GDBRemoteClientBase::Lock lock(gdb_comm);
  if (lock) {
    if (gdb_comm.SyncThreadState(m_thread.GetProtocolID()))
      InvalidateAllRegisters();

    if (use_g_packet) {
      if (DataBufferSP data_buffer =
              gdb_comm.ReadAllRegisters(m_thread.GetProtocolID())) {
        data_sp = std::make_shared<DataBufferHeap>(*data_buffer);
        return true;
      }
    }

    bool captured = false;
    auto layout = m_register_layout_sp;
    for (const auto &reg : layout->GetSchema()->GetRegisters()) {
      if (!reg.value_registers.empty())
        continue;
      if (ReadRegisterBytes(*layout, reg.id))
        captured = true;
      else
        unavailable.push_back(reg.id);
      if (layout != m_register_layout_sp)
        return false;
    }
    if (!captured)
      return false;
    data_sp = std::make_shared<DataBufferHeap>(
        m_reg_data.GetDataStart(),
        m_register_layout_sp->GetBufferSize(RegisterImageBuffer));
    return true;
  } else {

    Log *log(GetLog(GDBRLog::Thread | GDBRLog::Packets));
    if (log) {
      if (log->GetVerbose()) {
        StreamString strm;
        process->DumpPluginHistory(strm);
        LLDB_LOGF(log,
                  "error: failed to get packet sequence mutex, not sending "
                  "read all registers:\n%s",
                  strm.GetData());
      } else
        LLDB_LOGF(log,
                  "error: failed to get packet sequence mutex, not sending "
                  "read all registers");
    }
  }

  data_sp.reset();
  return false;
}

bool GDBRemoteRegisterContext::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  return WriteRegisterImage(data_sp, {});
}

bool GDBRemoteRegisterContext::WriteRegisterImage(
    const lldb::DataBufferSP &data_sp, llvm::ArrayRef<RegisterID> unavailable) {
  if (!data_sp || data_sp->GetBytes() == nullptr || data_sp->GetByteSize() == 0)
    return false;

  ExecutionContext exe_ctx(CalculateThread());

  Process *process = exe_ctx.GetProcessPtr();
  Thread *thread = exe_ctx.GetThreadPtr();
  if (process == nullptr || thread == nullptr)
    return false;

  GDBRemoteCommunicationClient &gdb_comm(
      ((ProcessGDBRemote *)process)->GetGDBRemote());

  const bool use_g_packet =
      !gdb_comm.AvoidGPackets((ProcessGDBRemote *)process);

  GDBRemoteClientBase::Lock lock(gdb_comm);
  if (lock) {
    // An image with holes must be restored one register at a time. A bulk
    // write would overwrite values that were unavailable during capture.
    const auto layout = m_register_layout_sp;
    const bool bulk = use_g_packet && unavailable.empty();
    if (bulk && gdb_comm.WriteAllRegisters(
                    m_thread.GetProtocolID(),
                    {data_sp->GetBytes(), size_t(data_sp->GetByteSize())})) {
      process->BumpRegisterID();
      InvalidateAllRegisters();
      return true;
    }

    const auto registers = layout->GetSchema()->GetRegisters();
    const auto size = data_sp->GetByteSize();
    // A few stubs include slices in g. Others concatenate just the primary
    // registers, omitting the padding described by qRegisterInfo.
    enum class Packing { Layout, Primaries, All };
    Packing packing = Packing::Layout;
    if (size != layout->GetBufferSize(RegisterImageBuffer)) {
      if (!bulk)
        return false;
      uint64_t all = 0, primary = 0;
      for (const auto &reg : registers) {
        all += reg.byte_size;
        if (reg.value_registers.empty())
          primary += reg.byte_size;
      }
      if (size == primary)
        packing = Packing::Primaries;
      else if (size == all)
        packing = Packing::All;
      else
        return false;
    }

    // Older iOS debugservers corrupt the register context on individual
    // writes to fpsr and fpcr. Preserve the existing workaround.
    const auto &arch = process->GetTarget().GetArchitecture();
    const bool skip_fp_controls =
        !use_g_packet &&
        (arch.GetMachine() == llvm::Triple::aarch64 ||
         arch.GetMachine() == llvm::Triple::aarch64_32) &&
        arch.GetTriple().getVendor() == llvm::Triple::Apple &&
        arch.GetTriple().getOS() == llvm::Triple::IOS;

    size_t next = 0;
    bool wrote = false, complete = true;
    for (const auto &reg : registers) {
      const size_t offset = packing == Packing::Layout
                                ? GetRegisterImageOffset(*layout, reg.id)
                                : next;
      if (packing == Packing::All || reg.value_registers.empty())
        next += reg.byte_size;
      if (!reg.value_registers.empty() ||
          llvm::is_contained(unavailable, reg.id) ||
          (skip_fp_controls && (reg.name == "fpsr" || reg.name == "fpcr")))
        continue;

      if (offset > size || reg.byte_size > size - offset) {
        complete = false;
        continue;
      }
      SetRegisterIsUnfetched(&reg);
      if (gdb_comm.WriteRegister(m_thread.GetProtocolID(),
                                 reg.numbers[eRegisterKindProcessPlugin],
                                 {data_sp->GetBytes() + offset, reg.byte_size}))
        wrote = true;
      else
        complete = false;
    }
    // A partial write invalidates cached values too, but the checkpoint
    // remains live so that its owner can retry.
    if (wrote) {
      process->BumpRegisterID();
      InvalidateAllRegisters();
    }
    return wrote && complete;
  } else {
    Log *log(GetLog(GDBRLog::Thread | GDBRLog::Packets));
    if (log) {
      if (log->GetVerbose()) {
        StreamString strm;
        process->DumpPluginHistory(strm);
        LLDB_LOGF(log,
                  "error: failed to get packet sequence mutex, not sending "
                  "write all registers:\n%s",
                  strm.GetData());
      } else
        LLDB_LOGF(log,
                  "error: failed to get packet sequence mutex, not sending "
                  "write all registers");
    }
  }
  return false;
}

bool GDBRemoteRegisterContext::RegisterWriteCausesReconfigure(
    const llvm::StringRef name) {
  ExecutionContext exe_ctx(CalculateThread());
  const Architecture *architecture =
      exe_ctx.GetProcessRef().GetTarget().GetArchitecturePlugin();
  return architecture && architecture->RegisterWriteCausesReconfigure(name);
}

bool GDBRemoteRegisterContext::ReconfigureRegisterLayout() {
  ExecutionContext exe_ctx(CalculateThread());
  const Architecture *architecture =
      exe_ctx.GetProcessRef().GetTarget().GetArchitecturePlugin();
  if (!architecture || !architecture->ReconfigureRegisterLayout(
                           m_register_layout_sp, m_reg_data, *this))
    return false;

  SetRegisterSchema(m_register_layout_sp->GetSchema());
  m_reg_valid.resize(m_register_layout_sp->GetSchema()->GetRegisters().size());
  InvalidateAllRegisters();

  return true;
}
