//===-- ABISysV_mips.cpp --------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ABISysV_mips.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/TargetParser/Triple.h"

#include "lldb/Core/Module.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Value.h"
#include "lldb/Register/MIPS/Schema.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Symbol/UnwindPlan.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/StackFrame.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/Thread.h"
#include "lldb/Target/ThreadRegisterContext.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/Status.h"
#include "lldb/ValueObject/ValueObjectConstResult.h"
#include "lldb/ValueObject/ValueObjectMemory.h"
#include "lldb/ValueObject/ValueObjectRegister.h"
#include <optional>

using namespace lldb;
using namespace lldb_private;

LLDB_PLUGIN_DEFINE(ABISysV_mips)

void ABISysV_mips::AugmentRegisterInfo(std::vector<ParsedRegister> &regs) {
  static const auto schema =
      llvm::cantFail(registers::mips::CreateSchema(registers::mips::ABI::O32));
  AugmentRegisterInfoFromSchema(regs, *schema);
}

size_t ABISysV_mips::GetRedZoneSize() const { return 0; }

// Static Functions

ABISP
ABISysV_mips::CreateInstance(lldb::ProcessSP process_sp, const ArchSpec &arch) {
  const llvm::Triple::ArchType arch_type = arch.GetTriple().getArch();
  if ((arch_type == llvm::Triple::mips) ||
      (arch_type == llvm::Triple::mipsel)) {
    return ABISP(
        new ABISysV_mips(std::move(process_sp), MakeMCRegisterInfo(arch)));
  }
  return ABISP();
}

bool ABISysV_mips::PrepareTrivialCall(Thread &thread, addr_t sp,
                                      addr_t func_addr, addr_t return_addr,
                                      llvm::ArrayRef<addr_t> args) const {
  Log *log = GetLog(LLDBLog::Expressions);

  if (log) {
    StreamString s;
    s.Printf("ABISysV_mips::PrepareTrivialCall (tid = 0x%" PRIx64
             ", sp = 0x%" PRIx64 ", func_addr = 0x%" PRIx64
             ", return_addr = 0x%" PRIx64,
             thread.GetID(), (uint64_t)sp, (uint64_t)func_addr,
             (uint64_t)return_addr);

    for (size_t i = 0; i < args.size(); ++i)
      s.Printf(", arg%zd = 0x%" PRIx64, i + 1, args[i]);
    s.PutCString(")");
    log->PutString(s.GetString());
  }

  ThreadRegisterContext *reg_ctx = thread.GetRegisterContext().get();
  if (!reg_ctx)
    return false;

  const RegisterDescriptor *reg_info = nullptr;

  RegisterValue reg_value;

  // Argument registers
  const char *reg_names[] = {"r4", "r5", "r6", "r7"};

  llvm::ArrayRef<addr_t>::iterator ai = args.begin(), ae = args.end();

  // Write arguments to registers
  for (size_t i = 0; i < std::size(reg_names); ++i) {
    if (ai == ae)
      break;

    reg_info = reg_ctx->GetSchemaOrEmpty()->FindByNumber(
        eRegisterKindGeneric, LLDB_REGNUM_GENERIC_ARG1 + i);
    LLDB_LOGF(log, "About to write arg%zd (0x%" PRIx64 ") into %s", i + 1,
              args[i], reg_info->name.c_str());

    if (llvm::errorToBool(reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
            (reg_info ? reg_info->id : RegisterID::Invalid), args[i])))
      return false;

    ++ai;
  }

  // If we have more than 4 arguments --Spill onto the stack
  if (ai != ae) {
    // No of arguments to go on stack
    size_t num_stack_regs = args.size();

    // Allocate needed space for args on the stack
    sp -= (num_stack_regs * 4);

    // Keep the stack 8 byte aligned
    sp &= ~(8ull - 1ull);

    // just using arg1 to get the right size
    const RegisterDescriptor *reg_info =
        reg_ctx->GetSchemaOrEmpty()->FindByNumber(eRegisterKindGeneric,
                                                  LLDB_REGNUM_GENERIC_ARG1);

    addr_t arg_pos = sp + 16;

    size_t i = 4;
    for (; ai != ae; ++ai) {
      reg_value.SetUInt32(*ai);
      LLDB_LOGF(log, "About to write arg%zd (0x%" PRIx64 ") at  0x%" PRIx64 "",
                i + 1, args[i], arg_pos);

      if (reg_ctx
              ->WriteRegisterValueToMemory(reg_info, arg_pos,
                                           reg_info->byte_size, reg_value)
              .Fail())
        return false;
      arg_pos += reg_info->byte_size;
      i++;
    }
  }

  Status error;
  const RegisterDescriptor *pc_reg_info =
      reg_ctx->GetSchemaOrEmpty()->FindByNumber(eRegisterKindGeneric,
                                                LLDB_REGNUM_GENERIC_PC);
  const RegisterDescriptor *sp_reg_info =
      reg_ctx->GetSchemaOrEmpty()->FindByNumber(eRegisterKindGeneric,
                                                LLDB_REGNUM_GENERIC_SP);
  const RegisterDescriptor *ra_reg_info =
      reg_ctx->GetSchemaOrEmpty()->FindByNumber(eRegisterKindGeneric,
                                                LLDB_REGNUM_GENERIC_RA);
  const RegisterDescriptor *r25_info =
      reg_ctx->GetSchemaOrEmpty()->FindByName("r25", 0);
  const RegisterDescriptor *r0_info =
      reg_ctx->GetSchemaOrEmpty()->FindByName("zero", 0);

  LLDB_LOGF(log, "Writing R0: 0x%" PRIx64, (uint64_t)0);

  /* Write r0 with 0, in case we are stopped in syscall,
   * such setting prevents automatic decrement of the PC.
   * This clears the bug 23659 for MIPS.
  */
  if (llvm::errorToBool(reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
          (r0_info ? r0_info->id : RegisterID::Invalid), (uint64_t)0)))
    return false;

  LLDB_LOGF(log, "Writing SP: 0x%" PRIx64, (uint64_t)sp);

  // Set "sp" to the requested value
  if (llvm::errorToBool(reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
          (sp_reg_info ? sp_reg_info->id : RegisterID::Invalid), sp)))
    return false;

  LLDB_LOGF(log, "Writing RA: 0x%" PRIx64, (uint64_t)return_addr);

  // Set "ra" to the return address
  if (llvm::errorToBool(reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
          (ra_reg_info ? ra_reg_info->id : RegisterID::Invalid), return_addr)))
    return false;

  LLDB_LOGF(log, "Writing PC: 0x%" PRIx64, (uint64_t)func_addr);

  // Set pc to the address of the called function.
  if (llvm::errorToBool(reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
          (pc_reg_info ? pc_reg_info->id : RegisterID::Invalid), func_addr)))
    return false;

  LLDB_LOGF(log, "Writing r25: 0x%" PRIx64, (uint64_t)func_addr);

  // All callers of position independent functions must place the address of
  // the called function in t9 (r25)
  if (llvm::errorToBool(reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
          (r25_info ? r25_info->id : RegisterID::Invalid), func_addr)))
    return false;

  return true;
}

bool ABISysV_mips::GetArgumentValues(Thread &thread, ValueList &values) const {
  return false;
}

Status ABISysV_mips::SetReturnValueObject(lldb::StackFrameSP &frame_sp,
                                          lldb::ValueObjectSP &new_value_sp) {
  Status error;
  if (!new_value_sp) {
    error = Status::FromErrorString("Empty value object for return value.");
    return error;
  }

  CompilerType compiler_type = new_value_sp->GetCompilerType();
  if (!compiler_type) {
    error = Status::FromErrorString("Null clang type for return value.");
    return error;
  }

  Thread *thread = frame_sp->GetThread().get();

  bool is_signed;

  ThreadRegisterContext *reg_ctx = thread->GetRegisterContext().get();

  bool set_it_simple = false;
  if (compiler_type.IsIntegerOrEnumerationType(is_signed) ||
      compiler_type.IsPointerType()) {
    DataExtractor data;
    Status data_error;
    size_t num_bytes = new_value_sp->GetData(data, data_error);
    if (data_error.Fail()) {
      error = Status::FromErrorStringWithFormat(
          "Couldn't convert return value to raw data: %s",
          data_error.AsCString());
      return error;
    }

    lldb::offset_t offset = 0;
    if (num_bytes <= 8) {
      const RegisterDescriptor *r2_info =
          reg_ctx->GetSchemaOrEmpty()->FindByName("r2", 0);
      if (num_bytes <= 4) {
        uint32_t raw_value = data.GetMaxU32(&offset, num_bytes);

        if (!llvm::errorToBool(
                reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
                    (r2_info ? r2_info->id : RegisterID::Invalid), raw_value)))
          set_it_simple = true;
      } else {
        uint32_t raw_value = data.GetMaxU32(&offset, 4);

        if (!llvm::errorToBool(
                reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
                    (r2_info ? r2_info->id : RegisterID::Invalid),
                    raw_value))) {
          const RegisterDescriptor *r3_info =
              reg_ctx->GetSchemaOrEmpty()->FindByName("r3", 0);
          uint32_t raw_value = data.GetMaxU32(&offset, num_bytes - offset);

          if (!llvm::errorToBool(
                  reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
                      (r3_info ? r3_info->id : RegisterID::Invalid),
                      raw_value)))
            set_it_simple = true;
        }
      }
    } else {
      error = Status::FromErrorString(
          "We don't support returning longer than 64 bit "
          "integer values at present.");
    }
  }

  if (!set_it_simple)
    error = Status::FromErrorString(
        "We only support setting simple integer return types at present.");

  return error;
}

ValueObjectSP ABISysV_mips::GetReturnValueObjectSimple(
    Thread &thread, CompilerType &return_compiler_type) const {
  ValueObjectSP return_valobj_sp;
  return return_valobj_sp;
}

ValueObjectSP ABISysV_mips::GetReturnValueObjectImpl(
    Thread &thread, CompilerType &return_compiler_type) const {
  ValueObjectSP return_valobj_sp;
  Value value;

  if (!return_compiler_type)
    return return_valobj_sp;

  ExecutionContext exe_ctx(thread.shared_from_this());
  if (exe_ctx.GetTargetPtr() == nullptr || exe_ctx.GetProcessPtr() == nullptr)
    return return_valobj_sp;

  Target *target = exe_ctx.GetTargetPtr();
  const ArchSpec target_arch = target->GetArchitecture();
  ByteOrder target_byte_order = target_arch.GetByteOrder();
  value.SetCompilerType(return_compiler_type);
  uint32_t fp_flag =
      target_arch.GetFlags() & lldb_private::ArchSpec::eMIPS_ABI_FP_mask;

  ThreadRegisterContext *reg_ctx = thread.GetRegisterContext().get();
  if (!reg_ctx)
    return return_valobj_sp;

  bool is_signed = false;

  // In MIPS register "r2" (v0) holds the integer function return values
  const RegisterDescriptor *r2_reg_info =
      reg_ctx->GetSchemaOrEmpty()->FindByName("r2", 0);
  std::optional<uint64_t> bit_width =
      llvm::expectedToOptional(return_compiler_type.GetBitSize(&thread));
  if (!bit_width)
    return return_valobj_sp;
  if (return_compiler_type.IsIntegerOrEnumerationType(is_signed)) {
    switch (*bit_width) {
    default:
      return return_valobj_sp;
    case 64: {
      const RegisterDescriptor *r3_reg_info =
          reg_ctx->GetSchemaOrEmpty()->FindByName("r3", 0);
      uint64_t raw_value;
      raw_value =
          reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
              (r2_reg_info ? r2_reg_info->id : RegisterID::Invalid), 0) &
          UINT32_MAX;
      raw_value |=
          ((uint64_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                          (r3_reg_info ? r3_reg_info->id : RegisterID::Invalid),
                          0) &
                      UINT32_MAX))
          << 32;
      if (is_signed)
        value.GetScalar() = (int64_t)raw_value;
      else
        value.GetScalar() = (uint64_t)raw_value;
    } break;
    case 32:
      if (is_signed)
        value.GetScalar() =
            (int32_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                          (r2_reg_info ? r2_reg_info->id : RegisterID::Invalid),
                          0) &
                      UINT32_MAX);
      else
        value.GetScalar() =
            (uint32_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                           (r2_reg_info ? r2_reg_info->id
                                        : RegisterID::Invalid),
                           0) &
                       UINT32_MAX);
      break;
    case 16:
      if (is_signed)
        value.GetScalar() =
            (int16_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                          (r2_reg_info ? r2_reg_info->id : RegisterID::Invalid),
                          0) &
                      UINT16_MAX);
      else
        value.GetScalar() =
            (uint16_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                           (r2_reg_info ? r2_reg_info->id
                                        : RegisterID::Invalid),
                           0) &
                       UINT16_MAX);
      break;
    case 8:
      if (is_signed)
        value.GetScalar() =
            (int8_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                         (r2_reg_info ? r2_reg_info->id : RegisterID::Invalid),
                         0) &
                     UINT8_MAX);
      else
        value.GetScalar() =
            (uint8_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                          (r2_reg_info ? r2_reg_info->id : RegisterID::Invalid),
                          0) &
                      UINT8_MAX);
      break;
    }
  } else if (return_compiler_type.IsPointerType()) {
    uint32_t ptr =
        thread.GetRegisterContext()->RegisterContext::ReadRegisterAsUnsigned(
            (r2_reg_info ? r2_reg_info->id : RegisterID::Invalid), 0) &
        UINT32_MAX;
    value.GetScalar() = ptr;
  } else if (return_compiler_type.IsAggregateType()) {
    // Structure/Vector is always passed in memory and pointer to that memory
    // is passed in r2.
    uint64_t mem_address = reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
        (reg_ctx->GetSchemaOrEmpty()->FindByName("r2", 0))->id, 0);

    // We have got the address. Create a memory object out of it
    return_valobj_sp = ValueObjectMemory::Create(
        &thread, "", Address(mem_address), return_compiler_type);
    return return_valobj_sp;
  } else if (return_compiler_type.IsRealFloatingPointType()) {
    if (IsSoftFloat(fp_flag)) {
      uint64_t raw_value = reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
          (r2_reg_info ? r2_reg_info->id : RegisterID::Invalid), 0);

      switch (*bit_width) {
      default:
        return return_valobj_sp;
      case 32:
        static_assert(sizeof(float) == sizeof(uint32_t));
        value.GetScalar() = *((float *)(&raw_value));
        break;
      case 64:
        static_assert(sizeof(double) == sizeof(uint64_t));

        const RegisterDescriptor *r3_reg_info =
            reg_ctx->GetSchemaOrEmpty()->FindByName("r3", 0);
        if (target_byte_order == eByteOrderLittle)
          raw_value =
              ((reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                   (r3_reg_info ? r3_reg_info->id : RegisterID::Invalid), 0))
               << 32) |
              raw_value;
        else
          raw_value =
              (raw_value << 32) |
              reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                  (r3_reg_info ? r3_reg_info->id : RegisterID::Invalid), 0);
        value.GetScalar() = *((double *)(&raw_value));
        break;
      }
    }

    else {
      const RegisterDescriptor *f0_info =
          reg_ctx->GetSchemaOrEmpty()->FindByName("f0", 0);
      RegisterValue f0_value;
      DataExtractor f0_data;
      llvm::consumeError(
          reg_ctx->ReadRegister((f0_info ? f0_info->id : RegisterID::Invalid))
              .moveInto(f0_value));
      f0_value.GetData(f0_data);
      lldb::offset_t offset = 0;

      switch (*bit_width) {
      default:
        return return_valobj_sp;
      case 64: {
        static_assert(sizeof(double) == sizeof(uint64_t));

        const RegisterDescriptor *f1_info =
            reg_ctx->GetSchemaOrEmpty()->FindByName("f1", 0);
        RegisterValue f1_value;
        DataExtractor f1_data;
        llvm::consumeError(
            reg_ctx->ReadRegister((f1_info ? f1_info->id : RegisterID::Invalid))
                .moveInto(f1_value));

        DataExtractor *copy_from_extractor = nullptr;
        WritableDataBufferSP data_sp(new DataBufferHeap(8, 0));
        DataExtractor return_ext(
            data_sp, target_byte_order,
            target->GetArchitecture().GetAddressByteSize());

        if (target_byte_order == eByteOrderLittle) {
          copy_from_extractor = &f0_data;
          copy_from_extractor->CopyByteOrderedData(
              offset, 4, data_sp->GetBytes(), 4, target_byte_order);
          f1_value.GetData(f1_data);
          copy_from_extractor = &f1_data;
          copy_from_extractor->CopyByteOrderedData(
              offset, 4, data_sp->GetBytes() + 4, 4, target_byte_order);
        } else {
          copy_from_extractor = &f0_data;
          copy_from_extractor->CopyByteOrderedData(
              offset, 4, data_sp->GetBytes() + 4, 4, target_byte_order);
          f1_value.GetData(f1_data);
          copy_from_extractor = &f1_data;
          copy_from_extractor->CopyByteOrderedData(
              offset, 4, data_sp->GetBytes(), 4, target_byte_order);
        }
        value.GetScalar() = (double)return_ext.GetDouble(&offset);
        break;
      }
      case 32: {
        static_assert(sizeof(float) == sizeof(uint32_t));
        value.GetScalar() = (float)f0_data.GetFloat(&offset);
        break;
      }
      }
    }
  } else {
    // not handled yet
    return return_valobj_sp;
  }

  // If we get here, we have a valid Value, so make our ValueObject out of it:

  return_valobj_sp = ValueObjectConstResult::Create(
      thread.GetStackFrameAtIndex(0).get(), value, "");
  return return_valobj_sp;
}

UnwindPlanSP ABISysV_mips::CreateFunctionEntryUnwindPlan() {
  UnwindPlan::Row row;

  // Our Call Frame Address is the stack pointer value
  row.GetCFAValue().SetIsRegisterPlusOffset(LLDB_REGNUM_GENERIC_SP, 0);

  // The previous PC is in the RA, all other registers are the same.
  row.SetRegisterLocationToRegister(LLDB_REGNUM_GENERIC_PC,
                                    LLDB_REGNUM_GENERIC_RA, true);

  auto plan_sp = std::make_shared<UnwindPlan>(eRegisterKindGeneric);
  plan_sp->AppendRow(std::move(row));
  plan_sp->SetSourceName("mips at-func-entry default");
  plan_sp->SetSourcedFromCompiler(eLazyBoolNo);
  plan_sp->SetReturnAddressRegister(LLDB_REGNUM_GENERIC_RA);
  return plan_sp;
}

UnwindPlanSP ABISysV_mips::CreateDefaultUnwindPlan() {
  UnwindPlan::Row row;

  row.SetUnspecifiedRegistersAreUndefined(true);
  row.GetCFAValue().SetIsRegisterPlusOffset(LLDB_REGNUM_GENERIC_SP, 0);

  row.SetRegisterLocationToRegister(LLDB_REGNUM_GENERIC_PC,
                                    LLDB_REGNUM_GENERIC_RA, true);

  auto plan_sp = std::make_shared<UnwindPlan>(eRegisterKindGeneric);
  plan_sp->AppendRow(std::move(row));
  plan_sp->SetSourceName("mips default unwind plan");
  plan_sp->SetSourcedFromCompiler(eLazyBoolNo);
  plan_sp->SetUnwindPlanValidAtAllInstructions(eLazyBoolNo);
  plan_sp->SetUnwindPlanForSignalTrap(eLazyBoolNo);
  return plan_sp;
}

bool ABISysV_mips::RegisterIsVolatile(const RegisterDescriptor *reg_info) {
  return !RegisterIsCalleeSaved(reg_info);
}

bool ABISysV_mips::IsSoftFloat(uint32_t fp_flags) const {
  return (fp_flags == lldb_private::ArchSpec::eMIPS_ABI_FP_SOFT);
}

bool ABISysV_mips::RegisterIsCalleeSaved(const RegisterDescriptor *reg_info) {
  if (reg_info) {
    // Preserved registers are :
    // r16-r23, r28, r29, r30, r31
    const char *name = reg_info->name.c_str();

    if (name[0] == 'r') {
      switch (name[1]) {
      case '1':
        if (name[2] == '6' || name[2] == '7' || name[2] == '8' ||
            name[2] == '9') // r16-r19
          return name[3] == '\0';
        break;
      case '2':
        if (name[2] == '0' || name[2] == '1' || name[2] == '2' ||
            name[2] == '3'                       // r20-r23
            || name[2] == '8' || name[2] == '9') // r28 and r29
          return name[3] == '\0';
        break;
      case '3':
        if (name[2] == '0' || name[2] == '1') // r30 and r31
          return name[3] == '\0';
        break;
      }

      if (name[0] == 'g' && name[1] == 'p' && name[2] == '\0') // gp (r28)
        return true;
      if (name[0] == 's' && name[1] == 'p' && name[2] == '\0') // sp (r29)
        return true;
      if (name[0] == 'f' && name[1] == 'p' && name[2] == '\0') // fp (r30)
        return true;
      if (name[0] == 'r' && name[1] == 'a' && name[2] == '\0') // ra (r31)
        return true;
    }
  }
  return false;
}

void ABISysV_mips::Initialize() {
  PluginManager::RegisterPlugin(
      GetPluginNameStatic(), "System V ABI for mips targets", CreateInstance);
}

void ABISysV_mips::Terminate() {
  PluginManager::UnregisterPlugin(CreateInstance);
}
