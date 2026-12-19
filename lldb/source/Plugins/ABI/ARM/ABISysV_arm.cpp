//===-- ABISysV_arm.cpp ---------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ABISysV_arm.h"

#include <optional>
#include <vector>

#include "llvm/ADT/STLExtras.h"
#include "llvm/TargetParser/Triple.h"

#include "lldb/Core/Module.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Value.h"
#include "lldb/Symbol/UnwindPlan.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/ThreadRegisterContext.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/Thread.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Utility/Scalar.h"
#include "lldb/Utility/Status.h"
#include "lldb/ValueObject/ValueObjectConstResult.h"

#include "Plugins/Process/Utility/ARMDefines.h"
#include "lldb/Register/ARM32/DWARF.h"

namespace dwarf_regs = lldb_private::registers::arm32::dwarf;
using namespace lldb;
using namespace lldb_private;

LLDB_PLUGIN_DEFINE(ABISysV_arm)

size_t ABISysV_arm::GetRedZoneSize() const { return 0; }

// Static Functions

ABISP
ABISysV_arm::CreateInstance(lldb::ProcessSP process_sp, const ArchSpec &arch) {
  const llvm::Triple::ArchType arch_type = arch.GetTriple().getArch();
  const llvm::Triple::VendorType vendor_type = arch.GetTriple().getVendor();

  if (vendor_type != llvm::Triple::Apple) {
    if ((arch_type == llvm::Triple::arm) ||
        (arch_type == llvm::Triple::thumb)) {
      return ABISP(
          new ABISysV_arm(std::move(process_sp), MakeMCRegisterInfo(arch)));
    }
  }

  return ABISP();
}

bool ABISysV_arm::PrepareTrivialCall(Thread &thread, addr_t sp,
                                     addr_t function_addr, addr_t return_addr,
                                     llvm::ArrayRef<addr_t> args) const {
  ThreadRegisterContext *reg_ctx = thread.GetRegisterContext().get();
  if (!reg_ctx)
    return false;

  const RegisterID pc_reg_num = reg_ctx->GetSchemaOrEmpty()->FindIDByNumber(
      eRegisterKindGeneric, LLDB_REGNUM_GENERIC_PC);
  const RegisterID sp_reg_num = reg_ctx->GetSchemaOrEmpty()->FindIDByNumber(
      eRegisterKindGeneric, LLDB_REGNUM_GENERIC_SP);
  const RegisterID ra_reg_num = reg_ctx->GetSchemaOrEmpty()->FindIDByNumber(
      eRegisterKindGeneric, LLDB_REGNUM_GENERIC_RA);

  RegisterValue reg_value;

  const uint8_t reg_names[] = {
      LLDB_REGNUM_GENERIC_ARG1, LLDB_REGNUM_GENERIC_ARG2,
      LLDB_REGNUM_GENERIC_ARG3, LLDB_REGNUM_GENERIC_ARG4};

  llvm::ArrayRef<addr_t>::iterator ai = args.begin(), ae = args.end();

  for (size_t i = 0; i < std::size(reg_names); ++i) {
    if (ai == ae)
      break;

    reg_value.SetUInt32(*ai);
    if (llvm::errorToBool(reg_ctx->WriteRegister(
            (reg_ctx->GetSchemaOrEmpty()->FindByNumber(eRegisterKindGeneric,
                                                       reg_names[i])
                 ? (reg_ctx->GetSchemaOrEmpty()->FindByNumber(
                        eRegisterKindGeneric, reg_names[i]))
                       ->id
                 : RegisterID::Invalid),
            reg_value)))
      return false;

    ++ai;
  }

  if (ai != ae) {
    // Spill onto the stack
    size_t num_stack_regs = ae - ai;

    sp -= (num_stack_regs * 4);
    // Keep the stack 8 byte aligned, not that we need to
    sp &= ~(8ull - 1ull);

    // just using arg1 to get the right size
    const RegisterDescriptor *reg_info =
        reg_ctx->GetSchemaOrEmpty()->FindByNumber(eRegisterKindGeneric,
                                                  LLDB_REGNUM_GENERIC_ARG1);

    addr_t arg_pos = sp;

    for (; ai != ae; ++ai) {
      reg_value.SetUInt32(*ai);
      if (reg_ctx
              ->WriteRegisterValueToMemory(reg_info, arg_pos,
                                           reg_info->byte_size, reg_value)
              .Fail())
        return false;
      arg_pos += reg_info->byte_size;
    }
  }

  TargetSP target_sp(thread.CalculateTarget());
  Address so_addr;

  // Figure out if our return address is ARM or Thumb by using the
  // Address::GetCallableLoadAddress(Target*) which will figure out the ARM
  // thumb-ness and set the correct address bits for us.
  so_addr.SetLoadAddress(return_addr, target_sp.get());
  return_addr = so_addr.GetCallableLoadAddress(target_sp.get());

  // Set "lr" to the return address
  if (llvm::errorToBool(reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
          ra_reg_num, return_addr)))
    return false;

  // Set "sp" to the requested value
  if (llvm::errorToBool(
          reg_ctx->RegisterContext::WriteRegisterFromUnsigned(sp_reg_num, sp)))
    return false;

  // If bit zero or 1 is set, this must be a thumb function, no need to figure
  // this out from the symbols.
  so_addr.SetLoadAddress(function_addr, target_sp.get());
  function_addr = so_addr.GetCallableLoadAddress(target_sp.get());

  const RegisterDescriptor *cpsr_reg_info =
      reg_ctx->GetSchemaOrEmpty()->FindByNumber(eRegisterKindGeneric,
                                                LLDB_REGNUM_GENERIC_FLAGS);
  const uint32_t curr_cpsr = reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
      (cpsr_reg_info ? cpsr_reg_info->id : RegisterID::Invalid), 0);

  // Make a new CPSR and mask out any Thumb IT (if/then) bits
  uint32_t new_cpsr = curr_cpsr & ~MASK_CPSR_IT_MASK;
  // If bit zero or 1 is set, this must be thumb...
  if (function_addr & 1ull)
    new_cpsr |= MASK_CPSR_T; // Set T bit in CPSR
  else
    new_cpsr &= ~MASK_CPSR_T; // Clear T bit in CPSR

  if (new_cpsr != curr_cpsr) {
    if (llvm::errorToBool(reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
            (cpsr_reg_info ? cpsr_reg_info->id : RegisterID::Invalid),
            new_cpsr)))
      return false;
  }

  function_addr &=
      ~1ull; // clear bit zero since the CPSR will take care of the mode for us

  // Set "pc" to the address requested
  return !llvm::errorToBool(reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
      pc_reg_num, function_addr));
}

bool ABISysV_arm::GetArgumentValues(Thread &thread, ValueList &values) const {
  uint32_t num_values = values.GetSize();

  ExecutionContext exe_ctx(thread.shared_from_this());
  // For now, assume that the types in the AST values come from the Target's
  // scratch AST.

  // Extract the register context so we can read arguments from registers

  ThreadRegisterContext *reg_ctx = thread.GetRegisterContext().get();

  if (!reg_ctx)
    return false;

  addr_t sp = 0;

  for (uint32_t value_idx = 0; value_idx < num_values; ++value_idx) {
    // We currently only support extracting values with Clang QualTypes. Do we
    // care about others?
    Value *value = values.GetValueAtIndex(value_idx);

    if (!value)
      return false;

    CompilerType compiler_type = value->GetCompilerType();
    if (compiler_type) {
      bool is_signed = false;
      size_t bit_width = 0;
      if (compiler_type.IsIntegerOrEnumerationType(is_signed) ||
          compiler_type.IsPointerOrReferenceType()) {
        if (std::optional<uint64_t> size =
                llvm::expectedToOptional(compiler_type.GetBitSize(&thread)))
          bit_width = *size;
      } else {
        // We only handle integer, pointer and reference types currently...
        return false;
      }

      if (bit_width <= (exe_ctx.GetProcessRef().GetAddressByteSize() * 8)) {
        if (value_idx < 4) {
          // Arguments 1-4 are in r0-r3...
          const RegisterDescriptor *arg_reg_info = nullptr;
          arg_reg_info = reg_ctx->GetSchemaOrEmpty()->FindByNumber(
              eRegisterKindGeneric, LLDB_REGNUM_GENERIC_ARG1 + value_idx);
          if (arg_reg_info) {
            RegisterValue reg_value;

            if (!llvm::errorToBool(
                    reg_ctx
                        ->ReadRegister((arg_reg_info ? arg_reg_info->id
                                                     : RegisterID::Invalid))
                        .moveInto(reg_value))) {
              if (is_signed)
                reg_value.SignExtend(bit_width);
              if (!reg_value.GetScalarValue(value->GetScalar()))
                return false;
              continue;
            }
          }
          return false;
        } else {
          if (sp == 0) {
            // Read the stack pointer if it already hasn't been read
            sp = reg_ctx->GetSP(0);
            if (sp == 0)
              return false;
          }

          // Arguments 5 on up are on the stack
          const uint32_t arg_byte_size = (bit_width + (8 - 1)) / 8;
          Status error;
          if (!exe_ctx.GetProcessRef().ReadScalarIntegerFromMemory(
                  sp, arg_byte_size, is_signed, value->GetScalar(), error))
            return false;

          sp += arg_byte_size;
        }
      }
    }
  }
  return true;
}

static bool GetReturnValuePassedInMemory(Thread &thread,
                                         ThreadRegisterContext *reg_ctx,
                                         size_t byte_size, Value &value) {
  Status error;
  DataBufferHeap buffer(byte_size, 0);

  const RegisterDescriptor *r0_reg_info =
      reg_ctx->GetSchemaOrEmpty()->FindByNumber(eRegisterKindGeneric,
                                                LLDB_REGNUM_GENERIC_ARG1);
  uint32_t address =
      reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
          (r0_reg_info ? r0_reg_info->id : RegisterID::Invalid), 0) &
      UINT32_MAX;
  thread.GetProcess()->ReadMemory(address, buffer.GetBytes(),
                                  buffer.GetByteSize(), error);

  if (error.Fail())
    return false;

  value.SetBytes(buffer.GetBytes(), buffer.GetByteSize());
  return true;
}

bool ABISysV_arm::IsArmHardFloat(Thread &thread) const {
  ProcessSP process_sp(thread.GetProcess());
  if (process_sp) {
    const ArchSpec &arch(process_sp->GetTarget().GetArchitecture());

    return (arch.GetFlags() & ArchSpec::eARM_abi_hard_float) != 0;
  }

  return false;
}

ValueObjectSP ABISysV_arm::GetReturnValueObjectImpl(
    Thread &thread, lldb_private::CompilerType &compiler_type) const {
  Value value;
  ValueObjectSP return_valobj_sp;

  if (!compiler_type)
    return return_valobj_sp;

  // value.SetContext (Value::eContextTypeClangType,
  // compiler_type.GetOpaqueQualType());
  value.SetCompilerType(compiler_type);

  ThreadRegisterContext *reg_ctx = thread.GetRegisterContext().get();
  if (!reg_ctx)
    return return_valobj_sp;

  bool is_signed;
  bool is_vfp_candidate = false;
  uint8_t vfp_count = 0;
  uint8_t vfp_byte_size = 0;

  // Get the pointer to the first stack argument so we have a place to start
  // when reading data

  const RegisterDescriptor *r0_reg_info =
      reg_ctx->GetSchemaOrEmpty()->FindByNumber(eRegisterKindGeneric,
                                                LLDB_REGNUM_GENERIC_ARG1);
  std::optional<uint64_t> bit_width =
      llvm::expectedToOptional(compiler_type.GetBitSize(&thread));
  std::optional<uint64_t> byte_size =
      llvm::expectedToOptional(compiler_type.GetByteSize(&thread));
  if (!bit_width || !byte_size)
    return return_valobj_sp;

  if (compiler_type.IsIntegerOrEnumerationType(is_signed)) {
    switch (*bit_width) {
    default:
      return return_valobj_sp;
    case 64: {
      const RegisterDescriptor *r1_reg_info =
          reg_ctx->GetSchemaOrEmpty()->FindByNumber(eRegisterKindGeneric,
                                                    LLDB_REGNUM_GENERIC_ARG2);
      uint64_t raw_value;
      raw_value =
          reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
              (r0_reg_info ? r0_reg_info->id : RegisterID::Invalid), 0) &
          UINT32_MAX;
      raw_value |=
          ((uint64_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                          (r1_reg_info ? r1_reg_info->id : RegisterID::Invalid),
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
                          (r0_reg_info ? r0_reg_info->id : RegisterID::Invalid),
                          0) &
                      UINT32_MAX);
      else
        value.GetScalar() =
            (uint32_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                           (r0_reg_info ? r0_reg_info->id
                                        : RegisterID::Invalid),
                           0) &
                       UINT32_MAX);
      break;
    case 16:
      if (is_signed)
        value.GetScalar() =
            (int16_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                          (r0_reg_info ? r0_reg_info->id : RegisterID::Invalid),
                          0) &
                      UINT16_MAX);
      else
        value.GetScalar() =
            (uint16_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                           (r0_reg_info ? r0_reg_info->id
                                        : RegisterID::Invalid),
                           0) &
                       UINT16_MAX);
      break;
    case 8:
      if (is_signed)
        value.GetScalar() =
            (int8_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                         (r0_reg_info ? r0_reg_info->id : RegisterID::Invalid),
                         0) &
                     UINT8_MAX);
      else
        value.GetScalar() =
            (uint8_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                          (r0_reg_info ? r0_reg_info->id : RegisterID::Invalid),
                          0) &
                      UINT8_MAX);
      break;
    }
  } else if (compiler_type.IsPointerType()) {
    uint32_t ptr =
        thread.GetRegisterContext()->RegisterContext::ReadRegisterAsUnsigned(
            (r0_reg_info ? r0_reg_info->id : RegisterID::Invalid), 0) &
        UINT32_MAX;
    value.GetScalar() = ptr;
  } else if (compiler_type.IsVectorType()) {
    if (IsArmHardFloat(thread) && (*byte_size == 8 || *byte_size == 16)) {
      is_vfp_candidate = true;
      vfp_byte_size = 8;
      vfp_count = (*byte_size == 8 ? 1 : 2);
    } else if (*byte_size <= 16) {
      DataBufferHeap buffer(16, 0);
      uint32_t *buffer_ptr = (uint32_t *)buffer.GetBytes();

      for (uint32_t i = 0; 4 * i < *byte_size; ++i) {
        const RegisterDescriptor *reg_info =
            reg_ctx->GetSchemaOrEmpty()->FindByNumber(
                eRegisterKindGeneric, LLDB_REGNUM_GENERIC_ARG1 + i);
        buffer_ptr[i] =
            reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                (reg_info ? reg_info->id : RegisterID::Invalid), 0) &
            UINT32_MAX;
      }
      value.SetBytes(buffer.GetBytes(), *byte_size);
    } else {
      if (!GetReturnValuePassedInMemory(thread, reg_ctx, *byte_size, value))
        return return_valobj_sp;
    }
  } else if (compiler_type.IsFloatingPointType()) {
    if (!compiler_type.IsCompleteType()) {
      switch (*bit_width) {
      default:
        return return_valobj_sp;
      case 64: {
        static_assert(sizeof(double) == sizeof(uint64_t));

        if (IsArmHardFloat(thread)) {
          RegisterValue reg_value;
          const RegisterDescriptor *d0_reg_info =
              reg_ctx->GetSchemaOrEmpty()->FindByName("d0", 0);
          llvm::consumeError(
              reg_ctx
                  ->ReadRegister(
                      (d0_reg_info ? d0_reg_info->id : RegisterID::Invalid))
                  .moveInto(reg_value));
          value.GetScalar() = reg_value.GetAsDouble();
        } else {
          uint64_t raw_value;
          const RegisterDescriptor *r1_reg_info =
              reg_ctx->GetSchemaOrEmpty()->FindByNumber(
                  eRegisterKindGeneric, LLDB_REGNUM_GENERIC_ARG2);
          raw_value =
              reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                  (r0_reg_info ? r0_reg_info->id : RegisterID::Invalid), 0) &
              UINT32_MAX;
          raw_value |=
              ((uint64_t)(reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                              (r1_reg_info ? r1_reg_info->id
                                           : RegisterID::Invalid),
                              0) &
                          UINT32_MAX))
              << 32;
          value.GetScalar() = *reinterpret_cast<double *>(&raw_value);
        }
        break;
      }
      case 16: // Half precision returned after a conversion to single precision
      case 32: {
        static_assert(sizeof(float) == sizeof(uint32_t));

        if (IsArmHardFloat(thread)) {
          RegisterValue reg_value;
          const RegisterDescriptor *s0_reg_info =
              reg_ctx->GetSchemaOrEmpty()->FindByName("s0", 0);
          llvm::consumeError(
              reg_ctx
                  ->ReadRegister(
                      (s0_reg_info ? s0_reg_info->id : RegisterID::Invalid))
                  .moveInto(reg_value));
          value.GetScalar() = reg_value.GetAsFloat();
        } else {
          uint32_t raw_value;
          raw_value =
              reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
                  (r0_reg_info ? r0_reg_info->id : RegisterID::Invalid), 0) &
              UINT32_MAX;
          value.GetScalar() = *reinterpret_cast<float *>(&raw_value);
        }
        break;
      }
      }
    } else {
      if (IsArmHardFloat(thread)) {
        is_vfp_candidate = true;
        vfp_byte_size = *byte_size / 2;
        vfp_count = 2;
      } else if (!GetReturnValuePassedInMemory(thread, reg_ctx, *bit_width / 8,
                                               value))
        return return_valobj_sp;
    }
  } else if (compiler_type.IsAggregateType()) {
    if (IsArmHardFloat(thread)) {
      CompilerType base_type;
      const uint32_t homogeneous_count =
          compiler_type.IsHomogeneousAggregate(&base_type);

      if (homogeneous_count > 0 && homogeneous_count <= 4) {
        std::optional<uint64_t> base_byte_size =
            llvm::expectedToOptional(base_type.GetByteSize(&thread));
        if (base_type.IsVectorType()) {
          if (base_byte_size &&
              (*base_byte_size == 8 || *base_byte_size == 16)) {
            is_vfp_candidate = true;
            vfp_byte_size = 8;
            vfp_count = (*base_byte_size == 8 ? homogeneous_count
                                              : homogeneous_count * 2);
          }
        } else if (base_type.IsFloatingPointType()) {
          if (!base_type.IsComplexType()) {
            is_vfp_candidate = true;
            if (base_byte_size)
              vfp_byte_size = *base_byte_size;
            vfp_count = homogeneous_count;
          }
        }
      } else if (homogeneous_count == 0) {
        const uint32_t num_children = compiler_type.GetNumFields();

        if (num_children > 0 && num_children <= 2) {
          uint32_t index = 0;
          for (index = 0; index < num_children; index++) {
            std::string name;
            base_type = compiler_type.GetFieldAtIndex(index, name, nullptr,
                                                      nullptr, nullptr);

            // TODO: is this correct for float vector types?
            if (base_type.GetTypeInfo() & eTypeIsFloat) {
              std::optional<uint64_t> base_byte_size =
                  llvm::expectedToOptional(base_type.GetByteSize(&thread));
              if (base_type.IsComplexType()) {
                if (index != 0 && base_byte_size &&
                    vfp_byte_size != *base_byte_size)
                  break;
                else if (base_byte_size)
                  vfp_byte_size = *base_byte_size;
              } else
                break;
            } else
              break;
          }

          if (index == num_children) {
            is_vfp_candidate = true;
            vfp_byte_size = (vfp_byte_size >> 1);
            vfp_count = (num_children << 1);
          }
        }
      }
    }

    if (*byte_size <= 4) {
      RegisterValue r0_reg_value;
      uint32_t raw_value =
          reg_ctx->RegisterContext::ReadRegisterAsUnsigned(
              (r0_reg_info ? r0_reg_info->id : RegisterID::Invalid), 0) &
          UINT32_MAX;
      value.SetBytes(&raw_value, *byte_size);
    } else if (!is_vfp_candidate) {
      if (!GetReturnValuePassedInMemory(thread, reg_ctx, *byte_size, value))
        return return_valobj_sp;
    }
  } else {
    // not handled yet
    return return_valobj_sp;
  }

  if (is_vfp_candidate) {
    ProcessSP process_sp(thread.GetProcess());
    ByteOrder byte_order = process_sp->GetByteOrder();

    WritableDataBufferSP data_sp(new DataBufferHeap(*byte_size, 0));
    uint32_t data_offset = 0;

    for (uint32_t reg_index = 0; reg_index < vfp_count; reg_index++) {
      uint32_t regnum = 0;

      if (vfp_byte_size == 4)
        regnum = dwarf_regs::s0 + reg_index;
      else if (vfp_byte_size == 8)
        regnum = dwarf_regs::d0 + reg_index;
      else
        break;

      const RegisterDescriptor *reg_info =
          reg_ctx->GetSchemaOrEmpty()->FindByNumber(eRegisterKindDWARF, regnum);
      if (reg_info == nullptr)
        break;

      RegisterValue reg_value;
      if (llvm::errorToBool(reg_ctx
                                ->ReadRegister((reg_info ? reg_info->id
                                                         : RegisterID::Invalid))
                                .moveInto(reg_value)))
        break;

      // Make sure we have enough room in "data_sp"
      if ((data_offset + vfp_byte_size) <= data_sp->GetByteSize()) {
        Status error;
        const size_t bytes_copied = reg_value.GetAsMemoryData(
            reg_info->byte_size, data_sp->GetBytes() + data_offset,
            vfp_byte_size, byte_order, error);
        if (bytes_copied != vfp_byte_size)
          break;

        data_offset += bytes_copied;
      }
    }

    if (data_offset == *byte_size) {
      DataExtractor data;
      data.SetByteOrder(byte_order);
      data.SetAddressByteSize(process_sp->GetAddressByteSize());
      data.SetData(data_sp);

      return ValueObjectConstResult::Create(&thread, compiler_type, "", data);
    } else { // Some error occurred while getting values from registers
      return return_valobj_sp;
    }
  }

  // If we get here, we have a valid Value, so make our ValueObject out of it:

  return_valobj_sp = ValueObjectConstResult::Create(
      thread.GetStackFrameAtIndex(0).get(), value, "");
  return return_valobj_sp;
}

Status ABISysV_arm::SetReturnValueObject(lldb::StackFrameSP &frame_sp,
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
      const RegisterDescriptor *r0_info =
          reg_ctx->GetSchemaOrEmpty()->FindByNumber(eRegisterKindGeneric,
                                                    LLDB_REGNUM_GENERIC_ARG1);
      if (num_bytes <= 4) {
        uint32_t raw_value = data.GetMaxU32(&offset, num_bytes);

        if (!llvm::errorToBool(
                reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
                    (r0_info ? r0_info->id : RegisterID::Invalid), raw_value)))
          set_it_simple = true;
      } else {
        uint32_t raw_value = data.GetMaxU32(&offset, 4);

        if (!llvm::errorToBool(
                reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
                    (r0_info ? r0_info->id : RegisterID::Invalid),
                    raw_value))) {
          const RegisterDescriptor *r1_info =
              reg_ctx->GetSchemaOrEmpty()->FindByNumber(
                  eRegisterKindGeneric, LLDB_REGNUM_GENERIC_ARG2);
          uint32_t raw_value = data.GetMaxU32(&offset, num_bytes - offset);

          if (!llvm::errorToBool(
                  reg_ctx->RegisterContext::WriteRegisterFromUnsigned(
                      (r1_info ? r1_info->id : RegisterID::Invalid),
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

UnwindPlanSP ABISysV_arm::CreateFunctionEntryUnwindPlan() {
  uint32_t lr_reg_num = dwarf_regs::lr;
  uint32_t sp_reg_num = dwarf_regs::sp;
  uint32_t pc_reg_num = dwarf_regs::pc;

  UnwindPlan::Row row;

  // Our Call Frame Address is the stack pointer value
  row.GetCFAValue().SetIsRegisterPlusOffset(sp_reg_num, 0);

  // The previous PC is in the LR, all other registers are the same.
  row.SetRegisterLocationToRegister(pc_reg_num, lr_reg_num, true);
  auto plan_sp = std::make_shared<UnwindPlan>(eRegisterKindDWARF);
  plan_sp->AppendRow(std::move(row));
  plan_sp->SetSourceName("arm at-func-entry default");
  plan_sp->SetSourcedFromCompiler(eLazyBoolNo);
  return plan_sp;
}

UnwindPlanSP ABISysV_arm::CreateDefaultUnwindPlan() {
  // TODO: Handle thumb
  // If we had a Target argument, could at least check
  // target.GetArchitecture().GetTriple().isArmMClass()
  // which is always thumb.
  // To handle thumb properly, we'd need to fetch the current
  // CPSR state at unwind time to tell if the processor is
  // in thumb mode in this stack frame.  There's no way to
  // express something like that in an UnwindPlan today.
  uint32_t fp_reg_num = dwarf_regs::r11;
  uint32_t pc_reg_num = dwarf_regs::pc;

  UnwindPlan::Row row;
  const int32_t ptr_size = 4;

  row.GetCFAValue().SetIsRegisterPlusOffset(fp_reg_num, 2 * ptr_size);
  row.SetUnspecifiedRegistersAreUndefined(true);

  row.SetRegisterLocationToAtCFAPlusOffset(fp_reg_num, ptr_size * -2, true);
  row.SetRegisterLocationToAtCFAPlusOffset(pc_reg_num, ptr_size * -1, true);

  auto plan_sp = std::make_shared<UnwindPlan>(eRegisterKindDWARF);
  plan_sp->AppendRow(std::move(row));
  plan_sp->SetSourceName("arm default unwind plan");
  plan_sp->SetSourcedFromCompiler(eLazyBoolNo);
  plan_sp->SetUnwindPlanValidAtAllInstructions(eLazyBoolNo);
  plan_sp->SetUnwindPlanForSignalTrap(eLazyBoolNo);
  return plan_sp;
}

// cf. "ARMv6 Function Calling Conventions"

// ARMv7 on GNU/Linux general purpose reg rules:
//    r0-r3 not preserved  (used for argument passing)
//    r4-r11 preserved (v1-v8)
//    r12   not presrved
//    r13   preserved (stack pointer)
//    r14   preserved (link register)
//    r15   preserved (pc)
//    cpsr  not preserved (different rules for different bits)

// ARMv7 VFP register rules:
//    d0-d7   not preserved   (aka s0-s15, q0-q3)
//    d8-d15  preserved       (aka s16-s31, q4-q7)
//    d16-d31 not preserved   (aka q8-q15)

bool ABISysV_arm::RegisterIsVolatile(const RegisterDescriptor *reg_info) {
  if (reg_info) {
    // Volatile registers are: r0, r1, r2, r3, r9, r12, r13 (aka sp)
    const char *name = reg_info->name.c_str();
    if (name[0] == 'r') {
      switch (name[1]) {
      case '0':
        return name[2] == '\0'; // r0
      case '1':
        switch (name[2]) {
        case '\0':
          return true; // r1
        case '2':
          return name[3] == '\0'; // r12
        default:
          break;
        }
        break;

      case '2':
        return name[2] == '\0'; // r2
      case '3':
        return name[2] == '\0'; // r3
      default:
        break;
      }
    } else if (name[0] == 'd') {
      switch (name[1]) {
      case '0':
        return name[2] == '\0'; // d0 is volatile

      case '1':
        switch (name[2]) {
        case '\0':
          return true; // d1 is volatile
        case '6':
        case '7':
        case '8':
        case '9':
          return name[3] == '\0'; // d16 - d19 are volatile
        default:
          break;
        }
        break;

      case '2':
        switch (name[2]) {
        case '\0':
          return true; // d2 is volatile
        case '0':
        case '1':
        case '2':
        case '3':
        case '4':
        case '5':
        case '6':
        case '7':
        case '8':
        case '9':
          return name[3] == '\0'; // d20 - d29 are volatile
        default:
          break;
        }
        break;

      case '3':
        switch (name[2]) {
        case '\0':
          return true; // d3 is volatile
        case '0':
        case '1':
          return name[3] == '\0'; // d30 - d31 are volatile
        default:
          break;
        }
        break;
      case '4':
      case '5':
      case '6':
      case '7':
        return name[2] == '\0'; // d4 - d7 are volatile

      default:
        break;
      }
    } else if (name[0] == 's') {
      switch (name[1]) {
      case '0':
        return name[2] == '\0'; // s0 is volatile

      case '1':
        switch (name[2]) {
        case '\0':
          return true; // s1 is volatile
        case '0':
        case '1':
        case '2':
        case '3':
        case '4':
        case '5':
          return name[3] == '\0'; // s10 - s15 are volatile
        default:
          break;
        }
        break;

      case '2':
      case '3':
      case '4':
      case '5':
      case '6':
      case '7':
      case '8':
      case '9':
        return name[2] == '\0'; // s2 - s9 are volatile

      default:
        break;
      }
    } else if (name[0] == 'q') {
      switch (name[1]) {
      case '1':
        switch (name[2]) {
        case '\0':
          return true; // q1 is volatile
        case '0':
        case '1':
        case '2':
        case '3':
        case '4':
        case '5':
          return true; // q10-q15 are volatile
        default:
          return false;
        }
        break;

      case '0':
      case '2':
      case '3':
        return name[2] == '\0'; // q0-q3 are volatile
      case '8':
      case '9':
        return name[2] == '\0'; // q8-q9 are volatile
      default:
        break;
      }
    } else if (name[0] == 's' && name[1] == 'p' && name[2] == '\0')
      return true;
  }
  return false;
}

void ABISysV_arm::Initialize() {
  PluginManager::RegisterPlugin(GetPluginNameStatic(),
                                "SysV ABI for arm targets", CreateInstance);
}

void ABISysV_arm::Terminate() {
  PluginManager::UnregisterPlugin(CreateInstance);
}
