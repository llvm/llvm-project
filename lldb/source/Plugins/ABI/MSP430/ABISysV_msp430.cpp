//===-- ABISysV_msp430.cpp --------------------------------------*- C++ -*-===//
//
//                     The LLVM Compiler Infrastructure
//
// This file is distributed under the University of Illinois Open Source
// License. See LICENSE.TXT for details.
//
//===----------------------------------------------------------------------===//

#include "ABISysV_msp430.h"

#include "lldb/Core/Module.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Value.h"
#include "lldb/Symbol/UnwindPlan.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/ThreadRegisterContext.h"
#include "lldb/Target/StackFrame.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/Thread.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/Log.h"
#include "lldb/Register/MSP430/DWARF.h"
#include "lldb/Register/MSP430/Schema.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/ValueObject/ValueObjectConstResult.h"
#include "lldb/ValueObject/ValueObjectMemory.h"
#include "lldb/ValueObject/ValueObjectRegister.h"

#include "llvm/IR/DerivedTypes.h"
#include "llvm/TargetParser/Triple.h"

using namespace lldb;
using namespace lldb_private;

LLDB_PLUGIN_DEFINE_ADV(ABISysV_msp430, ABIMSP430)

namespace dwarf = lldb_private::registers::msp430::dwarf;

void ABISysV_msp430::AugmentRegisterInfo(std::vector<ParsedRegister> &regs) {
  static const auto schema = llvm::cantFail(registers::msp430::CreateSchema());
  AugmentRegisterInfoFromSchema(regs, *schema);
}

size_t ABISysV_msp430::GetRedZoneSize() const { return 0; }

//------------------------------------------------------------------
// Static Functions
//------------------------------------------------------------------

ABISP
ABISysV_msp430::CreateInstance(lldb::ProcessSP process_sp,
                               const ArchSpec &arch) {
  if (arch.GetTriple().getArch() == llvm::Triple::msp430) {
    return ABISP(
        new ABISysV_msp430(std::move(process_sp), MakeMCRegisterInfo(arch)));
  }
  return ABISP();
}

bool ABISysV_msp430::PrepareTrivialCall(Thread &thread, lldb::addr_t sp,
                                        lldb::addr_t pc, lldb::addr_t ra,
                                        llvm::ArrayRef<addr_t> args) const {
  // we don't use the traditional trivial call specialized for jit
  return false;
}

bool ABISysV_msp430::GetArgumentValues(Thread &thread,
                                       ValueList &values) const {
  return false;
}

Status ABISysV_msp430::SetReturnValueObject(lldb::StackFrameSP &frame_sp,
                                            lldb::ValueObjectSP &new_value_sp) {
  return Status();
}

ValueObjectSP ABISysV_msp430::GetReturnValueObjectSimple(
    Thread &thread, CompilerType &return_compiler_type) const {
  ValueObjectSP return_valobj_sp;
  return return_valobj_sp;
}

ValueObjectSP ABISysV_msp430::GetReturnValueObjectImpl(
    Thread &thread, CompilerType &return_compiler_type) const {
  ValueObjectSP return_valobj_sp;
  return return_valobj_sp;
}

// called when we are on the first instruction of a new function
UnwindPlanSP ABISysV_msp430::CreateFunctionEntryUnwindPlan() {
  uint32_t sp_reg_num = dwarf::sp;
  uint32_t pc_reg_num = dwarf::pc;

  UnwindPlan::Row row;
  row.GetCFAValue().SetIsRegisterPlusOffset(sp_reg_num, 2);
  row.SetRegisterLocationToAtCFAPlusOffset(pc_reg_num, -2, true);
  row.SetRegisterLocationToIsCFAPlusOffset(sp_reg_num, 0, true);

  auto plan_sp = std::make_shared<UnwindPlan>(eRegisterKindDWARF);
  plan_sp->AppendRow(std::move(row));
  plan_sp->SetSourceName("msp430 at-func-entry default");
  plan_sp->SetSourcedFromCompiler(eLazyBoolNo);
  return plan_sp;
}

UnwindPlanSP ABISysV_msp430::CreateDefaultUnwindPlan() {
  uint32_t fp_reg_num = dwarf::fp;
  uint32_t sp_reg_num = dwarf::sp;
  uint32_t pc_reg_num = dwarf::pc;

  UnwindPlan::Row row;
  row.GetCFAValue().SetIsRegisterPlusOffset(sp_reg_num, 2);
  row.SetRegisterLocationToAtCFAPlusOffset(pc_reg_num, -2, true);
  row.SetRegisterLocationToIsCFAPlusOffset(sp_reg_num, 0, true);
  row.SetRegisterLocationToUnspecified(fp_reg_num, true);
  row.SetUnspecifiedRegistersAreUndefined(true);

  auto plan_sp = std::make_shared<UnwindPlan>(eRegisterKindDWARF);
  plan_sp->AppendRow(std::move(row));
  plan_sp->SetSourceName("msp430 default unwind plan");
  plan_sp->SetSourcedFromCompiler(eLazyBoolNo);
  plan_sp->SetUnwindPlanValidAtAllInstructions(eLazyBoolNo);
  return plan_sp;
}

bool ABISysV_msp430::RegisterIsVolatile(const RegisterDescriptor *reg_info) {
  return !RegisterIsCalleeSaved(reg_info);
}

bool ABISysV_msp430::RegisterIsCalleeSaved(const RegisterDescriptor *reg_info) {
  uint32_t reg = reg_info->numbers[eRegisterKindDWARF];

  bool save = (reg >= 4) && (reg <= 10);
  return save;
}

void ABISysV_msp430::Initialize(void) {
  PluginManager::RegisterPlugin(
      GetPluginNameStatic(), "System V ABI for msp430 targets", CreateInstance);
}

void ABISysV_msp430::Terminate(void) {
  PluginManager::UnregisterPlugin(CreateInstance);
}
