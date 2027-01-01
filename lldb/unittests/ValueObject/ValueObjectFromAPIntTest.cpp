//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Platform/Linux/PlatformLinux.h"
#include "Plugins/ScriptInterpreter/None/ScriptInterpreterNone.h"
#include "Plugins/TypeSystem/Clang/TypeSystemClang.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/Symbol/ClangTestUtils.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/ExecutionContext.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/ValueObject/ValueObject.h"
#include "llvm/ADT/APInt.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::clang_utils;

namespace {
class ValueObjectFromAPIntTest : public ::testing::TestWithParam<const char *> {
  SubsystemRAII<FileSystem, HostInfo, platform_linux::PlatformLinux,
                ScriptInterpreterNone>
      m_subsystems;
};
} // namespace

// The value has to be the same whether or not the target has the byte order of
// the host.
TEST_P(ValueObjectFromAPIntTest, Value) {
  ArchSpec arch(GetParam());
  Platform::SetHostPlatform(
      platform_linux::PlatformLinux::CreateInstance(true, &arch));
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);
  PlatformSP platform_sp;
  TargetSP target_sp;
  debugger_sp->GetTargetList().CreateTarget(
      *debugger_sp, "", arch, eLoadDependentsNo, platform_sp, target_sp);
  ASSERT_TRUE(target_sp);
  ExecutionContext exe_ctx(target_sp, /*get_process=*/false);
  ASSERT_EQ(exe_ctx.GetByteOrder(), arch.GetByteOrder());

  TypeSystemClangHolder holder("test");
  auto get_value = [&](const llvm::APInt &v, BasicType type) {
    return ValueObject::CreateValueObjectFromAPInt(
               exe_ctx, v, holder.GetAST()->GetBasicType(type), "v")
        ->GetValueAsUnsigned(0);
  };

  llvm::APInt v(32, 0x11223344);
  EXPECT_EQ(get_value(v, eBasicTypeUnsignedChar), 0x44u);
  EXPECT_EQ(get_value(v, eBasicTypeUnsignedShort), 0x3344u);
  EXPECT_EQ(get_value(v, eBasicTypeUnsignedInt), 0x11223344u);
  EXPECT_EQ(get_value(v, eBasicTypeUnsignedLongLong), 0x11223344u);
}

INSTANTIATE_TEST_SUITE_P(ByteOrders, ValueObjectFromAPIntTest,
                         ::testing::Values("x86_64-pc-linux",
                                           "mips64-unknown-linux"));
