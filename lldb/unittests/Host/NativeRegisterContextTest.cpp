//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Host/common/NativeRegisterContext.h"
#include "TestingSupport/Host/NativeProcessTestUtils.h"
#include "lldb/Host/common/NativeThreadProtocol.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;
using namespace llvm;

namespace {
class ModelThread : public NativeThreadProtocol {
public:
  ModelThread(NativeProcessProtocol &process)
      : NativeThreadProtocol(process, 1) {}
  std::string GetName() override { return "model-thread"; }
  StateType GetState() override { return eStateStopped; }
  NativeRegisterContext &GetRegisterContext() override { return *context; }
  bool GetStopReason(ThreadStopInfo &, std::string &) override { return false; }
  Status SetWatchpoint(addr_t, size_t, uint32_t, bool) override { return {}; }
  Status RemoveWatchpoint(addr_t) override { return {}; }
  Status SetHardwareBreakpoint(addr_t, size_t) override { return {}; }
  Status RemoveHardwareBreakpoint(addr_t) override { return {}; }
  NativeRegisterContext *context = nullptr;
};

RegisterLayout MakeModel(ByteOrder order, uint32_t size = 8) {
  RegisterDescriptor parent;
  parent.id = RegisterID{90};
  parent.name = "rsp";
  parent.byte_size = size;
  parent.numbers[eRegisterKindGeneric] = LLDB_REGNUM_GENERIC_SP;
  parent.numbers[eRegisterKindLLDB] = 500;
  parent.numbers[eRegisterKindDWARF] = 10;
  auto alias = parent;
  alias.id = RegisterID{7};
  alias.name = "sp";
  alias.byte_size = 4;
  alias.numbers[eRegisterKindGeneric] = LLDB_INVALID_REGNUM;
  alias.numbers[eRegisterKindLLDB] = 42;
  alias.numbers[eRegisterKindDWARF] = 11;
  alias.value_registers = {RegisterID{90}};
  alias.value_byte_offset = 1;
  auto description =
      std::make_shared<RegisterSchema>(cantFail(RegisterSchema::Build(
          {alias, parent},
          {{"General", "gpr", {RegisterID{90}, RegisterID{7}}}})));
  RegisterLayoutBuilder layout_builder(description, order);
  layout_builder.AddBuffer(RegisterBufferID{3}, size);
  auto location = RegisterLocation::InBuffer(RegisterBufferID{3}, 0, size);
  layout_builder.AddLocation(RegisterID{90}, location);
  location = RegisterLocation::InBuffer(
      RegisterBufferID{3}, order == eByteOrderLittle ? 1u : size - 5u, 4);
  layout_builder.AddLocation(RegisterID{7}, location);
  auto layout = llvm::cantFail(std::move(layout_builder).Build());
  return layout;
}

class ModelContext : public NativeRegisterContext {
public:
  ModelContext(ModelThread &thread, const ArchSpec &arch, RegisterLayout layout)
      : NativeRegisterContext(thread, arch, std::move(layout)), bytes(8, 0xaa) {
    thread.context = this;
  }
  Expected<RegisterValue> ReadRegister(RegisterID id) override {
    return ReadMappedRegister(id, {{RegisterBufferID{3}, bytes}});
  }
  Error WriteRegister(RegisterID id, const RegisterValue &value) override {
    return WriteMappedRegister(id, value, {{RegisterBufferID{3}, bytes}});
  }
  Status ReadAllRegisterValues(WritableDataBufferSP &) override { return {}; }
  Status WriteAllRegisterValues(const DataBufferSP &) override { return {}; }
  std::vector<uint8_t> bytes;
};
} // namespace

TEST(NativeRegisterContextTest, UsesDescriptionNumbersGroupsAndBankValues) {
  NiceMock<MockDelegate> delegate;
  ArchSpec arch("x86_64-unknown-linux");
  MockProcess<NativeProcessProtocol> process(delegate, arch);
  ModelThread thread(process);
  ModelContext context(thread, arch, MakeModel(eByteOrderLittle));
  EXPECT_EQ(context.GetSchema()->GetRegisters().size(), 2u);
  EXPECT_EQ(context.GetSchema()->FindIDByNumber(kNumRegisterKinds, 0),
            RegisterID::Invalid);
  EXPECT_EQ(context.GetSchema()->FindIDByNumber(eRegisterKindDWARF, 10),
            RegisterID{90u});
  EXPECT_EQ(context.GetSchema()->FindIDByNumber(eRegisterKindLLDB, 42),
            RegisterID{7u});
  EXPECT_STREQ(context.GetSchema()->FindByName("sp")->name.c_str(), "rsp");
  EXPECT_EQ(context.GetSchema()->GetGroupAtIndex(0)->registers[0],
            RegisterID{90u});
  EXPECT_EQ(context.GetRegisterValueOffset(RegisterID{7}), 1u);
  auto value = context.ReadRegister(RegisterID{7});
  ASSERT_THAT_EXPECTED(value, Succeeded());
  EXPECT_EQ(value->GetAsUInt32(), 0xaaaaaaaau);
  ASSERT_THAT_ERROR(
      context.WriteRegister(RegisterID{7}, RegisterValue(uint32_t(0x12345678))),
      Succeeded());
  EXPECT_EQ(context.bytes, (std::vector<uint8_t>{0xaa, 0x78, 0x56, 0x34, 0x12,
                                                 0xaa, 0xaa, 0xaa}));
}

TEST(NativeRegisterContextTest, RetainsOldGenerationAndUsesTargetAliasOffset) {
  NiceMock<MockDelegate> delegate;
  ArchSpec arch("powerpc64-unknown-freebsd");
  MockProcess<NativeProcessProtocol> process(delegate, arch);
  ModelThread thread(process);
  ModelContext context(thread, arch, MakeModel(eByteOrderBig));
  auto old = context.GetSchema();
  EXPECT_EQ(context.GetRegisterValueOffset(RegisterID{7}), 3u);
  context.SetRegisterLayout(MakeModel(eByteOrderBig, 16));
  EXPECT_EQ(old->Find(RegisterID{90})->byte_size, 8u);
  EXPECT_EQ(context.GetSchema()->Find(RegisterID{90})->byte_size, 16u);
  EXPECT_EQ(context.GetRegisterValueOffset(RegisterID{7}), 11u);
  EXPECT_EQ(context.GetBufferSize(RegisterBufferID{3}), 16u);
}

TEST(NativeRegisterContextTest, ValueAccessUsesIDsAndPropagatesErrors) {
  NiceMock<MockDelegate> delegate;
  ArchSpec arch("x86_64-unknown-linux");
  MockProcess<NativeProcessProtocol> process(delegate, arch);
  ModelThread thread(process);
  ModelContext context(thread, arch, MakeModel(eByteOrderLittle));

  // Neither a presentation index nor an external number is a logical ID.
  EXPECT_THAT_EXPECTED(context.ReadRegister(RegisterID{0}), Failed());
  EXPECT_THAT_EXPECTED(context.ReadRegister(RegisterID{42}), Failed());
  EXPECT_THAT_ERROR(
      context.RegisterContext::WriteRegisterFromUnsigned(RegisterID{500}, 1),
      Failed());
  EXPECT_EQ(
      context.RegisterContext::ReadRegisterAsUnsigned(RegisterID{500}, 123),
      123u);
  EXPECT_EQ(context.GetSP(), 0xaaaaaaaaaaaaaaaaULL);
  EXPECT_EQ(context.GetExpeditedRegisters(ExpeditedRegs::Minimal),
            (std::vector<RegisterID>{RegisterID{90}}));
  EXPECT_EQ(context.GetExpeditedRegisters(ExpeditedRegs::Full),
            (std::vector<RegisterID>{RegisterID{90}, RegisterID{7}}));

  ASSERT_THAT_ERROR(context.SetSP(0x12345678).ToError(), Succeeded());
  EXPECT_EQ(context.GetSP(), 0x12345678u);
  EXPECT_EQ(context.RegisterContext::ReadRegisterAsUnsigned(RegisterID{90}, 0),
            0x12345678u);

  context.bytes.resize(2);
  EXPECT_THAT_EXPECTED(context.ReadRegister(RegisterID{90}), Failed());
  EXPECT_THAT_ERROR(
      context.WriteRegister(RegisterID{90}, RegisterValue(uint64_t(0))),
      Failed());
}
