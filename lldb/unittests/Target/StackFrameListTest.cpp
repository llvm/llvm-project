//===-- StackFrameListTest.cpp --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Target/StackFrameList.h"
#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "Plugins/Platform/Linux/PlatformLinux.h"
#include "Plugins/Process/Utility/HistoryThread.h"
#include "Plugins/Process/Utility/RegisterContextDummy.h"
#include "Plugins/Process/Utility/RegisterContextHistory.h"
#include "Plugins/ScriptInterpreter/None/ScriptInterpreterNone.h"
#include "Plugins/SymbolFile/DWARF/SymbolFileDWARF.h"
#include "Plugins/TypeSystem/Clang/TypeSystemClang.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Target/Process.h"
#include "lldb/Utility/ArchSpec.h"
#include "gtest/gtest.h"
#include <mutex>

using namespace lldb;
using namespace lldb_private;

namespace {

class DummyProcess : public Process {
public:
  DummyProcess(TargetSP target_sp, ListenerSP listener_sp)
      : Process(target_sp, listener_sp) {}
  bool CanDebug(TargetSP, bool) override { return true; }
  Status DoDestroy() override { return {}; }
  void RefreshStateAfterStop() override {}
  size_t DoReadMemory(const ProcessAddress &, void *, size_t,
                      Status &) override {
    return 0;
  }
  bool DoUpdateThreadList(ThreadList &, ThreadList &) override { return false; }
  llvm::StringRef GetPluginName() override { return "Dummy"; }
};

class TestStackFrameList : public StackFrameList {
public:
  using StackFrameList::StackFrameList;

  void AddFrame(StackFrameSP frame_sp) {
    SetFrameAtIndex(frame_sp->GetFrameIndex(), frame_sp);
  }

  void FinishFrames() {
    llvm::sys::ScopedWriter guard(m_list_mutex);
    SetAllFramesFetched();
  }
};

class StackFrameListTest : public ::testing::Test {
  SubsystemRAII<FileSystem, HostInfo, TypeSystemClang, ObjectFileELF,
                plugin::dwarf::SymbolFileDWARF, platform_linux::PlatformLinux,
                ScriptInterpreterNone>
      subsystems;

public:
  void SetUp() override {
    std::call_once(TestUtilities::g_debugger_initialize_flag,
                   []() { Debugger::Initialize(nullptr); });
    ArchSpec arch("x86_64-pc-linux");
    PlatformSP platform_sp =
        platform_linux::PlatformLinux::CreateInstance(true, &arch);
    ASSERT_TRUE(platform_sp);
    Platform::SetHostPlatform(platform_sp);

    DebuggerSP debugger_sp = Debugger::CreateInstance();
    ASSERT_TRUE(debugger_sp);
    PlatformSP target_platform_sp;
    ASSERT_TRUE(debugger_sp->GetTargetList()
                    .CreateTarget(*debugger_sp, "", arch, eLoadDependentsNo,
                                  target_platform_sp, m_target_sp)
                    .Success());
    ASSERT_TRUE(m_target_sp);

    llvm::Expected<TestFile> file =
        TestFile::fromYamlFile("inlined-function.yaml");
    ASSERT_THAT_EXPECTED(file, llvm::Succeeded());
    m_file.emplace(std::move(*file));
    ModuleSP module_sp = std::make_shared<Module>(m_file->moduleSpec());
    ASSERT_TRUE(module_sp);
    m_target_sp->GetImages().Append(module_sp);
    bool changed = false;
    ASSERT_TRUE(module_sp->SetLoadAddress(*m_target_sp, 0,
                                          /*value_is_offset=*/true, changed));
  }

protected:
  std::optional<TestFile> m_file;
  TargetSP m_target_sp;
};

lldb::addr_t GetCFA(StackFrameList &frames, uint32_t idx) {
  return frames.GetFrameAtIndex(idx)
      ->GetStackID()
      .GetCallFrameAddressWithoutMetadata();
}

void ExpectFramesFoundByStackID(StackFrameList &frames) {
  for (uint32_t i = 0; i < frames.GetNumFrames(); ++i) {
    StackFrameSP frame_sp = frames.GetFrameAtIndex(i);
    ASSERT_TRUE(frame_sp);
    EXPECT_EQ(frames.GetFrameWithStackID(frame_sp->GetStackID()), frame_sp)
        << "frame " << i;
  }
}

// Frames synthesized for an inlined scope share the concrete frame's PC, they
// should also share its "behaves like frame zero" behavior.
TEST_F(StackFrameListTest, InlineFramesInheritZerothFrameSymbolication) {
  // outer() inlines inner() starting at this offset into .text; see the
  // generation recipe in Inputs/inlined-function.yaml.
  const addr_t pc = 0xd;

  ListenerSP listener_sp(Listener::MakeListener("dummy"));
  ProcessSP process_sp =
      std::make_shared<DummyProcess>(m_target_sp, listener_sp);
  ASSERT_TRUE(process_sp);
  // HistoryPCType::Returns makes frame zero behave like the zeroth frame.
  ThreadSP thread_sp = std::make_shared<HistoryThread>(
      *process_sp, /*tid=*/0x1234, std::vector<addr_t>{pc});

  // An inline chain requires more than the concrete frame.
  ASSERT_GT(thread_sp->GetStackFrameCount(), 1u)
      << "no inline frames synthesized at pc " << pc;

  // The YAML object file creates a backtrace like this:
  //   frame #0: 0x000000000000000d inner() at inl.cpp:2:13 [inlined]
  //   frame #1: 0x000000000000000d outer() at inl.cpp:6:27

  for (uint32_t i = 0; i < thread_sp->GetStackFrameCount(); ++i) {
    StackFrameSP frame_sp = thread_sp->GetStackFrameAtIndex(i);
    ASSERT_TRUE(frame_sp);
    if (frame_sp->GetFrameCodeAddress().GetFileAddress() != pc)
      continue;
    EXPECT_EQ(frame_sp->GetFrameCodeAddressForSymbolication().GetFileAddress(),
              frame_sp->GetFrameCodeAddress().GetFileAddress())
        << "frame " << i << " symbolicates at an adjusted address";
  }
}

// A concrete frame and the frames inlined into it share a concrete frame
// index, so a frame's index is not its concrete frame index once there is an
// inlined frame below it.
TEST_F(StackFrameListTest, GetFrameWithConcreteFrameIndex) {
  // The first PC is in inner(), which is inlined into outer(). The second is
  // in outer()'s own code; see the generation recipe in
  // Inputs/inlined-function.yaml.
  const addr_t inlined_pc = 0xd;
  const addr_t caller_pc = 0x1d;

  ListenerSP listener_sp(Listener::MakeListener("dummy"));
  ProcessSP process_sp =
      std::make_shared<DummyProcess>(m_target_sp, listener_sp);
  ASSERT_TRUE(process_sp);
  ThreadSP thread_sp = std::make_shared<HistoryThread>(
      *process_sp, /*tid=*/0x1234, std::vector<addr_t>{inlined_pc, caller_pc});

  // The YAML object file creates a backtrace like this:
  //   frame #0: 0x000000000000000d inner() at inl.cpp:2:13 [inlined]
  //   frame #1: 0x000000000000000d outer() at inl.cpp:6:27
  //   frame #2: 0x000000000000001d outer() at inl.cpp:6:36
  ASSERT_EQ(thread_sp->GetStackFrameCount(), 3u);
  const uint32_t concrete_frame_indexes[] = {0, 0, 1};
  for (uint32_t i = 0; i < 3; ++i) {
    StackFrameSP frame_sp = thread_sp->GetStackFrameAtIndex(i);
    ASSERT_TRUE(frame_sp);
    ASSERT_EQ(frame_sp->GetConcreteFrameIndex(), concrete_frame_indexes[i])
        << "frame " << i;
  }

  // The first frame with the concrete frame index, which is the innermost
  // inlined one.
  StackFrameSP frame_sp = thread_sp->GetFrameWithConcreteFrameIndex(0);
  ASSERT_TRUE(frame_sp);
  EXPECT_EQ(frame_sp->GetFrameIndex(), 0u);

  frame_sp = thread_sp->GetFrameWithConcreteFrameIndex(1);
  ASSERT_TRUE(frame_sp);
  EXPECT_EQ(frame_sp->GetFrameIndex(), 2u);
  EXPECT_EQ(frame_sp->GetConcreteFrameIndex(), 1u);

  EXPECT_FALSE(thread_sp->GetFrameWithConcreteFrameIndex(2));

  // On a thread with no frames fetched yet, the lookup has to fetch the frames
  // it searches.
  ThreadSP unfetched_thread_sp = std::make_shared<HistoryThread>(
      *process_sp, /*tid=*/0x1235, std::vector<addr_t>{inlined_pc, caller_pc});
  frame_sp = unfetched_thread_sp->GetFrameWithConcreteFrameIndex(1);
  ASSERT_TRUE(frame_sp);
  EXPECT_EQ(frame_sp->GetFrameIndex(), 2u);

  // Frames 0 and 1 differ only in their scope.
  StackFrameList &frames = *thread_sp->GetStackFrameList();
  ASSERT_EQ(GetCFA(frames, 0), GetCFA(frames, 1));
  ExpectFramesFoundByStackID(frames);
}

// Artificial tail-call frames share the concrete frame index of the next
// unwound frame and come before it, so they should be skipped. Synthetic
// frames can be artificial too, but they own their concrete frame index and
// should still match.
TEST_F(StackFrameListTest,
       GetFrameWithConcreteFrameIndexSkipsArtificialFrames) {
  ListenerSP listener_sp(Listener::MakeListener("dummy"));
  ProcessSP process_sp =
      std::make_shared<DummyProcess>(m_target_sp, listener_sp);
  ASSERT_TRUE(process_sp);
  ThreadSP thread_sp = std::make_shared<HistoryThread>(
      *process_sp, /*tid=*/0x1234, std::vector<addr_t>{});

  auto make_frame = [&](uint32_t frame_idx, uint32_t concrete_idx,
                        StackFrame::Kind kind, bool artificial) {
    return std::make_shared<StackFrame>(
        thread_sp, frame_idx, concrete_idx, /*cfa=*/0x1000,
        /*cfa_is_valid=*/!artificial, /*pc=*/0x100 + frame_idx * 0x10, kind,
        artificial, /*behaves_like_zeroth_frame=*/frame_idx == 0,
        /*sc_ptr=*/nullptr);
  };

  auto frame_list_sp = std::make_shared<TestStackFrameList>(
      *thread_sp, nullptr, /*show_inline_frames=*/true);
  frame_list_sp->AddFrame(
      make_frame(0, 0, StackFrame::Kind::Regular, /*artificial=*/false));
  frame_list_sp->AddFrame(
      make_frame(1, 1, StackFrame::Kind::Regular, /*artificial=*/true));
  frame_list_sp->AddFrame(
      make_frame(2, 1, StackFrame::Kind::Regular, /*artificial=*/false));
  frame_list_sp->AddFrame(
      make_frame(3, 2, StackFrame::Kind::Synthetic, /*artificial=*/true));
  frame_list_sp->FinishFrames();

  StackFrameSP frame_sp = frame_list_sp->GetFrameWithConcreteFrameIndex(1);
  ASSERT_TRUE(frame_sp);
  EXPECT_EQ(frame_sp->GetFrameIndex(), 2u);
  EXPECT_FALSE(frame_sp->IsArtificial());

  frame_sp = frame_list_sp->GetFrameWithConcreteFrameIndex(2);
  ASSERT_TRUE(frame_sp);
  EXPECT_EQ(frame_sp->GetFrameIndex(), 3u);
  EXPECT_TRUE(frame_sp->IsSynthetic());
  EXPECT_TRUE(frame_sp->IsArtificial());

  EXPECT_FALSE(frame_list_sp->GetFrameWithConcreteFrameIndex(3));

  // All frames share a call frame address.
  ExpectFramesFoundByStackID(*frame_list_sp);
}

TEST_F(StackFrameListTest, StackFrameCollection) {
  ListenerSP listener_sp(Listener::MakeListener("dummy"));
  ProcessSP process_sp =
      std::make_shared<DummyProcess>(m_target_sp, listener_sp);
  ASSERT_TRUE(process_sp);
  ThreadSP thread_sp = std::make_shared<HistoryThread>(
      *process_sp, /*tid=*/0x1234, std::vector<addr_t>{0});

  // The PCs are outside of all modules, so StackIDs with equal call frame
  // addresses differ in their PCs.
  auto make_frame = [&](addr_t cfa, addr_t pc) {
    return std::make_shared<StackFrame>(
        thread_sp, /*frame_idx=*/0, /*unwind_frame_index=*/0, cfa,
        /*cfa_is_valid=*/true, pc, StackFrame::Kind::Regular,
        /*artificial=*/false, /*behaves_like_zeroth_frame=*/false,
        /*sc_ptr=*/nullptr);
  };
  StackFrameSP a = make_frame(0x100, 0x100000);
  StackFrameSP b = make_frame(0x100, 0x100004);
  StackFrameSP c = make_frame(0x200, 0x100008);
  StackFrameSP a_copy = make_frame(0x100, 0x100000);
  StackFrameSP absent = make_frame(0x300, 0x10000c);

  StackFrameCollection frames;
  for (const StackFrameSP &frame_sp : {a, b, c, a_copy})
    frames.push_back(frame_sp);
  EXPECT_EQ(frames.Find(a->GetStackID()), a);
  EXPECT_EQ(frames.Find(b->GetStackID()), b);
  EXPECT_EQ(frames.Find(c->GetStackID()), c);
  EXPECT_FALSE(frames.Find(absent->GetStackID()));

  frames.Replace(0, absent);
  EXPECT_EQ(frames.Find(absent->GetStackID()), absent);
  EXPECT_EQ(frames.Find(a->GetStackID()), a_copy);

  frames.Replace(0, a);
  EXPECT_EQ(frames.Find(a->GetStackID()), a);

  frames.resize(2);
  EXPECT_EQ(frames.Find(b->GetStackID()), b);
  EXPECT_FALSE(frames.Find(c->GetStackID()));

  frames.resize(3);
  EXPECT_FALSE(frames[2]);
  frames.Replace(2, c);
  EXPECT_EQ(frames.Find(c->GetStackID()), c);

  frames.clear();
  EXPECT_TRUE(frames.empty());
  EXPECT_FALSE(frames.Find(b->GetStackID()));
}
} // namespace

TEST_F(StackFrameListTest, SyntheticPCContextsOwnLogicalDescriptions) {
  auto process = std::make_shared<DummyProcess>(
      m_target_sp, Listener::MakeListener("synthetic-registers"));
  auto thread = std::make_shared<HistoryThread>(
      *process, 0x1234, std::vector<addr_t>{0x12345678});
  RegisterContextHistory history(*thread, 0, 8, 0x12345678);
  auto description = history.GetSchema();
  ASSERT_TRUE(description);
  const auto *pc =
      description->FindByNumber(eRegisterKindGeneric, LLDB_REGNUM_GENERIC_PC);
  ASSERT_NE(pc, nullptr);
  EXPECT_EQ(pc->name, "pc");
  EXPECT_EQ(pc->byte_size, 8u);
  ASSERT_EQ(description->GetGroups().size(), 1u);
  EXPECT_EQ(description->GetGroups()[0].registers,
            (std::vector<RegisterID>{pc->id}));
  EXPECT_EQ(history.GetBufferSize(RegisterBufferID{0}), 0u);
  EXPECT_EQ(history.GetSchema()->GetRegisters().size(), 1u);
  EXPECT_EQ(history.GetSchema()->GetRegisterAtIndex(1), nullptr);
  RegisterValue value;
  ASSERT_TRUE(!llvm::errorToBool(
      history
          .ReadRegister((history.GetSchema()->GetRegisterAtIndex(0)
                             ? (history.GetSchema()->GetRegisterAtIndex(0))->id
                             : RegisterID::Invalid))
          .moveInto(value)));
  EXPECT_EQ(value.GetAsUInt64(), 0x12345678u);

  RegisterContextDummy dummy(*thread, 0, 4);
  ASSERT_TRUE(dummy.GetSchema());
  EXPECT_EQ(dummy.GetSchema()->Find("pc")->byte_size, 4u);
  EXPECT_EQ(dummy.GetBufferSize(RegisterBufferID{0}), 0u);
  ASSERT_TRUE(!llvm::errorToBool(
      dummy
          .ReadRegister((dummy.GetSchema()->GetRegisterAtIndex(0)
                             ? (dummy.GetSchema()->GetRegisterAtIndex(0))->id
                             : RegisterID::Invalid))
          .moveInto(value)));
  EXPECT_EQ(value.GetAsUInt32(), UINT32_MAX);
}
