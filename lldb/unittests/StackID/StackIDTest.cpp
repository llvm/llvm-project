
#include "lldb/Target/StackID.h"
#include "Plugins/LanguageRuntime/Swift/SwiftLanguageRuntime.h"
#include "Plugins/ObjectFile/wasm/WasmAddress.h"
#include "Plugins/Platform/MacOSX/PlatformMacOSX.h"
#include "Plugins/Platform/MacOSX/PlatformRemoteMacOSX.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/MemoryRegionInfo.h"
#include "lldb/Target/Process.h"
#include "gtest/gtest.h"

using namespace lldb_private;
using namespace lldb;

static std::once_flag initialize_flag;

// Initialize the bare minimum to enable defining a mock Process class.
class StackIDTest : public ::testing::Test {
public:
  void SetUp() override {
    std::call_once(initialize_flag, []() {
      HostInfo::Initialize();
      PlatformMacOSX::Initialize();
      FileSystem::Initialize();
    });
    ArchSpec arch("x86_64-apple-macosx-");
    Platform::SetHostPlatform(
        PlatformRemoteMacOSX::CreateInstance(true, &arch));
    m_debugger_sp = Debugger::CreateInstance();
    m_debugger_sp->GetTargetList().CreateTarget(*m_debugger_sp, "", arch,
                                                eLoadDependentsNo,
                                                m_platform_sp, m_target_sp);
    ASSERT_TRUE(m_target_sp);
    ASSERT_TRUE(m_target_sp->GetArchitecture().IsValid());
    ASSERT_TRUE(m_platform_sp);
  }

  PlatformSP m_platform_sp;
  TargetSP m_target_sp;
  DebuggerSP m_debugger_sp;
};

struct MockProcess : Process {
  llvm::DenseMap<addr_t, addr_t> memory_map;
  /// The addresses that are heap memory. All others are stack memory.
  llvm::DenseSet<addr_t> heap_addresses;
  CFAComparison opinion = CFAComparison::NoOpinion;

  MockProcess(TargetSP target_sp, ListenerSP listener_sp)
      : Process(target_sp, listener_sp) {}
  MockProcess(TargetSP target_sp, ListenerSP listener_sp,
              llvm::DenseMap<addr_t, addr_t> &&memory_map)
      : Process(target_sp, listener_sp), memory_map(memory_map) {}
  size_t DoReadMemory(const ProcessAddress &process_addr, void *buf,
                      size_t size, Status &error) override {
    addr_t vm_addr = process_addr.GetValue();
    assert(memory_map.contains(vm_addr));
    assert(size <= sizeof(addr_t));
    memcpy(buf, &memory_map[vm_addr], size);
    return size;
  }
  bool ShouldUseMemoryCache(const ProcessAddress &) override { return false; }
  Status DoGetMemoryRegionInfo(addr_t load_addr,
                               MemoryRegionInfo &range_info) override {
    // Give every address a region of its own.
    range_info = MemoryRegionInfo();
    range_info.GetRange() = MemoryRegionInfo::RangeType(load_addr, 1);
    range_info.SetIsStackMemory(
        heap_addresses.contains(load_addr) ? eLazyBoolNo : eLazyBoolYes);
    return Status();
  }
  bool CanDebug(TargetSP, bool) override { return true; }
  Status DoDestroy() override { return Status(); }
  llvm::StringRef GetPluginName() override { return ""; }
  void RefreshStateAfterStop() override {}
  bool DoUpdateThreadList(ThreadList &, ThreadList &) override { return false; }
  CFAComparison CompareCFAs(const StackID &, const StackID &) override {
    return opinion;
  }
};

static StackID MakeStackID(addr_t cfa) {
  return StackID(/*pc=*/0, cfa, /*symbol_scope=*/nullptr, /*process=*/nullptr);
}

TEST_F(StackIDTest, StackStackCFAComparison) {
  auto process = std::make_shared<MockProcess>(m_target_sp,
                                               Listener::MakeListener("dummy"));

  StackID small_cfa_on_stack = MakeStackID(10);
  StackID big_cfa_on_stack = MakeStackID(100);

  EXPECT_TRUE(small_cfa_on_stack.IsYoungerThan(big_cfa_on_stack, *process));
  EXPECT_FALSE(big_cfa_on_stack.IsYoungerThan(small_cfa_on_stack, *process));
}

TEST_F(StackIDTest, StackHeapCFAComparison) {
  auto process = std::make_shared<MockProcess>(m_target_sp,
                                               Listener::MakeListener("dummy"));
  process->heap_addresses = {10};

  StackID cfa_on_stack = MakeStackID(100);
  StackID cfa_on_heap = MakeStackID(10);

  EXPECT_EQ(SwiftLanguageRuntime::CompareHeapCFAs(cfa_on_stack, cfa_on_heap,
                                                  *process),
            CFAComparison::Younger);
  EXPECT_EQ(SwiftLanguageRuntime::CompareHeapCFAs(cfa_on_heap, cfa_on_stack,
                                                  *process),
            CFAComparison::Older);
}

TEST_F(StackIDTest, HeapHeapCFAComparison) {
  // Create a mock async continuation chain:
  // 100 -> 108 -> 116 -> 0
  // This should be read as:
  // "Async context whose address is 100 has a continuation context whose
  // address is 108", etc.
  llvm::DenseMap<addr_t, addr_t> memory_map;
  memory_map[100] = 108;
  memory_map[108] = 116;
  memory_map[116] = 0;
  auto process = std::make_shared<MockProcess>(
      m_target_sp, Listener::MakeListener("dummy"), std::move(memory_map));
  process->heap_addresses = {100, 108, 116};

  StackID oldest_cfa = MakeStackID(116);
  StackID middle_cfa = MakeStackID(108);
  StackID youngest_cfa = MakeStackID(100);

  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(youngest_cfa, oldest_cfa, *process),
      CFAComparison::Younger);
  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(oldest_cfa, youngest_cfa, *process),
      CFAComparison::Older);

  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(youngest_cfa, middle_cfa, *process),
      CFAComparison::Younger);
  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(middle_cfa, youngest_cfa, *process),
      CFAComparison::Older);

  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(middle_cfa, oldest_cfa, *process),
      CFAComparison::Younger);
  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(oldest_cfa, middle_cfa, *process),
      CFAComparison::Older);
}

TEST_F(StackIDTest, HeapHeapCFAComparisonDecreasing) {
  // Create a mock async continuation chain:
  // 100 -> 90 -> 80 -> 0
  // This should be read as:
  // "Async context whose address is 100 has a continuation context whose
  // address is 90", etc.
  llvm::DenseMap<addr_t, addr_t> memory_map;
  memory_map[100] = 90;
  memory_map[90] = 80;
  memory_map[80] = 0;
  auto process = std::make_shared<MockProcess>(
      m_target_sp, Listener::MakeListener("dummy"), std::move(memory_map));
  process->heap_addresses = {80, 90, 100};

  StackID oldest_cfa = MakeStackID(80);
  StackID middle_cfa = MakeStackID(90);
  StackID youngest_cfa = MakeStackID(100);

  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(youngest_cfa, oldest_cfa, *process),
      CFAComparison::Younger);
  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(oldest_cfa, youngest_cfa, *process),
      CFAComparison::Older);

  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(youngest_cfa, middle_cfa, *process),
      CFAComparison::Younger);
  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(middle_cfa, youngest_cfa, *process),
      CFAComparison::Older);

  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(middle_cfa, oldest_cfa, *process),
      CFAComparison::Younger);
  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(oldest_cfa, middle_cfa, *process),
      CFAComparison::Older);
}

TEST_F(StackIDTest, ProcessOrdersCFAs) {
  auto process = std::make_shared<MockProcess>(m_target_sp,
                                               Listener::MakeListener("dummy"));

  StackID younger = MakeStackID(10);
  StackID older = MakeStackID(100);
  // Without an opinion from the process, the stack is assumed to grow down.
  EXPECT_TRUE(younger.IsYoungerThan(older, *process));

  process->opinion = CFAComparison::Older;
  EXPECT_FALSE(younger.IsYoungerThan(older, *process));
}

TEST_F(StackIDTest, WasmCFAComparison) {
  ArchSpec arch("wasm32-unknown-wasip1");
  PlatformSP platform_sp;
  TargetSP target_sp;
  m_debugger_sp->GetTargetList().CreateTarget(
      *m_debugger_sp, "", arch, eLoadDependentsNo, platform_sp, target_sp);
  ASSERT_TRUE(target_sp);
  // Async context 0x100 continues in async context 0x200.
  llvm::DenseMap<addr_t, addr_t> memory_map;
  memory_map[0x100] = 0x200;
  memory_map[0x200] = 0;
  auto process = std::make_shared<MockProcess>(
      target_sp, Listener::MakeListener("dummy"), std::move(memory_map));

  StackID engine_frame(0,
                       wasm::wasm_addr_t(wasm::WasmAddressType::Invalid, 0, 0),
                       nullptr, nullptr);
  StackID callee(0, 0x100, nullptr, nullptr);
  StackID caller(0, 0x200, nullptr, nullptr);

  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(engine_frame, callee, *process),
      CFAComparison::Younger);
  EXPECT_EQ(
      SwiftLanguageRuntime::CompareHeapCFAs(callee, engine_frame, *process),
      CFAComparison::Older);
  EXPECT_EQ(SwiftLanguageRuntime::CompareHeapCFAs(callee, caller, *process),
            CFAComparison::Younger);
  EXPECT_EQ(SwiftLanguageRuntime::CompareHeapCFAs(caller, callee, *process),
            CFAComparison::Older);
}
