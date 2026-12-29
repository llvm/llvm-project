//===- RematerializerTest.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/Rematerializer.h"
#include "CodeGenTestBase.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/RegisterPressure.h"
#include "llvm/Config/Targets.h"
#include "llvm/Support/TargetSelect.h"

using namespace llvm;
using RegisterIdx = Rematerializer::RegisterIdx;

namespace {
/// Wraps a rematerializer (with pointer-like access semantics through ->) next
/// to other members generally used by unit tests.
struct RematerializerWrapper {
  MachineFunction &MF;
  LiveIntervals &LIS;
  Rematerializer Remater;

  /// Region sizes for regions passed to the rematerializer. Initialized at
  /// construction to the correct value, can then be modified to track expected
  /// changes.
  SmallVector<unsigned> RegionSizes;
  /// Number of rematerializable registers identified by the rematerializer.
  /// Initialized at construction to the correct value, can then be modified to
  /// track expected changes.
  unsigned NumRematRegs;

  using RegionBoundaries = Rematerializer::RegionBoundaries;

  RematerializerWrapper(MachineFunction &MF,
                        SmallVectorImpl<RegionBoundaries> &Regions,
                        LiveIntervals &LIS)
      : MF(MF), LIS(LIS), Remater(MF, Regions, LIS) {
    for (const RegionBoundaries &Region : Regions)
      RegionSizes.push_back(std::distance(Region.first, Region.second));
    Remater.analyze();
    NumRematRegs = Remater.getNumRegs();
  }

  Rematerializer *operator->() { return &Remater; }
  const Rematerializer *operator->() const { return &Remater; }
  Rematerializer &operator*() { return Remater; }
  const Rematerializer &operator*() const { return Remater; }

  /// Returns the number of users of rematerializable register \p RegIdx.
  unsigned getNumUsers(RegisterIdx RegIdx) const {
    unsigned NumUsers = 0;
    for (const auto &[_, RegionUses] : Remater.getReg(RegIdx).Uses)
      NumUsers += RegionUses.size();
    return NumUsers;
  }

  /// Returns the number of MIs in region \p RegionIdx.
  unsigned getRegionSize(unsigned RegionIdx) const {
    const RegionBoundaries &Region = Remater.getRegion(RegionIdx);
    return std::distance(Region.first, Region.second);
  }

  /// Expects that \p NumMIs were added to region \p RegionIdx.
  RematerializerWrapper &addMIs(unsigned RegionIdx, unsigned NumMIs) {
    RegionSizes[RegionIdx] += NumMIs;
    return *this;
  }

  /// Expects that \p NumMIs were removed from region \p RegionIdx.
  RematerializerWrapper &removeMIs(unsigned RegionIdx, unsigned NumMIs) {
    RegionSizes[RegionIdx] -= NumMIs;
    return *this;
  }

  /// Expects that \p NumMIs were move from region \p FromRegionIdx to region \p
  /// ToRegionIdx.
  RematerializerWrapper &moveMIs(unsigned FromRegionIdx, unsigned ToRegionIdx,
                                 unsigned NumMIs) {
    return removeMIs(FromRegionIdx, NumMIs).addMIs(ToRegionIdx, NumMIs);
  }

  /// Expects that \p NumRegs rematerializable registers were added to the
  /// rematerializer.
  RematerializerWrapper &addRematRegs(unsigned NumRegs) {
    NumRematRegs += NumRegs;
    return *this;
  }
};

class RematerializerTest : public CodeGenTestBase {
public:
  static void SetUpTestCase() {
#if LLVM_HAS_AMDGPU_TARGET
    LLVMInitializeAMDGPUTargetInfo();
    LLVMInitializeAMDGPUTarget();
    LLVMInitializeAMDGPUTargetMC();
#else
    GTEST_SKIP();
#endif
  }

  void SetUp() override { setUpImpl("amdgpu9.50--", "", ""); }

  using RematerializerTestFn = std::function<void(RematerializerWrapper &RW)>;
  using ProcessMIRFn =
      std::function<void(MachineFunction &MF, LiveIntervals &LIS)>;

  static void doNothing(MachineFunction &MF, LiveIntervals &LIS) {};

  using BuildRegionsFn = std::function<void(
      MachineFunction &, SmallVectorImpl<Rematerializer::RegionBoundaries> &)>;

  /// Default region builder: splits each block into regions separated by
  /// terminators. A terminator is not part of any region.
  static void buildRegionsByTerminator(
      MachineFunction &MF,
      SmallVectorImpl<Rematerializer::RegionBoundaries> &Regions) {
    MachineInstr *FirstMI = nullptr;
    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : MBB) {
        if (!FirstMI)
          FirstMI = &MI;
        if (MI.isTerminator()) {
          if (FirstMI != &MI)
            Regions.push_back({FirstMI, MI});
          FirstMI = nullptr;
        }
      }
      if (FirstMI) {
        Regions.push_back({FirstMI, MBB.end()});
        FirstMI = nullptr;
      }
    }
  }

  /// Builds the region vector via \p BuildRegions, which is called after \p
  /// PreRemat.
  void
  rematerializerTest(StringRef MIRBody, RematerializerTestFn Test,
                     ProcessMIRFn PreRemat = doNothing,
                     BuildRegionsFn BuildRegions = buildRegionsByTerminator) {
    SmallString<512> S;
    StringRef MIRString = (Twine(R"MIR(
---
name: func
machineFunctionInfo:
  isEntryFunction: true
body:             |
)MIR") + Twine(MIRBody) + Twine("...\n"))
                              .toNullTerminatedStringRef(S);
    ASSERT_TRUE(parseMIR(MIRString));
    MachineFunction &MF = getMF("func");
    LiveIntervals &LIS = MFAM.getResult<LiveIntervalsAnalysis>(MF);

    PreRemat(MF, LIS);

    SmallVector<Rematerializer::RegionBoundaries> Regions;
    BuildRegions(MF, Regions);

    RematerializerWrapper RW(MF, Regions, LIS);
    Test(RW);

    EXPECT_TRUE(MF.verify(&LIS, LIS.getSlotIndexes(), nullptr, &dbgs(),
                          /*AbortOnError=*/false));
  }

  /// Replicates the scheduler's effect on \p LIS on an intra-block move of \p
  /// MI right before \p MoveBefore, which must be in the same block as \p MI.
  void moveMIAndAdjustLiveness(MachineBasicBlock::iterator MoveBefore,
                               MachineInstr &MI, LiveIntervals &LIS) {
    MachineBasicBlock &MBB = *MI.getParent();
    MBB.splice(MoveBefore, &MBB, MI.getIterator());
    LIS.handleMove(MI);
    adjustLaneLiveness(MI, LIS);
  };

  /// Replicates the scheduler's adjustment of liveness flags on \p MI's
  /// operands, which happens for every scheduled MI.
  void adjustLaneLiveness(MachineInstr &MI, LiveIntervals &LIS) {
    const MachineFunction &MF = *MI.getMF();
    const MachineRegisterInfo &MRI = MF.getRegInfo();
    const TargetRegisterInfo &TRI = *MF.getSubtarget().getRegisterInfo();

    RegisterOperands RegOpers;
    RegOpers.collect(MI, TRI, MRI, true, /*IgnoreDead=*/false);
    RegOpers.adjustLaneLiveness(LIS, MRI, MI);
  }
};
} // namespace

/// All custon asserts/expects assume that a RematerializerWrapper is in scope
/// and named RW.

/// Asserts that the number of expected rematerializable registers indeed tracks
/// the actual number correctly.
#define ASSERT_NUM_REMAT_REGS() ASSERT_EQ(RW->getNumRegs(), RW.NumRematRegs)

/// Asserts that all regions match expected sizes from the test rematerializer.
#define ASSERT_REGION_SIZES()                                                  \
  {                                                                            \
    for (const auto [RegionIdx, ExpectedSize] : enumerate(RW.RegionSizes))     \
      ASSERT_EQ(RW.getRegionSize(RegionIdx), ExpectedSize);                    \
  }

/// Expects that register RegIdx in the rematerializer has a total of N users.
#define EXPECT_NUM_USERS(RegIdx, N)                                            \
  EXPECT_EQ(RW.getNumUsers(RegIdx), static_cast<unsigned>(N))

/// Expects that register RegIdx in the rematerializer has a total of N
/// dependencies.
#define EXPECT_NUM_DEPENDENCIES(RegIdx, N)                                     \
  EXPECT_EQ(RW->getReg(RegIdx).Dependencies.size(), static_cast<unsigned>(N))

/// Expects that register RegIdx in the rematerializer has no users.
#define EXPECT_NO_USERS(RegIdx) EXPECT_NUM_USERS(RegIdx, 0)

/// Expects that rematerialized register RegIdx has origin OriginIdx, is defined
/// in region DefRegionIdx, and has a total of NumUsers users.
#define EXPECT_REMAT(RegIdx, OriginIdx, DefRegionIdx, NumUsers)                \
  {                                                                            \
    const Rematerializer::Reg &RematReg = RW->getReg(RegIdx);                  \
    EXPECT_EQ(RW->getOriginOf(RegIdx), OriginIdx);                             \
    EXPECT_EQ(RematReg.DefRegion, DefRegionIdx);                               \
    EXPECT_NUM_USERS(RegIdx, NumUsers);                                        \
  }

/// Rematerializes a tree of registers to a single user in different ways using
/// the dependency reuse mechanics and the coarse-grained or more fine-grained
/// API. Rollback rematerializations in-between each different wave of
/// rematerializations.
TEST_F(RematerializerTest, TreeRematRollback) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %1:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 1, implicit $exec, implicit $mode
    %2:vgpr_32 = V_ADD_U32_e32 %0, %1, implicit $exec
    %3:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 3, implicit $exec, implicit $mode
    %4:vgpr_32 = V_ADD_U32_e32 %2, %3, implicit $exec

  bb.1:
    S_NOP 0, implicit %4
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;
    Rollbacker Rollbacker;
    RW->addListener(&Rollbacker);

    const unsigned MBB0 = 0, MBB1 = 1;
    const RegisterIdx Cst0 = 0, Cst1 = 1, Add01 = 2, Cst3 = 3, Add23 = 4;

    // Rematerialize Add23 with all transitive dependencies.
    RW->rematerializeToRegion(Add23, MBB1, DRI);

    EXPECT_NO_USERS(Cst0);
    EXPECT_NO_USERS(Cst1);
    EXPECT_NO_USERS(Add01);
    EXPECT_NO_USERS(Cst3);
    EXPECT_NO_USERS(Add23);

    RW.moveMIs(MBB0, MBB1, 5).addRematRegs(5);
    ASSERT_REGION_SIZES();
    ASSERT_NUM_REMAT_REGS();

    // After rollback all rematerializations are removed from the MIR.
    Rollbacker.rollback(*RW);
    RW.moveMIs(MBB1, MBB0, 5);
    ASSERT_REGION_SIZES();

    // Rematerialize Add23 only with its direct dependencies, reuse the rest.
    DRI.clear().reuse(Cst0).reuse(Cst1);
    RW->rematerializeToRegion(Add23, MBB1, DRI);

    EXPECT_NUM_USERS(Cst0, 1);
    EXPECT_NUM_USERS(Cst1, 1);
    EXPECT_NO_USERS(Add01);
    EXPECT_NO_USERS(Cst3);
    EXPECT_NO_USERS(Add23);

    RW.moveMIs(MBB0, MBB1, 3).addRematRegs(3);
    ASSERT_REGION_SIZES();
    ASSERT_NUM_REMAT_REGS();

    // After rollback all rematerializations are removed from the MIR.
    Rollbacker.rollback(*RW);
    RW.moveMIs(MBB1, MBB0, 3);
    ASSERT_REGION_SIZES();

    // Rematerialize Add23 only with its direct dependencies as before, but
    // with as fine-grained operations as possible.
    MachineInstr *NopMI = &*RW->getRegion(MBB1).first;

    DRI.clear().reuse(Cst0).reuse(Cst1);
    const RegisterIdx RematAdd01 =
        RW->rematerializeToPos(Add01, MBB1, NopMI, DRI);
    EXPECT_NO_USERS(RematAdd01);
    EXPECT_NUM_USERS(Add01, 1);
    EXPECT_NUM_USERS(Cst0, 2);
    EXPECT_NUM_USERS(Cst1, 2);

    DRI.clear();
    const RegisterIdx RematCst3 =
        RW->rematerializeToPos(Cst3, MBB1, NopMI, DRI);
    EXPECT_NO_USERS(RematCst3);
    EXPECT_NUM_USERS(Cst3, 1);

    DRI.clear().useRemat(Add01, RematAdd01).useRemat(Cst3, RematCst3);
    const RegisterIdx RematAdd23 =
        RW->rematerializeToPos(Add23, MBB1, NopMI, DRI);
    EXPECT_NO_USERS(RematAdd23);
    EXPECT_NUM_USERS(Add23, 1);
    EXPECT_NUM_USERS(RematAdd01, 1);
    EXPECT_NUM_USERS(RematCst3, 1);

    RW->transferUser(Add23, RematAdd23, MBB1, *NopMI);
    EXPECT_NO_USERS(Add23);
    EXPECT_NUM_USERS(RematAdd23, 1);

    RW.moveMIs(MBB0, MBB1, 3).addRematRegs(3);
    ASSERT_REGION_SIZES();
    ASSERT_NUM_REMAT_REGS();
  });
}

/// To rematerialize %3 along with all its dependencies before its only use in
/// bb.1, we must first rematerialize %0 and %1 (in any order), then %2, and
/// finally %3. The rematerializer had a rematerialization order bug wherein,
/// because %0 is also used directly in the MI defining %3, it was
/// rematerialized after %2, breaking the invariant that dependencies of a
/// register must always be rematerialized before the register itself.
TEST_F(RematerializerTest, MultiplePathsRematOrder) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %1:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 1, implicit $exec, implicit $mode
    %2:vgpr_32 = V_ADD_U32_e32 %0, %1, implicit $exec
    %3:vgpr_32 = V_ADD_U32_e32 %0, %2, implicit $exec

  bb.1:
    S_NOP 0, implicit %3
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;
    const unsigned MBB1 = 1;
    const RegisterIdx Add02 = 3;
    RW->rematerializeToRegion(Add02, MBB1, DRI);
  });
}

/// Rematerializes a single register to multiple regions, tracking that
/// rematerializations are linked correctly and making sure that the original
/// register is deleted automatically when it no longer has any uses.
TEST_F(RematerializerTest, MultiRegionsRemat) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode

  bb.1:
    S_NOP 0, implicit %0, implicit %0

  bb.2:
    S_NOP 0, implicit %0
    S_NOP 0, implicit %0

  bb.3:
    S_NOP 0, implicit %0
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;

    const unsigned MBB0 = 0, MBB1 = 1, MBB2 = 2, MBB3 = 3;
    const RegisterIdx Cst0 = 0;

    // Rematerialization to MBB1.
    const RegisterIdx RematBB1 = RW->rematerializeToRegion(Cst0, MBB1, DRI);
    RW.addMIs(MBB1, 1);
    ASSERT_REGION_SIZES();
    EXPECT_REMAT(RematBB1, Cst0, MBB1, 1);

    // Rematerialization to MBB2.
    DRI.clear();
    const RegisterIdx RematBB2 = RW->rematerializeToRegion(Cst0, MBB2, DRI);
    RW.addMIs(MBB2, 1);
    ASSERT_REGION_SIZES();
    EXPECT_REMAT(RematBB2, Cst0, MBB2, 2);

    // Rematerialization to MBB3. Rematerializing to the last original user
    // deletes the original register.
    DRI.clear();
    const RegisterIdx RematBB3 = RW->rematerializeToRegion(Cst0, MBB3, DRI);
    RW.moveMIs(MBB0, MBB3, 1);
    ASSERT_REGION_SIZES();
    EXPECT_REMAT(RematBB3, Cst0, MBB3, 1);
  });
}

/// Rematerializes a tree of register with some unrematerializable operands to a
/// final destination in two steps, creating rematerializations of
/// rematerializations in the process. Make sure that origins of
/// rematerializations are always original registers.
TEST_F(RematerializerTest, MultiStep) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %1:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 1, implicit $exec, implicit $mode, implicit-def $m0
    %2:vgpr_32 = V_ADD_U32_e32 %0, %1, implicit $exec
    S_NOP 0, implicit %0

  bb.1:
    %3:vgpr_32 = V_ADD_U32_e32 %2, %2, implicit $exec

  bb.2:
    S_NOP 0, implicit %3
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;

    const unsigned MBB0 = 0, MBB1 = 1, MBB2 = 2;
    const RegisterIdx Cst0 = 0, Add01 = 1, Add22 = 2, RematCst0 = 3,
                      RematAdd01 = 4, RematRematAdd01 = 5, RematAdd22 = 6;

    // Rematerialize Add01 from the first to the second block along with its
    // single rematerializable dependency (constant 0). The constant 1 has an
    // implicit def that is non-ignorable so it cannot be rematerialized. The
    // constant 0 remains in the first block because it has a user there, but
    // the add is deleted.
    RW->rematerializeToRegion(Add01, MBB1, DRI);
    RW.removeMIs(MBB0, 1).addMIs(MBB1, 2);
    ASSERT_REGION_SIZES();
    EXPECT_REMAT(RematCst0, Cst0, MBB1, 1);
    EXPECT_REMAT(RematAdd01, Add01, MBB1, 1);

    // Rematerialize Add22 from the second to the third block, which will also
    // indirectly rematerialize RematAdd01; make sure the latter's
    // rematerialization's origin is the original register, not RematAdd01.
    DRI.clear().reuse(RematCst0);
    RW->rematerializeToRegion(Add22, MBB2, DRI);
    RW.moveMIs(MBB1, MBB2, 2);
    ASSERT_REGION_SIZES();
    EXPECT_REMAT(RematRematAdd01, Add01, MBB2, 1);
    EXPECT_REMAT(RematAdd22, Add22, MBB2, 1);
  });
}

/// Checks that it is possible to rematerialize inside a region that was
/// rendered empty by previous rematerializations (as long as the region ends
/// with a terminator).
TEST_F(RematerializerTest, EmptyRegion) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %1:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 1, implicit $exec, implicit $mode

  bb.1:
    %2:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 2, implicit $exec, implicit $mode

  bb.2:
    %3:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 3, implicit $exec, implicit $mode
    S_BRANCH %bb.3

  bb.3:
    S_NOP 0, implicit %0, implicit %1
    S_NOP 0, implicit %2, implicit %3
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;

    const unsigned MBB0 = 0, MBB1 = 1, MBB2 = 2, MBB3 = 3;
    const RegisterIdx Cst0 = 0, Cst1 = 1, Cst2 = 2, Cst3 = 3;

    // After rematerializing %2 and %3 to bb.3, their respective original
    // defining regions are empty. %2's region ends at the end of its parent
    // block, whereas %3's region ends at a terminator MI (S_BRANCH).
    RW->rematerializeToRegion(Cst2, MBB3, DRI);
    RW->rematerializeToRegion(Cst3, MBB3, DRI.clear());
    RW.removeMIs(MBB1, 1).removeMIs(MBB2, 1).addMIs(MBB3, 2);
    ASSERT_REGION_SIZES();

    // Move %0 to the empty MBB1 block/region.
    const RegisterIdx RematCst0 =
        RW->rematerializeToRegion(Cst0, MBB1, DRI.clear());
    RW->transferRegionUsers(Cst0, RematCst0, MBB3);

    // Move %1 to the empty MBB2 region, right before the S_BRANCH terminator.
    const RegisterIdx RematCst1 = RW->rematerializeToPos(
        Cst1, MBB2, RW->getRegion(MBB2).first, DRI.clear());
    RW->transferRegionUsers(Cst1, RematCst1, MBB3);

    RW.removeMIs(MBB0, 2).addMIs(MBB1, 1).addMIs(MBB2, 1);
    ASSERT_REGION_SIZES();
  });
}

/// Checks that only registers with a single definition are rematerializable,
/// even when registers are made up of multiple sub-registers each with their
/// own definition.
TEST_F(RematerializerTest, SubRegRematSupport) {
  StringRef MIRBody = R"MIR(
  bb.0:
    undef %01.sub0:vreg_64_align2 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %01.sub1:vreg_64_align2 = nofpexcept V_CVT_I32_F64_e32 1, implicit $exec, implicit $mode

    undef %2.sub0:vreg_64_align2 = nofpexcept V_CVT_I32_F64_e32 2, implicit $exec, implicit $mode

    undef %34.sub0:vreg_64_align2 = nofpexcept V_CVT_I32_F64_e32 3, implicit $exec, implicit $mode

    undef %56.sub0:sreg_64 = S_MOV_B32 5
    %56.sub1:sreg_64 = S_MOV_B32 6, implicit-def $m0

    undef %78.sub0:sreg_64 = S_MOV_B32 7
    S_NOP 0, implicit %78.sub0
    %78.sub1:sreg_64 = S_MOV_B32 8

    undef %99.sub0:sreg_64 = S_MOV_B32 9
    %99.sub1:sreg_64 = S_MOV_B32 %99.sub0

  bb.1:
    %34.sub1:vreg_64_align2 = nofpexcept V_CVT_I32_F64_e32 4, implicit $exec, implicit $mode

    S_NOP 0, implicit %01, implicit %2, implicit %34, implicit %56, implicit %78, implicit %99
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;

    const unsigned MBB0 = 0, MBB1 = 1;
    const RegisterIdx Cst01 = 0, Cst2 = 1, Cst99 = 2;

    // - %34 is not rematerializable because it is defined over multiple
    // regions.
    // - %56 is not rematerializable because the second defining MI is
    // unrematerializable due to the implicit def.
    // - %78 is not rematerializable because it is read by an MI not defining it
    // before its last definition.
    EXPECT_EQ(RW->getNumRegs(), 3U);

    auto CheckBasicRemat = [&](RegisterIdx RegIdx,
                               unsigned NumExpectDefs) -> void {
      Rematerializer::DependencyReuseInfo DRI;
      EXPECT_EQ(RW->getReg(RegIdx).Defs.size(), NumExpectDefs);
      const RegisterIdx Remat = RW->rematerializeToRegion(RegIdx, MBB1, DRI);
      RW.moveMIs(MBB0, MBB1, NumExpectDefs);
      ASSERT_REGION_SIZES();
      EXPECT_REMAT(Remat, RegIdx, MBB1, 1);
    };

    CheckBasicRemat(Cst01, 2);
    CheckBasicRemat(Cst2, 1);
    CheckBasicRemat(Cst99, 2);
  });
}

/// Checks that the user transfer logic works correctly when different defining
/// MIs of the same rematerializable register start dependening on different
/// versions (original and rematerialized) of the same register.
TEST_F(RematerializerTest, SubRegUserTransfer) {
  StringRef MIRBody = R"MIR(
  bb.0:
    undef %01.sub0:sreg_64 = S_MOV_B32 0
    %01.sub1:sreg_64 = S_MOV_B32 1

  bb.1:
    undef %23.sub0:sreg_64 = S_MOV_B32 %01.sub0
    %23.sub1:sreg_64 = S_MOV_B32 %01.sub1
    S_NOP 0, implicit %23

    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;
    Rollbacker Rollback;
    RW->addListener(&Rollback);

    const unsigned MBB1 = 1;
    const RegisterIdx Cst01 = 0, Cst23 = 1;
    EXPECT_EQ(RW->getReg(Cst01).Defs.size(), 2U);
    EXPECT_EQ(RW->getReg(Cst23).Defs.size(), 2U);
    MachineInstr *Cst23FirstDef = RW->getReg(Cst23).Defs[0];
    MachineInstr *Cst23SecondDef = RW->getReg(Cst23).Defs[1];

    // Create a rematerialization of %01 just before %23.
    const RegisterIdx RematCst01 =
        RW->rematerializeToPos(Cst01, MBB1, Cst23FirstDef, DRI);
    EXPECT_NUM_USERS(Cst01, 2);
    EXPECT_NUM_USERS(RematCst01, 0);
    EXPECT_NUM_USERS(Cst23, 1);
    EXPECT_NUM_DEPENDENCIES(Cst23, 1);

    // Have the first def of %23 use the rematerialization of %01 (the second
    // def still uses %01). This transfers a user to the rematerialization of
    // %01 and adds the rematerialization of %01 as a rematerializable
    // dependency to %23.
    RW->transferUser(Cst01, RematCst01, MBB1, *Cst23FirstDef);
    EXPECT_NUM_USERS(Cst01, 1);
    EXPECT_NUM_USERS(RematCst01, 1);
    EXPECT_NUM_USERS(Cst23, 1);
    EXPECT_NUM_DEPENDENCIES(Cst23, 2);

    // Have the second def of %23 use the rematerialization of %01 as well. This
    // transfers a user to the rematerialization of %01 and removes %01 as a
    // rematerializable dependency of %23.
    RW->transferUser(Cst01, RematCst01, MBB1, *Cst23SecondDef);
    EXPECT_NUM_USERS(Cst01, 0);
    EXPECT_NUM_USERS(RematCst01, 2);
    EXPECT_NUM_DEPENDENCIES(Cst23, 1);

    // Rollback should restore everything to its original state.
    Rollback.rollback(*RW);
    EXPECT_NUM_USERS(Cst01, 2);
    EXPECT_NUM_USERS(RematCst01, 0);
    EXPECT_NUM_USERS(Cst23, 1);
    EXPECT_NUM_DEPENDENCIES(Cst23, 1);
  });
}

TEST_F(RematerializerTest, SubRegRollback) {
  StringRef MIRBody = R"MIR(
  bb.0:
    undef %01.sub0:sreg_64 = S_MOV_B32 0
    %unremat0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode, implicit-def $m0
    %01.sub1:sreg_64 = S_MOV_B32 1
    %unremat1:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 1, implicit $exec, implicit $mode, implicit-def $m0

  bb.1:
    undef %23.sub0:sreg_64 = S_MOV_B32 2
    %23.sub1:sreg_64 = S_MOV_B32 3

  bb.2:
    undef %45.sub0:sreg_64 = S_MOV_B32 4
    undef %67.sub0:sreg_64 = S_MOV_B32 6
    %45.sub1:sreg_64 = S_MOV_B32 5
    %67.sub1:sreg_64 = S_MOV_B32 7

  bb.3:
    S_NOP 0, implicit %01, implicit %23, implicit %45, implicit %67
    S_NOP 0, implicit %unremat0, implicit %unremat1
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;
    Rollbacker Rollback;
    RW->addListener(&Rollback);

    const unsigned MBB0 = 0, MBB1 = 1, MBB2 = 2, MBB3 = 3;
    const RegisterIdx Cst01 = 0, Cst23 = 1, Cst45 = 2, Cst67 = 3;

    EXPECT_EQ(RW->getReg(Cst01).Defs.size(), 2U);
    EXPECT_EQ(RW->getReg(Cst23).Defs.size(), 2U);
    EXPECT_EQ(RW->getReg(Cst45).Defs.size(), 2U);
    EXPECT_EQ(RW->getReg(Cst67).Defs.size(), 2U);

    auto GetNextMI = [&](MachineInstr *MI) -> MachineInstr * {
      return &*std::next(MI->getIterator());
    };

    auto GetDefMI = [&](RegisterIdx RegIdx, unsigned DefIdx) -> MachineInstr * {
      return RW->getReg(RegIdx).Defs[DefIdx];
    };

    // Rematerialize and rollback %01.
    MachineInstr *Unremat0 = GetNextMI(GetDefMI(Cst01, 0));
    MachineInstr *Unremat1 = GetNextMI(GetDefMI(Cst01, 1));
    const RegisterIdx RematCst01 =
        RW->rematerializeToRegion(Cst01, MBB3, DRI.clear());
    RW.moveMIs(MBB0, MBB3, 2);
    ASSERT_REGION_SIZES();
    EXPECT_REMAT(RematCst01, Cst01, MBB3, 1);

    // Rollback must re-create MIs in the same order.
    Rollback.rollback(*RW);
    RW.moveMIs(MBB3, MBB0, 2);
    ASSERT_REGION_SIZES();
    EXPECT_EQ(Unremat0, GetNextMI(GetDefMI(Cst01, 0)));
    EXPECT_EQ(Unremat1, GetNextMI(GetDefMI(Cst01, 1)));

    // Rematerialize and rollback %23.
    MachineBasicBlock::iterator EndOfMBB1 =
        std::next(GetDefMI(Cst23, 1)->getIterator());
    const RegisterIdx RematCst23 =
        RW->rematerializeToRegion(Cst23, MBB3, DRI.clear());
    RW.moveMIs(MBB1, MBB3, 2);
    ASSERT_REGION_SIZES();
    EXPECT_REMAT(RematCst23, Cst23, MBB3, 1);

    // Rollback must re-create MIs in the same order.
    Rollback.rollback(*RW);
    RW.moveMIs(MBB3, MBB1, 2);
    ASSERT_REGION_SIZES();
    MachineInstr *Cst23Def0 = GetDefMI(Cst23, 0);
    MachineInstr *Cst23Def1 = GetDefMI(Cst23, 1);
    EXPECT_EQ(Cst23Def1, GetNextMI(Cst23Def0));
    EXPECT_EQ(EndOfMBB1, std::next(Cst23Def1->getIterator()));

    // Rematerialize and rollback %45 and %67.
    MachineBasicBlock::iterator EndOfMBB2 =
        std::next(GetDefMI(Cst67, 1)->getIterator());
    const RegisterIdx RematCst45 =
        RW->rematerializeToRegion(Cst45, MBB3, DRI.clear());
    const RegisterIdx RematCst67 =
        RW->rematerializeToRegion(Cst67, MBB3, DRI.clear());
    RW.moveMIs(MBB2, MBB3, 4);
    ASSERT_REGION_SIZES();
    EXPECT_REMAT(RematCst45, Cst45, MBB3, 1);
    EXPECT_REMAT(RematCst67, Cst67, MBB3, 1);

    // Rollback must re-create MIs in the same order.
    Rollback.rollback(*RW);
    RW.moveMIs(MBB3, MBB2, 4);
    ASSERT_REGION_SIZES();
    MachineInstr *Cst45Def0 = GetDefMI(Cst45, 0);
    MachineInstr *Cst67Def0 = GetDefMI(Cst67, 0);
    MachineInstr *Cst45Def1 = GetDefMI(Cst45, 1);
    MachineInstr *Cst67Def1 = GetDefMI(Cst67, 1);
    EXPECT_EQ(Cst67Def0, GetNextMI(Cst45Def0));
    EXPECT_EQ(Cst45Def1, GetNextMI(Cst67Def0));
    EXPECT_EQ(Cst67Def1, GetNextMI(Cst45Def1));
    EXPECT_EQ(EndOfMBB2, std::next(Cst67Def1->getIterator()));
  });
}

/// Checks that instructions which use a rematerializable register as their
/// first operand (here the KILL pseudo) are not treated as defining
/// instructions for that register.
TEST_F(RematerializerTest, FirstOperandNotDef) {
  StringRef MIRBody = R"MIR(
  bb.0:
    undef %0.sub0:sgpr_64 = S_MOV_B32 0
    KILL %0
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;

    const RegisterIdx Cst0 = 0;
    EXPECT_EQ(RW->getNumRegs(), 1U);
    EXPECT_EQ(RW->getReg(Cst0).Defs.size(), 1U);
    EXPECT_NUM_USERS(Cst0, 1);
  });
}

/// When updating a subregister-tracked interval, extendToNewUsers must create
/// subranges even when the transferred user reads the full register. A previous
/// version only did so for users reading a partial lane mask, so processing a
/// full-register user first left the interval without subranges; a later
/// subregister use then tripped the `SubRegIdx != 0 && LI.hasSubRanges()`
/// assertion in VirtRegRewriter.
TEST_F(RematerializerTest, ExtendToNewUsersFullMaskCreatesSubRanges) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vreg_64_align2 = V_MOV_B64_PSEUDO 0, implicit $exec

  bb.1:
    S_NOP 0, implicit %0.sub0
    S_NOP 0, implicit %0
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;
    const unsigned MBB1 = 1;
    const RegisterIdx Cst0 = 0;
    ASSERT_EQ(RW->getNumRegs(), 1U);

    MachineBasicBlock &BB1 = *RW.MF.getBlockNumbered(1);
    MachineInstr *NopSub0 = &*BB1.begin();
    MachineInstr *NopFull = &*std::next(BB1.begin());

    // Rematerialize %0 into bb.1. The fresh remat register is defined by a
    // full-register def, so its interval starts out without subranges; this
    // guards against the test silently degrading into a tautology should remat
    // ever create subranges eagerly.
    const RegisterIdx RematCst0 =
        RW->rematerializeToPos(Cst0, MBB1, NopSub0, DRI);
    const Register DefReg = RW->getReg(RematCst0).getDefReg();
    ASSERT_FALSE(RW.LIS.getInterval(DefReg).hasSubRanges());

    // Transferring the full-register user first must still create subranges for
    // the subregister-tracked interval; without them the subsequent .sub0 user
    // would leave VirtRegRewriter asserting.
    RW->transferUser(Cst0, RematCst0, MBB1, *NopFull);
    ASSERT_TRUE(RW.LIS.getInterval(DefReg).hasSubRanges());

    RW->transferUser(Cst0, RematCst0, MBB1, *NopSub0);
    EXPECT_TRUE(RW.LIS.getInterval(DefReg).hasSubRanges());
  });
}

/// Changing the order of sub-definitions of a register defined over multiple
/// MIs (for example during scheduling) can leave a definition whose value is
/// never read but that the main range still considers live. Shrinking the
/// interval after a rematerialization would reveal it as dead. The
/// rematerializer moves such definitions to fresh registers during analysis.
TEST_F(RematerializerTest, UnreadSubRegDef) {
  StringRef MIRBody = R"MIR(
  bb.0:
    undef %0.sub0:vreg_64 = IMPLICIT_DEF
    %0.sub1:vreg_64 = IMPLICIT_DEF
    %1:vgpr_32 = V_ADD_U32_e32 %0.sub0, %0.sub0, implicit $exec

  bb.1:
    S_NOP 0, implicit %1
    S_ENDPGM 0
)MIR";
  MachineInstr *Sub1Def = nullptr, *Sub0Def = nullptr;
  ProcessMIRFn PreRemat = [&](MachineFunction &MF, LiveIntervals &LIS) {
    MachineBasicBlock &MBB0 = *MF.getBlockNumbered(0);
    Sub0Def = &*MBB0.begin();
    Sub1Def = &*std::next(Sub0Def->getIterator());

    // Flip %0's subdefinition order. After the move, the definitions look
    // like:
    // undef %0.sub1:vreg_64 = IMPLICIT_DEF
    // undef %0.sub0:vreg_64 = IMPLICIT_DEF
    // The sub1 definition is never read, but %0's main range still considers
    // its value live until the sub0 definition.
    moveMIAndAdjustLiveness(Sub0Def->getIterator(), *Sub1Def, LIS);
  };

  rematerializerTest(
      MIRBody,
      [&](RematerializerWrapper &RW) {
        // Only %1 should be rematerializable.
        ASSERT_EQ(RW->getNumRegs(), 1U);

        // The never read sub1 definition was moved to a fresh register, where
        // it is a dead definition.
        const Register Reg0 = Sub0Def->getOperand(0).getReg();
        const MachineOperand &Sub1DefMO = Sub1Def->getOperand(0);
        EXPECT_NE(Sub1DefMO.getReg(), Reg0);
        EXPECT_TRUE(Sub1DefMO.isUndef());
        EXPECT_TRUE(Sub1DefMO.isDead());
        EXPECT_EQ(RW.LIS.getInterval(Reg0).getNumValNums(), 1U);

        // Rematerialize %1 to bb.1. Shrinking %0's interval does not reveal
        // any dead definition.
        Rematerializer::DependencyReuseInfo DRI;
        const unsigned MBB0 = 0, MBB1 = 1;
        const RegisterIdx Add = 0;
        RW->rematerializeToRegion(Add, MBB1, DRI);
        RW.moveMIs(MBB0, MBB1, 1);
        ASSERT_REGION_SIZES();
      },
      PreRemat);
}

/// Uses of undefined lanes may create empty sub-ranges during live-interval
/// refinement. Empty sub-ranges are illegal and are only allowed to exist
/// temporarily. The rematerializer now automatically deletes these empty
/// sub-ranges. The use must still read at least one defined lane, otherwise the
/// MIR is invalid.
TEST_F(RematerializerTest, RemoveEmptySubRanges) {
  StringRef MIRBody = R"MIR(
  bb.0:
    undef %partialUndefUse.sub0_sub1_sub2:vreg_128 = IMPLICIT_DEF

  bb.1:
    S_NOP 0, implicit %partialUndefUse.sub2_sub3
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    // The register in bb.0 should be rematerializable.
    ASSERT_EQ(RW->getNumRegs(), 1U);

    // Rematerialize the register to bb.1. When the new register's interval is
    // created and extended to its user in bb.1, an empty sub-range will be
    // temporarily created then removed immediately.
    Rematerializer::DependencyReuseInfo DRI;
    const unsigned MBB1 = 1;
    const RegisterIdx PartialUndefUse = 0;
    RW->rematerializeToRegion(PartialUndefUse, MBB1, DRI);
  });
}

/// Checks that only never read definitions of unrematerializable dependencies
/// are moved to fresh registers, that rematerializations then never delete
/// unrematerializable MIs, and that rollback restores the original state.
TEST_F(RematerializerTest, UnreadDefSanitization) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %cst0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %cst1:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 1, implicit $exec, implicit $mode
    %add0:vgpr_32 = V_ADD_U32_e32 %cst0, %cst1, implicit $exec

    undef %multidefIndep.sub0:vreg_64 = IMPLICIT_DEF
    %multidefIndep.sub1:vreg_64 = IMPLICIT_DEF

  bb.1:
    %cst2:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 2, implicit $exec, implicit $mode
    undef %multidef.sub0:vreg_64 = IMPLICIT_DEF
    %multidef.sub1:vreg_64 = V_ADD_U32_e32 %add0, %multidefIndep.sub1, implicit $exec
    %add1:vgpr_32 = V_ADD_U32_e32 %multidef.sub0, %multidefIndep.sub0, implicit $exec

  bb.2:
    S_NOP 0, implicit %cst2, implicit %add1
    S_ENDPGM 0
)MIR";
  MachineInstr *Sub0Def = nullptr, *Sub1Def = nullptr;
  ProcessMIRFn PreRemat = [&](MachineFunction &MF, LiveIntervals &LIS) {
    MachineBasicBlock &MBB1 = *MF.getBlockNumbered(1);
    Sub0Def = &*std::next(MBB1.begin());
    Sub1Def = &*std::next(Sub0Def->getIterator());

    // Flip %multidef's subdefinition order. After the move, the definitions
    // look like:
    // undef %multidef.sub1:vreg_64 = ...
    // undef %multidef.sub0:vreg_64 = ...
    moveMIAndAdjustLiveness(Sub0Def->getIterator(), *Sub1Def, LIS);
  };

  rematerializerTest(
      MIRBody,
      [&](RematerializerWrapper &RW) {
        Rollbacker Rollback;
        RW->addListener(&Rollback);

        Rematerializer::DependencyReuseInfo DRI;
        const unsigned MBB0 = 0, MBB1 = 1, MBB2 = 2;
        const RegisterIdx Cst1 = 1, Add0 = 2, MultidefIndep = 3, Cst2 = 4,
                          Add1 = 5;
        ASSERT_EQ(RW->getNumRegs(), 6U);

        // The never read sub1 definition of %multidef was moved to a fresh
        // register. Independent sub-registers of %multidefIndep, whose values
        // are all read, are left untouched.
        const Register MultidefReg = Sub0Def->getOperand(0).getReg();
        EXPECT_NE(Sub1Def->getOperand(0).getReg(), MultidefReg);
        EXPECT_TRUE(Sub1Def->getOperand(0).isDead());
        const Register MultidefIndepReg = RW->getReg(MultidefIndep).getDefReg();
        for (const MachineInstr *DefMI : RW->getReg(MultidefIndep).Defs)
          EXPECT_EQ(DefMI->getOperand(0).getReg(), MultidefIndepReg);

        // Rematerialize %add0 along with %cst0 right after %cst2.
        RW->rematerializeToRegion(Add0, MBB1, DRI.reuse(Cst1));
        RW.moveMIs(MBB0, MBB1, 2);

        // %cst2 and %add1 are moved to their using region. No MI is deleted
        // in the process.
        RW->rematerializeToRegion(Cst2, MBB2, DRI.clear());
        RW->rematerializeToRegion(Add1, MBB2, DRI.clear().reuse(MultidefIndep));
        RW.moveMIs(MBB1, MBB2, 2);
        ASSERT_REGION_SIZES();

        // Roll everything back.
        Rollback.rollback(*RW);
        EXPECT_EQ(RW->getReg(Cst2).getFirstDef(),
                  &*RW.MF.getBlockNumbered(1)->begin());
        RW.moveMIs(MBB2, MBB1, 2).moveMIs(MBB1, MBB0, 2);
        ASSERT_REGION_SIZES();
      },
      PreRemat);
}

/// A never read definition of an unrematerializable register cannot be moved
/// to a fresh register when it is tied to a use of the register, since the use
/// reads the register's previous value. Registers depending on it are not
/// rematerializable.
TEST_F(RematerializerTest, UnreadTiedDef) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %src:vgpr_32 = IMPLICIT_DEF
    undef %0.sub0:vreg_64 = IMPLICIT_DEF
    %0.sub1:vreg_64 = V_MOV_B32_e32 0, implicit $exec
    %0.sub1:vreg_64 = nofpexcept V_FMAC_F32_e32 %src, %src, %0.sub1, implicit $mode, implicit $exec
    %1:vgpr_32 = V_ADD_U32_e32 %0.sub0, %0.sub0, implicit $exec

  bb.1:
    S_NOP 0, implicit %src, implicit %1
    S_ENDPGM 0
)MIR";
  MachineInstr *Sub0Def = nullptr, *TiedDef = nullptr;
  ProcessMIRFn PreRemat = [&](MachineFunction &MF, LiveIntervals &LIS) {
    MachineBasicBlock &MBB0 = *MF.getBlockNumbered(0);
    Sub0Def = &*std::next(MBB0.begin());
    MachineInstr &MovDef = *std::next(Sub0Def->getIterator());
    TiedDef = &*std::next(MovDef.getIterator());
    MachineInstr &Add = *std::next(TiedDef->getIterator());

    // Move the sub0 definition right before the add. The sub1 move definition
    // no longer reads any lane, which the scheduler reflects by marking it
    // undef. After the move, the definitions look like:
    // undef %0.sub1:vreg_64 = V_MOV_B32_e32 ...
    // %0.sub1:vreg_64 = V_FMAC_F32_e32 ..., %0.sub1(tied-def 0), ...
    // undef %0.sub0:vreg_64 = IMPLICIT_DEF
    moveMIAndAdjustLiveness(Add.getIterator(), *Sub0Def, LIS);
    adjustLaneLiveness(MovDef, LIS);
    ASSERT_TRUE(MovDef.getOperand(0).isUndef());

    // The tied sub1 definition is never read, but %0's main range still
    // considers its value live until the sub0 definition.
    const LiveInterval &LI = LIS.getInterval(Sub0Def->getOperand(0).getReg());
    SlotIndex TiedDefDead = LIS.getInstructionIndex(*TiedDef).getDeadSlot();
    ASSERT_TRUE(LI.liveAt(TiedDefDead));
    ASSERT_TRUE(none_of(LI.subranges(), [&](const LiveInterval::SubRange &SR) {
      return SR.liveAt(TiedDefDead);
    }));
  };

  rematerializerTest(
      MIRBody,
      [&](RematerializerWrapper &RW) {
        // Only %src should be rematerializable. %1 depends on %0, which cannot
        // be sanitized.
        ASSERT_EQ(RW->getNumRegs(), 1U);
        EXPECT_EQ(RW->getReg(0).getDefReg(), TiedDef->getOperand(1).getReg());

        // The MIR is left untouched.
        const Register Reg0 = Sub0Def->getOperand(0).getReg();
        EXPECT_EQ(TiedDef->getOperand(0).getReg(), Reg0);
        EXPECT_FALSE(TiedDef->getOperand(0).isDead());
      },
      PreRemat);
}

/// Marking a sub-register definition undef at the start of a join block can
/// leave a PHI value in the main range that no instruction reads. The values it
/// joins may only be connected through it, so removing it could split the
/// interval. Registers depending on it are not rematerializable.
TEST_F(RematerializerTest, UnreadPHIDef) {
  StringRef MIRBody = R"MIR(
  bb.0:
    successors: %bb.1, %bb.2
    undef %0.sub1:vreg_64 = IMPLICIT_DEF
    S_NOP 0, implicit %0.sub1
    S_CBRANCH_SCC0 %bb.2, implicit undef $scc

  bb.1:
    successors: %bb.2
    undef %0.sub1:vreg_64 = IMPLICIT_DEF
    S_NOP 0, implicit %0.sub1

  bb.2:
    successors: %bb.3
    %0.sub0:vreg_64 = IMPLICIT_DEF
    %1:vgpr_32 = V_ADD_U32_e32 %0.sub0, %0.sub0, implicit $exec
    S_BRANCH %bb.3

  bb.3:
    S_NOP 0, implicit %1
    S_ENDPGM 0
)MIR";
  MachineInstr *Sub0Def = nullptr;
  ProcessMIRFn PreRemat = [&](MachineFunction &MF, LiveIntervals &LIS) {
    MachineBasicBlock &MBB2 = *MF.getBlockNumbered(2);
    Sub0Def = &*MBB2.begin();

    // The sub0 definition reads the register's previous value in the main
    // range, so the latter has a PHI value at the start of bb.2. No lane is
    // live into bb.2 though, which the scheduler reflects by marking the sub0
    // definition undef. The PHI value is then never read.
    adjustLaneLiveness(*Sub0Def, LIS);
    ASSERT_TRUE(Sub0Def->getOperand(0).isUndef());

    const LiveInterval &LI = LIS.getInterval(Sub0Def->getOperand(0).getReg());
    SlotIndex MBB2Start = LIS.getMBBStartIdx(&MBB2);
    const VNInfo *PHIVNI = LI.getVNInfoAt(MBB2Start);
    ASSERT_TRUE(PHIVNI && PHIVNI->isPHIDef());
    ASSERT_TRUE(none_of(LI.subranges(), [&](const LiveInterval::SubRange &SR) {
      return SR.liveAt(MBB2Start);
    }));
  };

  rematerializerTest(
      MIRBody,
      [&](RematerializerWrapper &RW) {
        // %1 depends on %0, whose unread PHI value cannot be removed.
        ASSERT_EQ(RW->getNumRegs(), 0U);

        // %0's interval is left untouched.
        const LiveInterval &LI =
            RW.LIS.getInterval(Sub0Def->getOperand(0).getReg());
        const VNInfo *PHIVNI =
            LI.getVNInfoAt(RW.LIS.getMBBStartIdx(Sub0Def->getParent()));
        EXPECT_TRUE(PHIVNI && PHIVNI->isPHIDef());
      },
      PreRemat);
}

/// A sub-register definition that is not marked undef reads the register's
/// previous value in the main range, but not in sub-ranges. The sub0 definition
/// of %0 is never read in any sub-range, so it is moved to a fresh register.
/// sub1 definitions of the same register then read a value that no longer
/// exists, unless they are marked undef.
TEST_F(RematerializerTest, UnreadDefReadByPartialDefs) {
  StringRef MIRBody = R"MIR(
  bb.0:
    successors: %bb.1, %bb.2
    undef %0.sub0:vreg_64 = V_MOV_B32_e32 0, implicit $exec, implicit-def $m0
    S_CBRANCH_SCC0 %bb.2, implicit undef $scc

  bb.1:
    successors: %bb.3
    %0.sub1:vreg_64 = V_MOV_B32_e32 0, implicit $exec
    S_BRANCH %bb.3

  bb.2:
    %0.sub1:vreg_64 = V_MOV_B32_e32 1, implicit $exec

  bb.3:
    %1:vgpr_32 = V_ADD_U32_e32 %0.sub1, %0.sub1, implicit $exec
    S_NOP 0, implicit %1
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [&](RematerializerWrapper &RW) {
    // Only %1 should be rematerializable. %0.sub0 is defined with an
    // implicit-def $m0 so the register cannot be rematerialized.
    ASSERT_EQ(RW->getNumRegs(), 1U);

    // The never read sub0 definition was moved to a fresh register, and both
    // sub1 definitions no longer read %0.
    const MachineOperand &Sub0DefMO =
        RW.MF.getBlockNumbered(0)->begin()->getOperand(0);
    EXPECT_TRUE(Sub0DefMO.isDead());
    for (unsigned MBBNum : {1, 2}) {
      const MachineOperand &Sub1DefMO =
          RW.MF.getBlockNumbered(MBBNum)->begin()->getOperand(0);
      EXPECT_NE(Sub0DefMO.getReg(), Sub1DefMO.getReg());
      EXPECT_TRUE(Sub1DefMO.isUndef());
    }
  });
}

/// The sub0 definition of %0 in bb.1 is never read in any sub-range, but its
/// value is joined by a PHI value in bb.4 (thorugh bb.2), which is read by the
/// use of sub1, a lane that is undefined along the bb.1 path. The definition
/// cannot be moved to a fresh register, since the bb.1 path would then have no
/// definition of %0. Registers depending on it are not rematerializable.
TEST_F(RematerializerTest, UnreadDefJoinedByPHI) {
  StringRef MIRBody = R"MIR(
  bb.0:
    successors: %bb.1, %bb.3
    S_CBRANCH_SCC0 %bb.3, implicit undef $scc

  bb.1:
    successors: %bb.2
    undef %0.sub0:vreg_64 = V_MOV_B32_e32 0, implicit $exec, implicit-def $m0
    S_BRANCH %bb.2

  bb.2:
    successors: %bb.4
    S_BRANCH %bb.4

  bb.3:
    undef %0.sub1:vreg_64 = V_MOV_B32_e32 1, implicit $exec

  bb.4:
    %1:vgpr_32 = V_ADD_U32_e32 %0.sub1, %0.sub1, implicit $exec
    S_NOP 0, implicit %1
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [&](RematerializerWrapper &RW) {
    // %1 depends on %0, whose unread value cannot be removed.
    ASSERT_EQ(RW->getNumRegs(), 0U);

    // The MIR is left untouched.
    const MachineOperand &Sub0DefMO =
        RW.MF.getBlockNumbered(1)->begin()->getOperand(0);
    const MachineOperand &Sub1DefMO =
        RW.MF.getBlockNumbered(3)->begin()->getOperand(0);
    EXPECT_EQ(Sub0DefMO.getReg(), Sub1DefMO.getReg());
    EXPECT_FALSE(Sub0DefMO.isDead());
  });
}

/// Checks that rollback works as expected when the rollback listener is added
/// mid-rematerializations.
TEST_F(RematerializerTest, Rollback) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %1:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 1, implicit $exec, implicit $mode

  bb.1:
    S_NOP 0, implicit %0, implicit %1

  bb.2:
    S_NOP 0, implicit %0, implicit %1
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;

    const unsigned MBB0 = 0, MBB1 = 1, MBB2 = 2;
    const RegisterIdx Cst0 = 0, Cst1 = 1;

    // Rematerialize %0 to MBB1, taking one user from the original register.
    RegisterIdx RematCst0MBB1 = RW->rematerializeToRegion(Cst0, MBB1, DRI);
    RW.addMIs(MBB1, 1).addRematRegs(1);
    ASSERT_REGION_SIZES();
    ASSERT_NUM_REMAT_REGS();

    Rollbacker Rollback;
    RW->addListener(&Rollback);

    // Rematerialize %0 to MBB2 and %1 to MBB1/MBB2; each rematerialization ends
    // up with a single user and both original registers are deleted.
    RegisterIdx RematCst0MBB2 =
        RW->rematerializeToRegion(Cst0, MBB2, DRI.clear());
    RegisterIdx RematCst1MBB1 =
        RW->rematerializeToRegion(Cst1, MBB1, DRI.clear());
    RegisterIdx RematCst1MBB2 =
        RW->rematerializeToRegion(Cst1, MBB2, DRI.clear());

    RW.removeMIs(MBB0, 2).addMIs(MBB1, 1).addMIs(MBB2, 2).addRematRegs(3);
    ASSERT_REGION_SIZES();
    ASSERT_NUM_REMAT_REGS();

    EXPECT_NO_USERS(Cst0);
    EXPECT_NO_USERS(Cst1);
    EXPECT_NUM_USERS(RematCst0MBB1, 1);
    EXPECT_NUM_USERS(RematCst0MBB2, 1);
    EXPECT_NUM_USERS(RematCst1MBB1, 1);
    EXPECT_NUM_USERS(RematCst1MBB2, 1);

    // Rollback all changes since the rollbacker was added. The first
    // rematerialization of %0 to MBB1 happened before so it is not rolled back.
    // However %0 is re-created because it was deleted after.
    Rollback.rollback(*RW);

    RW.addMIs(MBB0, 2).removeMIs(MBB1, 1).removeMIs(MBB2, 2);
    ASSERT_REGION_SIZES();
    ASSERT_NUM_REMAT_REGS();

    EXPECT_NUM_USERS(Cst0, 1);
    EXPECT_NUM_USERS(Cst1, 2);
    EXPECT_NUM_USERS(RematCst0MBB1, 1);
    EXPECT_NO_USERS(RematCst0MBB2);
    EXPECT_NO_USERS(RematCst1MBB1);
    EXPECT_NO_USERS(RematCst1MBB2);
  });
}

/// Checks that rollback re-creates MIs at correct positions for every order in
/// which adjacent registers can be deleted, including when a register's
/// re-creation position is the definition of another register deleted after
/// it.
TEST_F(RematerializerTest, RollbackInvalidInsertPos) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %1:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 1, implicit $exec, implicit $mode
    %2:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 2, implicit $exec, implicit $mode
    %3:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 3, implicit $exec, implicit $mode

  bb.1:
    S_NOP 0, implicit %0, implicit %1, implicit %2, implicit %3
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;
    Rollbacker Rollback;
    RW->addListener(&Rollback);

    const unsigned MBB0 = 0, MBB1 = 1;
    const RegisterIdx Cst0 = 0, Cst1 = 1, Cst2 = 2, Cst3 = 3;

    auto RematToMBB1 = [&](RegisterIdx RegIdx) -> void {
      // Rematerialize %RegIdx to MBB1, deleting the original register.
      RW->rematerializeToRegion(RegIdx, MBB1, DRI.clear());
      RW.moveMIs(MBB0, MBB1, 1);
      ASSERT_REGION_SIZES();
    };

    auto GetNextMI = [&](MachineInstr *MI) -> MachineInstr * {
      return &*std::next(MI->getIterator());
    };

    auto RollbackAndCheckOriginalOrder = [&]() -> void {
      // Rollback and check for correct instruction order in the original
      // defining region. The asserts on region sizes ensure that all original
      // registers were indeed deleted and will be re-created in the original
      // region.
      Rollback.rollback(*RW);
      RW.moveMIs(MBB1, MBB0, 3);
      ASSERT_REGION_SIZES();

      MachineInstr *DefCst0 = RW->getReg(Cst0).getFirstDef();
      MachineInstr *DefCst1 = RW->getReg(Cst1).getFirstDef();
      MachineInstr *DefCst2 = RW->getReg(Cst2).getFirstDef();
      MachineInstr *DefCst3 = RW->getReg(Cst3).getFirstDef();
      EXPECT_EQ(GetNextMI(DefCst0), DefCst1);
      EXPECT_EQ(GetNextMI(DefCst1), DefCst2);
      EXPECT_EQ(GetNextMI(DefCst2), DefCst3);
    };

    // Test every possible rematerialization order.

    RematToMBB1(Cst0);
    RematToMBB1(Cst1);
    RematToMBB1(Cst2);
    RollbackAndCheckOriginalOrder();

    RematToMBB1(Cst0);
    RematToMBB1(Cst2);
    RematToMBB1(Cst1);
    RollbackAndCheckOriginalOrder();

    RematToMBB1(Cst1);
    RematToMBB1(Cst0);
    RematToMBB1(Cst2);
    RollbackAndCheckOriginalOrder();

    RematToMBB1(Cst1);
    RematToMBB1(Cst2);
    RematToMBB1(Cst0);
    RollbackAndCheckOriginalOrder();

    RematToMBB1(Cst2);
    RematToMBB1(Cst0);
    RematToMBB1(Cst1);
    RollbackAndCheckOriginalOrder();

    RematToMBB1(Cst2);
    RematToMBB1(Cst1);
    RematToMBB1(Cst0);
    RollbackAndCheckOriginalOrder();
  });
}

/// Checks that rollback re-creates MIs in the correct order when the next MI
/// after a deleted one is a rematerialization of another MI.
TEST_F(RematerializerTest, RollbackNextPosIsRemat) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %1:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 1, implicit $exec, implicit $mode

  bb.1:
    %2:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 2, implicit $exec, implicit $mode
    S_NOP 0, implicit %0

  bb.2:
    %3:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 3, implicit $exec, implicit $mode
    S_NOP 0, implicit %1

  bb.3:
    S_NOP 0, implicit %2, implicit %3
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;
    Rollbacker Rollback;

    const unsigned MBB1 = 1, MBB2 = 2, MBB3 = 3;
    const RegisterIdx Cst0 = 0, Cst1 = 1, Cst2 = 2, Cst3 = 3;

    MachineInstr *Nop1 = &*std::prev(RW.MF.getBlockNumbered(1)->end());
    MachineInstr *Nop2 = &*std::prev(RW.MF.getBlockNumbered(2)->end());
    MachineInstr *Nop3 =
        &*std::prev(std::prev(RW.MF.getBlockNumbered(3)->end()));

    auto ExpectSeq = [](MachineInstr *MI, MachineInstr *ExpectedNext) {
      MachineInstr *ActualNext = &*std::next(MI->getIterator());
      EXPECT_EQ(ActualNext, ExpectedNext);
    };

    // This rematerialization is created right after %2, which is later
    // rematerialized. It is *not* recorded by the rollbacker.
    RegisterIdx RematCst0 = RW->rematerializeToRegion(Cst0, MBB1, DRI.clear());
    ExpectSeq(RW->getReg(Cst2).getFirstDef(),
              RW->getReg(RematCst0).getFirstDef());
    ExpectSeq(RW->getReg(RematCst0).getFirstDef(), Nop1);

    RW->addListener(&Rollback);

    // This rematerialization is created right after %3, which is later
    // rematerialized. It is recorded by the rollbacker.
    RegisterIdx RematCst1 = RW->rematerializeToRegion(Cst1, MBB2, DRI.clear());
    ExpectSeq(RW->getReg(Cst3).getFirstDef(),
              RW->getReg(RematCst1).getFirstDef());
    ExpectSeq(RW->getReg(RematCst1).getFirstDef(), Nop2);

    RegisterIdx RematCst2 = RW->rematerializeToRegion(Cst2, MBB3, DRI.clear());
    RegisterIdx RematCst3 = RW->rematerializeToRegion(Cst3, MBB3, DRI.clear());

    ExpectSeq(RW->getReg(RematCst2).getFirstDef(),
              RW->getReg(RematCst3).getFirstDef());
    ExpectSeq(RW->getReg(RematCst3).getFirstDef(), Nop3);

    // After rollback, %2 and %3 should be re-created at the beginning of their
    // respective original region.
    Rollback.rollback(*RW);

    // The rematerialization of %0 was not recorded so isn't rolled back, %2 is
    // re-created right before it.
    ExpectSeq(RW->getReg(Cst2).getFirstDef(),
              RW->getReg(RematCst0).getFirstDef());
    ExpectSeq(RW->getReg(RematCst0).getFirstDef(), Nop1);

    // The rematerialization of %1 was recorded so is rolled back, %3 is
    // re-created before the S_NOP in its region.
    ExpectSeq(RW->getReg(Cst3).getFirstDef(), Nop2);
  });
}

/// The rollbacker used to re-create a register at a correct IR position but an
/// incorrect rematerialization region in a situation where two successive
/// regions with no gap in-between them would see the last instruction of the
/// first region be rematerialized at the beginning of the second region. Here,
/// %cst initially in the top region would end up in the bottom region after
/// rematerialization before S_NOP and rollback, failing the last assert.
TEST_F(RematerializerTest, RollbackZeroGapRegion) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %cst:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    S_NOP 0, implicit %cst
    S_ENDPGM 0
)MIR";
  // The two regions are directly adjacent (zero gap): the first ends on the
  // S_NOP where the second (containing %cst's only user) begins.
  BuildRegionsFn BuildRegions =
      [](MachineFunction &MF,
         SmallVectorImpl<Rematerializer::RegionBoundaries> &Regions) {
        MachineBasicBlock &MBB0 = *MF.getBlockNumbered(0);
        MachineInstr *Nop = &*std::next(MBB0.begin());
        MachineInstr *EndPgm = &*std::prev(MBB0.end());
        Regions.push_back({MBB0.begin(), Nop->getIterator()});
        Regions.push_back({Nop->getIterator(), EndPgm->getIterator()});
      };

  rematerializerTest(
      MIRBody,
      [&](RematerializerWrapper &RW) {
        Rematerializer::DependencyReuseInfo DRI;
        Rollbacker Rollback;
        RW->addListener(&Rollback);

        const unsigned MBB0Top = 0, MBB0Bot = 1;
        const RegisterIdx Cst = 0;

        ASSERT_EQ(RW->getRegion(MBB0Top).second, RW->getRegion(MBB0Bot).first);
        ASSERT_REGION_SIZES();

        RegisterIdx R1 = RW->rematerializeToRegion(Cst, MBB0Bot, DRI);
        RW.removeMIs(MBB0Top, 1).addMIs(MBB0Bot, 1);
        ASSERT_REGION_SIZES();

        // Rematerialize the rematerialization in the same region. This deletes
        // %cst's re-creation position (the first rematerialization), which the
        // rollbacker re-creates before re-creating %cst.
        RW->rematerializeToRegion(R1, MBB0Bot, DRI.clear());
        ASSERT_REGION_SIZES();

        // Rolling back must leave region sizes and boundaries identical to the
        // beginning.
        Rollback.rollback(*RW);
        RW.addMIs(MBB0Top, 1).removeMIs(MBB0Bot, 1);
        ASSERT_REGION_SIZES();
        ASSERT_EQ(RW->getRegion(MBB0Top).second, RW->getRegion(MBB0Bot).first);
      },
      doNothing, BuildRegions);
}

/// Same as RollbackZeroGapRegion, but with two registers of different origins.
/// %0 is rematerialized to the bottom region first, then %1, then both are
/// rolled back.
TEST_F(RematerializerTest, RollbackZeroGapRegionTwoOrigins) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %1:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 1, implicit $exec, implicit $mode
    S_NOP 0, implicit %0, implicit %1
    S_ENDPGM 0
)MIR";
  BuildRegionsFn BuildRegions =
      [](MachineFunction &MF,
         SmallVectorImpl<Rematerializer::RegionBoundaries> &Regions) {
        MachineBasicBlock &MBB0 = *MF.getBlockNumbered(0);
        MachineInstr *Nop = &*std::next(MBB0.begin(), 2);
        MachineInstr *EndPgm = &*std::prev(MBB0.end());
        Regions.push_back({MBB0.begin(), Nop->getIterator()});
        Regions.push_back({Nop->getIterator(), EndPgm->getIterator()});
      };

  rematerializerTest(
      MIRBody,
      [&](RematerializerWrapper &RW) {
        Rematerializer::DependencyReuseInfo DRI;
        Rollbacker Rollback;
        RW->addListener(&Rollback);

        const unsigned MBB0Top = 0, MBB0Bot = 1;
        const RegisterIdx Cst0 = 0, Cst1 = 1;
        ASSERT_REGION_SIZES();

        // Rematerialize both %0 and %1 to the bottom region.
        RW->rematerializeToRegion(Cst0, MBB0Bot, DRI);
        RW.removeMIs(MBB0Top, 1).addMIs(MBB0Bot, 1);
        ASSERT_REGION_SIZES();
        RW->rematerializeToRegion(Cst1, MBB0Bot, DRI.clear());
        RW.removeMIs(MBB0Top, 1).addMIs(MBB0Bot, 1);
        ASSERT_REGION_SIZES();

        // Rolling back must leave region sizes and boundaries identical to the
        // beginning.
        Rollback.rollback(*RW);
        RW.addMIs(MBB0Top, 2).removeMIs(MBB0Bot, 2);
        ASSERT_REGION_SIZES();
        ASSERT_EQ(RW->getRegion(MBB0Top).second, RW->getRegion(MBB0Bot).first);
      },
      doNothing, BuildRegions);
}

/// %1 depends on %0. %1 is rematerialized to the bottom region with %0 reused,
/// then %0 is rematerialized to the bottom region. Rollback must re-create
/// both registers in the top region.
TEST_F(RematerializerTest, RollbackZeroGapRegionDependentOrigins) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %1:vgpr_32 = V_ADD_U32_e32 %0, %0, implicit $exec
    S_NOP 0, implicit %1
    S_ENDPGM 0
)MIR";
  BuildRegionsFn BuildRegions =
      [](MachineFunction &MF,
         SmallVectorImpl<Rematerializer::RegionBoundaries> &Regions) {
        MachineBasicBlock &MBB0 = *MF.getBlockNumbered(0);
        MachineInstr *Nop = &*std::next(MBB0.begin(), 2);
        MachineInstr *EndPgm = &*std::prev(MBB0.end());
        Regions.push_back({MBB0.begin(), Nop->getIterator()});
        Regions.push_back({Nop->getIterator(), EndPgm->getIterator()});
      };

  rematerializerTest(
      MIRBody,
      [&](RematerializerWrapper &RW) {
        Rematerializer::DependencyReuseInfo DRI;
        Rollbacker Rollback;
        RW->addListener(&Rollback);

        const unsigned MBB0Top = 0, MBB0Bot = 1;
        const RegisterIdx Cst0 = 0, Add1 = 1;
        ASSERT_REGION_SIZES();

        RW->rematerializeToRegion(Add1, MBB0Bot, DRI.reuse(Cst0));
        RW.removeMIs(MBB0Top, 1).addMIs(MBB0Bot, 1);
        ASSERT_REGION_SIZES();
        RW->rematerializeToRegion(Cst0, MBB0Bot, DRI.clear());
        RW.removeMIs(MBB0Top, 1).addMIs(MBB0Bot, 1);
        ASSERT_REGION_SIZES();

        Rollback.rollback(*RW);
        RW.addMIs(MBB0Top, 2).removeMIs(MBB0Bot, 2);
        ASSERT_REGION_SIZES();
        ASSERT_EQ(RW->getRegion(MBB0Top).second, RW->getRegion(MBB0Bot).first);
      },
      doNothing, BuildRegions);
}

/// Rematerializes a rematerialization of a register with a dependency. %1 is
/// first moved to bb.1, then from bb.1 to bb.2. The dependency is
/// rematerialized along with the register both times in the first round, and is
/// only rematerialized the first time in the second round. Rollback must
/// restore the original MIR in both cases.
TEST_F(RematerializerTest, RollbackRematOfRematWithDependency) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %1:vgpr_32 = V_ADD_U32_e32 %0, %0, implicit $exec
    S_NOP 0

  bb.1:
    S_NOP 0

  bb.2:
    S_NOP 0, implicit %1
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;
    Rollbacker Rollback;
    RW->addListener(&Rollback);

    const unsigned MBB1 = 1, MBB2 = 2;
    const RegisterIdx Cst0 = 0, Add1 = 1;
    MachineInstr &NopMBB1 = *RW.MF.getBlockNumbered(MBB1)->begin();
    MachineInstr &NopMBB2 = *RW.MF.getBlockNumbered(MBB2)->begin();

    auto CheckRollbackRestoresOriginalState = [&]() {
      Rollback.rollback(*RW);
      // Region sizes were never updated so this checks that all regions have
      // the same number of instructions as in the beginning.
      ASSERT_REGION_SIZES();
      EXPECT_TRUE(RW->getReg(Cst0).isAlive());
      EXPECT_TRUE(RW->getReg(Add1).isAlive());
      EXPECT_EQ(RW->getReg(Add1).Dependencies[0], Cst0);
    };

    // Rematerialize %1 to MBB1 then to MBB2 along with its dependency both
    // times.
    RegisterIdx RematAdd1 =
        RW->rematerializeToPos(Add1, MBB1, NopMBB1.getIterator(), DRI.clear());
    RW->transferUser(Add1, RematAdd1, MBB2, NopMBB2);

    RegisterIdx RematCst0 = RW->getReg(RematAdd1).Dependencies[0];
    RW->rematerializeToRegion(RematAdd1, MBB2, DRI.clear());
    CheckRollbackRestoresOriginalState();

    // Rematerialize %1 to MBB1 along with its dependency then to MBB2 without
    // its dependency, which stays in MBB1.
    RematAdd1 =
        RW->rematerializeToPos(Add1, MBB1, NopMBB1.getIterator(), DRI.clear());
    RW->transferUser(Add1, RematAdd1, MBB2, NopMBB2);
    RematCst0 = RW->getReg(RematAdd1).Dependencies[0];
    RW->rematerializeToRegion(RematAdd1, MBB2, DRI.clear().reuse(RematCst0));
    CheckRollbackRestoresOriginalState();
  });
}

/// Rematerializing %0 to bb.1 makes original register %1 depend on a
/// rematerialization of %0, and deletes %0. %1 is then rematerialized to bb.2,
/// reusing its dependency in the first round and rematerializing it in the
/// second round (which deletes the first rematerialization of %0). Rollback
/// must make %1 depend on %0 again in both cases.
TEST_F(RematerializerTest, RollbackOrigDependsOnRemat) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    S_NOP 0

  bb.1:
    %1:vgpr_32 = V_ADD_U32_e32 %0, %0, implicit $exec
    S_NOP 0

  bb.2:
    S_NOP 0, implicit %1
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;
    Rollbacker Rollback;
    RW->addListener(&Rollback);

    const unsigned MBB1 = 1, MBB2 = 2;
    const RegisterIdx Cst0 = 0, Add1 = 1;

    auto CheckRollbackRestoresOriginalState = [&]() {
      Rollback.rollback(*RW);
      // Region sizes were never updated so this checks that all regions have
      // the same number of instructions as in the beginning.
      ASSERT_REGION_SIZES();
      EXPECT_TRUE(RW->getReg(Cst0).isAlive());
      EXPECT_TRUE(RW->getReg(Add1).isAlive());
      EXPECT_EQ(RW->getReg(Add1).Dependencies[0], Cst0);
    };

    // Rematerialize %0 to MBB1, then %1 to MBB2 re-using the rematerialization
    // of %0.
    RegisterIdx RematCst0 = RW->rematerializeToRegion(Cst0, MBB1, DRI.clear());
    RW->rematerializeToRegion(Add1, MBB2, DRI.clear().reuse(RematCst0));
    CheckRollbackRestoresOriginalState();

    // Rematerialize %0 to MBB1, then %1 to MBB2 along with the
    // rematerialization of %0.
    RematCst0 = RW->rematerializeToRegion(Cst0, MBB1, DRI.clear());
    RW->rematerializeToRegion(Add1, MBB2, DRI.clear());
    CheckRollbackRestoresOriginalState();
  });
}

/// %0 is a dependency of both %1 and %2. %1 is rematerialized to bb.1 along
/// with %0, then %2 is rematerialized to bb.1 using the rematerialization of %0
/// created for %1, deleting %0. Rollback must make both %1 and %2 depend on %0
/// again.
TEST_F(RematerializerTest, RollbackSharedDependency) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %1:vgpr_32 = V_ADD_U32_e32 %0, %0, implicit $exec
    %2:vgpr_32 = V_ADD_U32_e32 %0, %0, implicit $exec
    S_NOP 0

  bb.1:
    S_NOP 0, implicit %1, implicit %2
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;
    Rollbacker Rollback;
    RW->addListener(&Rollback);

    const unsigned MBB1 = 1;
    const RegisterIdx Cst0 = 0, Add1 = 1, Add2 = 2;

    // Rematerialize %0 and %1 to MBB1. %0 is still used by %2 so it is not
    // deleted.
    RegisterIdx RematAdd1 = RW->rematerializeToRegion(Add1, MBB1, DRI.clear());
    RegisterIdx RematCst0 = RW->getReg(RematAdd1).Dependencies[0];
    // Rematerialize %2 to MBB1. %2's rematerialization uses the existing
    // rematerialization of %0, so %0 loses its last user and is deleted.
    RW->rematerializeToRegion(Add2, MBB1,
                              DRI.clear().useRemat(Cst0, RematCst0));

    Rollback.rollback(*RW);
    ASSERT_REGION_SIZES();
    EXPECT_TRUE(RW->getReg(Cst0).isAlive());
    EXPECT_TRUE(RW->getReg(Add1).isAlive());
    EXPECT_TRUE(RW->getReg(Add2).isAlive());
    EXPECT_EQ(RW->getReg(Add1).Dependencies[0], Cst0);
    EXPECT_EQ(RW->getReg(Add2).Dependencies[0], Cst0);
  });
}

/// Region upper bounds are exclusive and may be non-terminator MIs. The
/// rematerializer used to consider them part of the region they bound, making
/// registers they define rematerializable. Rematerializing such a register
/// would delete the region's upper bound, which was never updated.
TEST_F(RematerializerTest, RegionEndNotRematerializable) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %split:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 1, implicit $exec, implicit $mode
    %1:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 2, implicit $exec, implicit $mode

  bb.1:
    S_NOP 0, implicit %0, implicit %1, implicit %split
    S_ENDPGM 0
)MIR";

  // %split's defining MI splits bb.0 into two regions.
  BuildRegionsFn BuildRegions =
      [&](MachineFunction &MF,
          SmallVectorImpl<Rematerializer::RegionBoundaries> &Regions) {
        MachineBasicBlock::iterator MBB0Start = MF.getBlockNumbered(0)->begin();
        MachineBasicBlock::iterator MBB1Start = MF.getBlockNumbered(1)->begin();
        MachineBasicBlock::iterator SplitDef = std::next(MBB0Start);
        Regions.push_back({MBB0Start, SplitDef});
        Regions.push_back({std::next(SplitDef), MF.getBlockNumbered(0)->end()});
        Regions.push_back({MBB1Start, std::next(MBB1Start)});
      };

  rematerializerTest(
      MIRBody,
      [&](RematerializerWrapper &RW) {
        Rematerializer::DependencyReuseInfo DRI;
        const unsigned MBB0Top = 0, MBB0Bot = 1, MBB1 = 2;
        const RegisterIdx Cst0 = 0, Cst1 = 1;

        MachineBasicBlock::iterator SplitDef =
            std::next(RW.MF.getBlockNumbered(0)->begin());

        // %split is defined at the upper bound of the first region, so it is
        // not part of any region and must not be rematerializable.
        ASSERT_EQ(RW->getNumRegs(), 2U);
        ASSERT_EQ(RW->getRegion(MBB0Top).second, SplitDef);
        ASSERT_REGION_SIZES();

        // Rematerializing the other registers empties both regions in bb.0.
        // The first region must still be bounded by %split's defining MI.
        RW->rematerializeToRegion(Cst0, MBB1, DRI);
        RW->rematerializeToRegion(Cst1, MBB1, DRI.clear());
        RW.moveMIs(MBB0Top, MBB1, 1).moveMIs(MBB0Bot, MBB1, 1);
        ASSERT_EQ(RW->getRegion(MBB0Top).second, SplitDef);
        ASSERT_REGION_SIZES();
      },
      /*PreRemat=*/doNothing, BuildRegions);
}

/// Checks that never read definitions which are excluded from regions are
/// sanitized as well, without affecting region boundaries.
TEST_F(RematerializerTest, UnreadDefOutsideRegions) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %cst:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    undef %multidef.sub0:vreg_64 = IMPLICIT_DEF
    %multidef.sub1:vreg_64 = IMPLICIT_DEF
    %add:vgpr_32 = V_ADD_U32_e32 %multidef.sub0, %multidef.sub0, implicit $exec

  bb.1:
    S_NOP 0, implicit %cst, implicit %add
    S_ENDPGM 0
)MIR";
  MachineInstr *Sub1Def = nullptr, *Sub0Def = nullptr;
  ProcessMIRFn PreRemat = [&](MachineFunction &MF, LiveIntervals &LIS) {
    MachineBasicBlock &MBB0 = *MF.getBlockNumbered(0);
    Sub0Def = &*std::next(MBB0.begin());
    Sub1Def = &*std::next(Sub0Def->getIterator());

    // Flip %multidef's subdefinition order (see UnreadSubRegDef), making the
    // sub1 definition never read.
    moveMIAndAdjustLiveness(Sub0Def->getIterator(), *Sub1Def, LIS);
  };
  // The never read sub1 definition of %multidef splits bb.0 into two regions
  // and is excluded from both.
  BuildRegionsFn BuildRegions =
      [&](MachineFunction &MF,
          SmallVectorImpl<Rematerializer::RegionBoundaries> &Regions) {
        MachineBasicBlock &MBB0 = *MF.getBlockNumbered(0);
        MachineBasicBlock &MBB1 = *MF.getBlockNumbered(1);
        Regions.push_back({MBB0.begin(), Sub1Def->getIterator()});
        Regions.push_back({std::next(Sub1Def->getIterator()), MBB0.end()});
        Regions.push_back({MBB1.begin(), std::prev(MBB1.end())});
      };

  rematerializerTest(
      MIRBody,
      [&](RematerializerWrapper &RW) {
        Rematerializer::DependencyReuseInfo DRI;
        const unsigned MBB0Top = 0, MBB0Bot = 1, MBB1 = 2;
        const RegisterIdx Add = 1;

        // Only %cst and %add are rematerializable.
        ASSERT_EQ(RW->getNumRegs(), 2U);
        EXPECT_NE(Sub1Def->getOperand(0).getReg(),
                  Sub0Def->getOperand(0).getReg());
        EXPECT_TRUE(Sub1Def->getOperand(0).isDead());

        // Rematerializing %add to bb.1 leaves the sub1 definition in place.
        RW->rematerializeToRegion(Add, MBB1, DRI);
        RW.moveMIs(MBB0Bot, MBB1, 1);
        EXPECT_EQ(RW->getRegion(MBB0Top).second, Sub1Def->getIterator());
        EXPECT_EQ(RW->getRegion(MBB0Bot).first, Sub0Def->getIterator());
        ASSERT_REGION_SIZES();
      },
      PreRemat, BuildRegions);
}

/// Rematerializing a register to a position before the current start of a
/// region must also recede the directly adjacent, preceding region's upper
/// bound to the exact same new position, not one instruction further back.
TEST_F(RematerializerTest, ZeroGapRegionRematRecedesBound) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %cst:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode
    %keep:vgpr_32 = V_ADD_U32_e32 %cst, %cst, implicit $exec
    S_NOP 0, implicit %keep
    S_ENDPGM 0
)MIR";
  // The two regions are directly adjacent: the first ends exactly where the
  // second (containing %keep's definition) begins.
  BuildRegionsFn BuildRegions =
      [](MachineFunction &MF,
         SmallVectorImpl<Rematerializer::RegionBoundaries> &Regions) {
        MachineBasicBlock &MBB0 = *MF.getBlockNumbered(0);
        MachineInstr *Keep = &*std::next(MBB0.begin());
        MachineInstr *EndPgm = &*std::prev(MBB0.end());
        Regions.push_back({MBB0.begin(), Keep->getIterator()});
        Regions.push_back({Keep->getIterator(), EndPgm->getIterator()});
      };

  rematerializerTest(
      MIRBody,
      [&](RematerializerWrapper &RW) {
        Rematerializer::DependencyReuseInfo DRI;
        const unsigned MBB0Top = 0, MBB0Bot = 1;
        const RegisterIdx Cst = 0;

        ASSERT_EQ(RW->getRegion(MBB0Top).second, RW->getRegion(MBB0Bot).first);
        ASSERT_REGION_SIZES();

        // Rematerializing %cst to the second region inserts the new copy
        // right before %keep, i.e. exactly at the shared boundary. The first
        // region loses its only (now dead) instruction, and the second
        // region's lower bound recedes to the new copy. The first region's
        // upper bound must recede to the exact same position, not any
        // further back, or it will wrongly exclude its own remaining content.
        RW->rematerializeToRegion(Cst, MBB0Bot, DRI);
        RW.removeMIs(MBB0Top, 1).addMIs(MBB0Bot, 1);
        ASSERT_EQ(RW->getRegion(MBB0Top).second, RW->getRegion(MBB0Bot).first);
        ASSERT_REGION_SIZES();
      },
      doNothing, BuildRegions);
}

/// The rematerializer used to not recede the beginning of a region that starts
/// with a debug instruction when rematerializing right before it. Consequently,
/// the rematerialized definition of %0 would not be part of the MBB1 region and
/// last assert would fail.
TEST_F(RematerializerTest, RecedeRegionBeginBeforeDebug) {
  StringRef MIRBody = R"MIR(
  bb.0:
    %0:vgpr_32 = nofpexcept V_CVT_I32_F64_e32 0, implicit $exec, implicit $mode

  bb.1:
    DBG_PHI $vgpr0, 1
    S_NOP 0, implicit %0
    S_ENDPGM 0
)MIR";
  rematerializerTest(MIRBody, [](RematerializerWrapper &RW) {
    Rematerializer::DependencyReuseInfo DRI;

    const unsigned MBB1 = 1;
    const RegisterIdx Cst0 = 0;
    ASSERT_EQ(RW->getNumRegs(), 1U);
    ASSERT_REGION_SIZES();

    MachineBasicBlock::iterator StartMBB1 = RW->getRegion(MBB1).first;
    EXPECT_TRUE(StartMBB1->isDebugInstr());
    RW->rematerializeToPos(Cst0, MBB1, StartMBB1, DRI);
    RW.addMIs(MBB1, 1);
    ASSERT_REGION_SIZES();
  });
}
