//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "benchmark/benchmark.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrAnalysis.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCObjectFileInfo.h"
#include "llvm/MC/MCParser/MCAsmParser.h"
#include "llvm/MC/MCParser/MCTargetAsmParser.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/MCA/Context.h"
#include "llvm/MCA/CustomBehaviour.h"
#include "llvm/MCA/InstrBuilder.h"
#include "llvm/MCA/Pipeline.h"
#include "llvm/MCA/SourceMgr.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/Triple.h"
#include <memory>
#include <mutex>
#include <string>

using namespace llvm;

namespace {

class MCInstCollectorStreamer : public MCStreamer {
  SmallVectorImpl<MCInst> &Insts;

public:
  MCInstCollectorStreamer(MCContext &Ctx, SmallVectorImpl<MCInst> &Insts)
      : MCStreamer(Ctx), Insts(Insts) {}

  void emitInstruction(const MCInst &Inst,
                       const MCSubtargetInfo &STI) override {
    Insts.push_back(Inst);
  }

  bool emitSymbolAttribute(MCSymbol *, MCSymbolAttr) override { return true; }
  void emitCommonSymbol(MCSymbol *, uint64_t, Align) override {}
  void emitZerofill(MCSection *, MCSymbol *, uint64_t, Align, SMLoc) override {}
};

struct MCABenchContext {
  const Target *TheTarget = nullptr;
  MCTargetOptions MCOptions;
  std::unique_ptr<MCSubtargetInfo> STI;
  std::unique_ptr<MCRegisterInfo> MRI;
  std::unique_ptr<MCAsmInfo> MAI;
  std::unique_ptr<MCInstrInfo> MCII;
  std::unique_ptr<MCInstrAnalysis> MCIA;
  std::unique_ptr<mca::InstrumentManager> IM;
  std::unique_ptr<mca::InstrBuilder> IB;

  MCABenchContext(StringRef TripleStr, StringRef CPU, StringRef Features = "") {
    static std::once_flag InitFlag;
    std::call_once(InitFlag, []() {
      LLVMInitializeX86TargetInfo();
      LLVMInitializeX86TargetMC();
      LLVMInitializeX86AsmParser();
    });

    Triple TheTriple(TripleStr);
    std::string Error;
    TheTarget = TargetRegistry::lookupTarget(TheTriple, Error);
    assert(TheTarget && "expected a valid target");

    STI.reset(TheTarget->createMCSubtargetInfo(TheTriple, CPU, Features));
    MRI.reset(TheTarget->createMCRegInfo(TheTriple));
    MAI.reset(TheTarget->createMCAsmInfo(*MRI, TheTriple, MCOptions));
    MCII.reset(TheTarget->createMCInstrInfo());
    MCIA.reset(TheTarget->createMCInstrAnalysis(MCII.get()));
    IM = std::make_unique<mca::InstrumentManager>(*STI, *MCII,
                                                  /*EnableInstruments=*/false);
    IB = std::make_unique<mca::InstrBuilder>(*STI, *MCII, *MRI, MCIA.get(), *IM,
                                             /*CallLatency=*/100);
  }

  SmallVector<MCInst> parseAssembly(StringRef Asm) const {
    SourceMgr SrcMgr;
    SrcMgr.AddNewSourceBuffer(MemoryBuffer::getMemBuffer(Asm), SMLoc());

    MCContext Ctx(STI->getTargetTriple(), *MAI, *MRI, *STI, &SrcMgr);
    std::unique_ptr<MCObjectFileInfo> MOFI(
        TheTarget->createMCObjectFileInfo(Ctx, /*PIC=*/false));
    Ctx.setObjectFileInfo(MOFI.get());

    SmallVector<MCInst> Insts;
    MCInstCollectorStreamer Streamer(Ctx, Insts);
    std::unique_ptr<MCAsmParser> Parser(
        createMCAsmParser(SrcMgr, Ctx, Streamer, *MAI));
    std::unique_ptr<MCTargetAsmParser> TAP(
        TheTarget->createMCAsmParser(*STI, *Parser, *MCII));
    Parser->setTargetParser(*TAP);
    Parser->Run(/*NoInitialTextSection=*/false);
    return Insts;
  }

  SmallVector<std::unique_ptr<mca::Instruction>>
  lowerInstructions(ArrayRef<MCInst> MCInsts) {
    SmallVector<std::unique_ptr<mca::Instruction>> LoweredInsts;
    LoweredInsts.reserve(MCInsts.size());
    for (const MCInst &MCI : MCInsts) {
      Expected<std::unique_ptr<mca::Instruction>> Inst =
          IB->createInstruction(MCI, {});
      assert(static_cast<bool>(Inst) && "expected a valid MCA instruction");
      LoweredInsts.push_back(std::move(*Inst));
    }
    return LoweredInsts;
  }
};

// Loop body designed to sufficiently exercise the main MCA hardware units.
constexpr StringRef MixedKernelAsm = R"(
  movq  (%rdi,%rcx,8), %rax
  movq  8(%rdi,%rcx,8), %rdx
  movq  %rax, %r8
  imulq %rsi, %rax
  imulq %rsi, %rdx
  addq  %r8, %r9
  xorq  %r10, %r10
  leaq  (%rax,%rdx,4), %r11
  addq  %r11, %r9
  movq  %r9, (%r12,%rcx,8)
  vmovupd (%r13,%rcx,8), %ymm0
  vfmadd231pd (%r14,%rcx,8), %ymm1, %ymm0
  vaddpd %ymm0, %ymm2, %ymm2
  vmovupd %ymm2, (%r15,%rcx,8)
  addq  $4, %rcx
  cmpq  %rbx, %rcx
)";

} // namespace

static void BM_CircularSourceMgr(benchmark::State &State) {
  const unsigned Iterations = State.range(0);
  MCABenchContext Ctx("x86_64-unknown-unknown", "znver4");
  SmallVector<MCInst> MCInsts = Ctx.parseAssembly(MixedKernelAsm);
  SmallVector<std::unique_ptr<mca::Instruction>> LoweredInsts =
      Ctx.lowerInstructions(MCInsts);

  mca::PipelineOptions PO(/*MicroOpQueue=*/0, /*DecoderThroughput=*/0,
                          /*DispatchWidth=*/0, /*RegisterFileSize=*/0,
                          /*LoadQueueSize=*/0, /*StoreQueueSize=*/0,
                          /*AssumeNoAlias=*/true,
                          /*EnableBottleneckAnalysis=*/false);

  for (auto _ : State) {
    mca::CircularSourceMgr SM(LoweredInsts, Iterations);
    mca::CustomBehaviour CB(*Ctx.STI, SM, *Ctx.MCII);
    mca::Context MCA(*Ctx.MRI, *Ctx.STI);
    std::unique_ptr<mca::Pipeline> P = MCA.createDefaultPipeline(PO, SM, CB);
    Expected<unsigned> Cycles = P->run();
    assert(static_cast<bool>(Cycles) && "expected error-free simulation");
    benchmark::DoNotOptimize(*Cycles);
  }

  State.SetItemsProcessed(static_cast<int64_t>(State.iterations()) *
                          Iterations * LoweredInsts.size());
}

BENCHMARK(BM_CircularSourceMgr)->Arg(100)->Arg(1000);

BENCHMARK_MAIN();
