//===--- unittests/CodeGen/TestAsmPrinter.cpp -------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TestAsmPrinter.h"
#include "llvm/CodeGen/AsmPrinter.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Target/TargetLoweringObjectFile.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Triple.h"

using namespace llvm;
using ::testing::StrictMock;

// Note: a non-const reference argument cannot be passed through
// testing::StrictMock, thus, we pass a pointer and dereference it here.
MockMCStreamer::MockMCStreamer(MCContext *Ctx) : MCStreamer(*Ctx) {}

MockMCStreamer::~MockMCStreamer() = default;

TestAsmPrinter::TestAsmPrinter() = default;

TestAsmPrinter::~TestAsmPrinter() = default;

llvm::Expected<std::unique_ptr<TestAsmPrinter>>
TestAsmPrinter::create(const std::string &TripleStr, uint16_t DwarfVersion,
                       dwarf::DwarfFormat DwarfFormat,
                       raw_pwrite_stream *ObjectOS) {
  std::string ErrorStr;
  Triple TT(TripleStr);
  const Target *TheTarget = TargetRegistry::lookupTarget(TT, ErrorStr);
  if (!TheTarget)
    return std::unique_ptr<TestAsmPrinter>();

  std::unique_ptr<TestAsmPrinter> TestPrinter(new TestAsmPrinter);
  if (llvm::Error E = TestPrinter->init(TheTarget, TripleStr, DwarfVersion,
                                        DwarfFormat, ObjectOS))
    return std::move(E);

  return std::move(TestPrinter);
}

// Note:: based on dwarfgen::Generator::init() from
// llvm/unittests/DebugInfo/DWARF/DwarfGenerator.cpp
llvm::Error TestAsmPrinter::init(const Target *TheTarget, StringRef TripleName,
                                 uint16_t DwarfVersion,
                                 dwarf::DwarfFormat DwarfFormat,
                                 raw_pwrite_stream *ObjectOS) {
  Triple TheTriple(TripleName);
  TM.reset(TheTarget->createTargetMachine(TheTriple, "", "", TargetOptions(),
                                          std::nullopt));
  if (!TM)
    return make_error<StringError>("no target machine for target " + TripleName,
                                   inconvertibleErrorCode());

  MC.reset(new MCContext(TheTriple, TM->getMCAsmInfo(), TM->getMCRegisterInfo(),
                         TM->getMCSubtargetInfo()));
  M = std::make_unique<Module>("TestAsmPrinter", Context);
  TM->getObjFileLowering()->initialize(*MC, *TM, *M);
  MC->setObjectFileInfo(TM->getObjFileLowering());

  std::unique_ptr<MCStreamer> Streamer;
  if (ObjectOS) {
    Expected<std::unique_ptr<MCStreamer>> ObjectStreamer = TM->createMCStreamer(
        *ObjectOS, /*DwoOut=*/nullptr, CodeGenFileType::ObjectFile, *MC);
    if (!ObjectStreamer)
      return ObjectStreamer.takeError();
    Streamer = std::move(*ObjectStreamer);
  } else {
    MS = new StrictMock<MockMCStreamer>(MC.get());
    Streamer.reset(MS);
  }

  Asm.reset(TheTarget->createAsmPrinter(*TM, std::move(Streamer)));
  if (!Asm)
    return make_error<StringError>("no asm printer for target " + TripleName,
                                   inconvertibleErrorCode());

  // Set the DWARF version correctly on all classes that we use.
  MC->setDwarfVersion(DwarfVersion);
  Asm->setDwarfVersion(DwarfVersion);

  // Set the DWARF format.
  MC->setDwarfFormat(DwarfFormat);

  return Error::success();
}

void TestAsmPrinter::setDwarfUsesRelocationsAcrossSections(bool Enable) {
  Asm->setDwarfUsesRelocationsAcrossSections(Enable);
}
