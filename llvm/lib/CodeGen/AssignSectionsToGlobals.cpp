//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// For each global which doesn't have a section, set its section to the
/// default as computed by the backend. For LTO with a linker script, this is
/// used by the linker before LTO runs to compute the output sections for each
/// global.
///
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/AssignSectionsToGlobals.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSectionELF.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Target/TargetLoweringObjectFile.h"
#include "llvm/Target/TargetMachine.h"

#define DEBUG_TYPE "assign-sections-globals"

using namespace llvm;

namespace {

class AssignSections {
public:
  bool run(Module &M, TargetMachine *TM, MCContext *MCCtx);

private:
  TargetMachine *TM;
  Module *M;

  MCContext *MCCtx;
  StringRef getDefaultSectionNameForGlobal(const GlobalObject &GO);
};

} // namespace

StringRef
AssignSections::getDefaultSectionNameForGlobal(const GlobalObject &GO) {
  TargetLoweringObjectFile &TLOF = *TM->getObjFileLowering();

  SectionKind GVKind = TLOF.getKindForGlobal(&GO, *TM);

  auto Section = static_cast<const MCSectionELF *>(
      TLOF.SectionForGlobal(&GO, GVKind, *TM));

  if (Section)
    return Section->getName();
  else
    return "";
}

bool AssignSections::run(Module &Mod, TargetMachine *TMIn, MCContext *MCCtxIn) {
  M = &Mod;
  TM = TMIn;
  MCCtx = MCCtxIn;

  if (!TM)
    return false;

  if (Mod.global_empty() && Mod.empty())
    return false;

  // We currently only support ELF for LTO with linker scripts.
  const Triple TT(Mod.getTargetTriple());
  if (!TT.isOSBinFormatELF())
    return false;

  // Initialize the target so we can query sections. MCCtx is owned by the
  // pass, so it remains valid after this run returns while later pipeline
  // passes may reuse the target's object-file lowering.
  MCCtx->setObjectFileInfo(TM->getObjFileLowering());
  TM->getObjFileLowering()->initialize(*MCCtx, *TM, Mod);

  // Iterate over objects, and assign sections
  for (GlobalObject &GO : M->global_objects()) {
    if (GO.isDeclarationForLinker() || GO.hasSection() ||
        GO.hasCommonLinkage() || GO.getName().starts_with("llvm.") ||
        GO.hasMetadata(LLVMContext::MD_type))
      continue;

    GO.setSection(getDefaultSectionNameForGlobal(GO));
  }

  return true;
}

PreservedAnalyses AssignSectionsToGlobalsPass::run(Module &M,
                                                   ModuleAnalysisManager &MAM) {
  if (TM && !Context)
    Context = std::make_unique<MCContext>(
        Triple(M.getTargetTriple()), TM->getMCAsmInfo(),
        TM->getMCRegisterInfo(), TM->getMCSubtargetInfo());

  AssignSections O;

  if (O.run(M, TM, Context.get()))
    return PreservedAnalyses::none();

  return PreservedAnalyses::all();
}

AssignSectionsToGlobalsPass::AssignSectionsToGlobalsPass(
    AssignSectionsToGlobalsPass &&) = default;

AssignSectionsToGlobalsPass::~AssignSectionsToGlobalsPass() = default;
