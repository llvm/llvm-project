//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RuntimeLibcalls.h"
#include "PredicateExpanderDag.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TableGen/Error.h"

using namespace llvm;

std::string AvailabilityPredicate::lowerCondDag(const Record *Owner,
                                                const Init *Val,
                                                bool ParenIfBinOp) {
  // Leaf: a LibcallPredicate whose Cond is a C++ boolean over `TT`.
  auto EmitLeaf = [&](const Init &Leaf, bool Paren, raw_ostream &OS) -> bool {
    const auto *DI = dyn_cast<DefInit>(&Leaf);
    if (!DI || !DI->getDef()->isSubClassOf("LibcallPredicate"))
      PrintFatalError(Owner, "predicate dag leaf '" + Leaf.getAsString() +
                                 "' is not a LibcallPredicate");
    // The condition may use operators with lower precedence than && and ||.
    StringRef Cond = DI->getDef()->getValueAsString("Cond");
    if (Paren)
      OS << '(' << Cond << ')';
    else
      OS << Cond;
    return false;
  };

  std::string Result;
  raw_string_ostream OS(Result);
  emitPredicateDag(Owner, *Val, ParenIfBinOp, OS, EmitLeaf);
  return Result;
}

bool RuntimeLibcallImpl::isEmittable(const Record *Def) {
  if (!Def->isSubClassOf("LongDoubleLibcallImpl")) {
    const Record *Provides = Def->getValueAsOptionalDef("Provides");
    return !Provides || Provides->getValueAsBit("Emittable");
  }

  bool Emittable =
      Def->getValueAsDef("ProvidesF80")->getValueAsBit("Emittable");
  for (StringRef Field : {"ProvidesF128", "ProvidesPPCF128"}) {
    if (Def->getValueAsDef(Field)->getValueAsBit("Emittable") != Emittable) {
      PrintFatalError(Def,
                      "long double libcall impl provides both emittable and "
                      "non-emittable libcalls");
    }
  }

  return Emittable;
}

RuntimeLibcalls::RuntimeLibcalls(const RecordKeeper &Records) {
  SmallVector<const Record *, 1024> AllRuntimeLibcalls(
      Records.getAllDerivedDefinitions("RuntimeLibcall"));

  // Number the emittable libcalls first, so tables which only
  // track emittable libcalls do not need entries for the rest.
  std::stable_partition(
      AllRuntimeLibcalls.begin(), AllRuntimeLibcalls.end(),
      [](const Record *Def) { return Def->getValueAsBit("Emittable"); });

  RuntimeLibcallDefList.reserve(AllRuntimeLibcalls.size());

  // RTLIB::UNKNOWN_LIBCALL is 0.
  size_t CallTypeEnumVal = 1;
  for (const Record *RuntimeLibcallDef : AllRuntimeLibcalls) {
    RuntimeLibcallDefList.emplace_back(RuntimeLibcallDef, CallTypeEnumVal++);
    Def2RuntimeLibcall[RuntimeLibcallDef] = &RuntimeLibcallDefList.back();
    if (RuntimeLibcallDefList.back().isEmittable())
      ++NumEmittableLibcalls;
  }

  for (RuntimeLibcall &LibCall : RuntimeLibcallDefList) {
    const Record *Def = LibCall.getDef();
    Def2RuntimeLibcall[Def] = &LibCall;

    if (!Def->isSubClassOf("MaskedRuntimeLibcall"))
      continue;

    const Record *UnmaskedDef = Def->getValueAsDef("Unmasked");
    if (UnmaskedDef->getValueAsBit("Emittable") != LibCall.isEmittable()) {
      PrintError(Def, "masked libcall and its unmasked libcall must both be "
                      "emittable, or neither");
      PrintFatalNote(UnmaskedDef, "unmasked libcall defined here");
    }
  }

  ArrayRef<const Record *> AllRuntimeLibcallImplsRaw =
      Records.getAllDerivedDefinitions("RuntimeLibcallImpl");

  SmallVector<const Record *, 1024> AllRuntimeLibcallImpls(
      AllRuntimeLibcallImplsRaw);

  // Sort the emittable implementations first, then by libcall impl name and
  // finally by the enum name.
  DenseMap<const Record *, bool> IsEmittable;
  for (const Record *Def : AllRuntimeLibcallImpls)
    IsEmittable[Def] = RuntimeLibcallImpl::isEmittable(Def);

  sort(AllRuntimeLibcallImpls, [&](const Record *A, const Record *B) {
    return std::tuple(!IsEmittable.at(A),
                      A->getValueAsString("LibCallFuncName"), A->getName()) <
           std::tuple(!IsEmittable.at(B),
                      B->getValueAsString("LibCallFuncName"), B->getName());
  });

  RuntimeLibcallImplDefList.reserve(AllRuntimeLibcallImpls.size());

  StringMap<const Record *> EmittableNames;
  size_t LibCallImplEnumVal = 1;
  for (const Record *LibCallImplDef : AllRuntimeLibcallImpls) {
    RuntimeLibcallImplDefList.emplace_back(LibCallImplDef, Def2RuntimeLibcall,
                                           LibCallImplEnumVal++);

    const RuntimeLibcallImpl &LibCallImpl = RuntimeLibcallImplDefList.back();
    Def2RuntimeLibcallImpl[LibCallImplDef] = &LibCallImpl;

    // The lookup by name finds a single run of implementations, so one name
    // cannot be split between the emittable and other implementations.
    StringRef FuncName = LibCallImpl.getLibcallFuncName();
    if (IsEmittable.at(LibCallImplDef)) {
      ++NumEmittableLibcallImpls;
      EmittableNames.try_emplace(FuncName, LibCallImplDef);
    } else if (const Record *EmittableDef = EmittableNames.lookup(FuncName)) {
      PrintError(LibCallImplDef, "function '" + FuncName +
                                     "' has both emittable and non-emittable "
                                     "libcall implementations");
      PrintFatalNote(EmittableDef, "emittable implementation defined here");
    }
  }

  FuncArgTypeList = Records.getAllDerivedDefinitions("FuncArgType");
}

void LibcallPredicateExpander::expand(SetTheory &ST, const Record *Def,
                                      SetTheory::RecSet &Elts) {
  assert(Def->isSubClassOf("LibcallImpls"));

  SetTheory::RecSet TmpElts;

  ST.evaluate(Def->getValueInit("MemberList"), TmpElts, Def->getLoc());

  Elts.insert(TmpElts.begin(), TmpElts.end());

  AvailabilityPredicate AP(Def->getValueAsDef("AvailabilityPredicate"));
  const Record *CCClass = Def->getValueAsOptionalDef("CallingConv");

  // This is assuming we aren't conditionally applying a calling convention to
  // some subsets, and not another, but this doesn't appear to be used.

  for (const Record *LibcallImplDef : TmpElts) {
    const RuntimeLibcallImpl *LibcallImpl =
        Libcalls.getRuntimeLibcallImpl(LibcallImplDef);
    if (!LibcallImpl)
      continue;
    if (!AP.isAlwaysAvailable() || CCClass) {
      auto [It, Inserted] = Func2Preds.insert({LibcallImpl, {{}, CCClass}});
      if (!Inserted) {
        PrintError(
            Def,
            "combining nested libcall set predicates currently unhandled: '" +
                LibcallImpl->getLibcallFuncName() + "'");
      }

      It->second.first.push_back(AP.getDef());
      It->second.second = CCClass;
    }
  }
}
