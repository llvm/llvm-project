//===------------------------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_UTILS_TABLEGEN_COMMON_RUNTIMELIBCALLS_H
#define LLVM_UTILS_TABLEGEN_COMMON_RUNTIMELIBCALLS_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TableGen/Record.h"
#include "llvm/TableGen/SetTheory.h"

namespace llvm {

class AvailabilityPredicate {
  const Record *TheDef;
  std::string PredicateString;

public:
  AvailabilityPredicate(const Record *Def) : TheDef(Def) {
    if (!TheDef)
      return;
    // An unset CondDag means the libcall is always available.
    if (const RecordVal *RV = TheDef->getValue("CondDag")) {
      if (const auto *Dag = dyn_cast_or_null<DagInit>(RV->getValue());
          Dag && !isa<UnsetInit>(Dag->getOperator()))
        PredicateString = lowerCondDag(TheDef, Dag);
    }
  }

  const Record *getDef() const { return TheDef; }

  bool isAlwaysAvailable() const { return PredicateString.empty(); }

  void emitIf(raw_ostream &OS) const {
    OS << "if (" << PredicateString << ") {\n";
  }

  void emitEndIf(raw_ostream &OS) const { OS << "}\n"; }

  void emitTableVariableNameSuffix(raw_ostream &OS) const {
    if (TheDef)
      OS << '_' << TheDef->getName();
  }

private:
  // Lower a (all_of/any_of/not <LibcallPredicate>...) dag to a C++ boolean
  // expression.
  static std::string lowerCondDag(const Record *Owner, const Init *Val,
                                  bool ParenIfBinOp = false);
};

class RuntimeLibcalls;
class RuntimeLibcallImpl;

/// Used to apply predicates to nested sets of libcalls.
struct LibcallPredicateExpander : SetTheory::Expander {
  const RuntimeLibcalls &Libcalls;
  DenseMap<const RuntimeLibcallImpl *,
           std::pair<std::vector<const Record *>, const Record *>> &Func2Preds;

  LibcallPredicateExpander(
      const RuntimeLibcalls &Libcalls,
      DenseMap<const RuntimeLibcallImpl *,
               std::pair<std::vector<const Record *>, const Record *>>
          &Func2Preds)
      : Libcalls(Libcalls), Func2Preds(Func2Preds) {}

  void expand(SetTheory &ST, const Record *Def,
              SetTheory::RecSet &Elts) override;
};

class RuntimeLibcall {
  const Record *TheDef = nullptr;
  const size_t EnumVal;

public:
  RuntimeLibcall() = delete;
  RuntimeLibcall(const Record *Def, size_t EnumVal)
      : TheDef(Def), EnumVal(EnumVal) {
    assert(Def);
  }

  ~RuntimeLibcall() { assert(TheDef); }

  const Record *getDef() const { return TheDef; }

  StringRef getName() const { return TheDef->getName(); }

  size_t getEnumVal() const { return EnumVal; }

  /// Return true if the compiler may introduce a reference to this libcall, as
  /// opposed to only recognizing it.
  bool isEmittable() const { return TheDef->getValueAsBit("Emittable"); }

  void emitEnumEntry(raw_ostream &OS) const {
    OS << "RTLIB::" << TheDef->getValueAsString("Name");
  }
};

class RuntimeLibcallImpl {
  const Record *TheDef;
  const RuntimeLibcall *Provides = nullptr;
  const RuntimeLibcall *ProvidesF80 = nullptr;
  const RuntimeLibcall *ProvidesF128 = nullptr;
  const RuntimeLibcall *ProvidesPPCF128 = nullptr;
  const size_t EnumVal;
  const bool Emittable;

public:
  RuntimeLibcallImpl(
      const Record *Def,
      const DenseMap<const Record *, const RuntimeLibcall *> &ProvideMap,
      size_t EnumVal)
      : TheDef(Def), EnumVal(EnumVal), Emittable(isEmittable(Def)) {
    if (const Record *ProvidesDef = Def->getValueAsOptionalDef("Provides"))
      Provides = ProvideMap.lookup(ProvidesDef);

    if (Def->isSubClassOf("LongDoubleLibcallImpl")) {
      ProvidesF80 = ProvideMap.lookup(Def->getValueAsDef("ProvidesF80"));
      ProvidesF128 = ProvideMap.lookup(Def->getValueAsDef("ProvidesF128"));
      ProvidesPPCF128 =
          ProvideMap.lookup(Def->getValueAsDef("ProvidesPPCF128"));
    }
  }

  /// Return true if the compiler may introduce a reference to the symbol
  /// defined by \p Def, which is the case if the libcall it provides is
  /// emittable.
  static bool isEmittable(const Record *Def);

  ~RuntimeLibcallImpl() = default;

  const Record *getDef() const { return TheDef; }

  StringRef getName() const { return TheDef->getName(); }

  size_t getEnumVal() const { return EnumVal; }

  const RuntimeLibcall *getProvides() const { return Provides; }

  bool isEmittable() const { return Emittable; }

  bool isLongDouble() const { return ProvidesF80 != nullptr; }

  const RuntimeLibcall *getProvidesF80() const { return ProvidesF80; }
  const RuntimeLibcall *getProvidesF128() const { return ProvidesF128; }
  const RuntimeLibcall *getProvidesPPCF128() const { return ProvidesPPCF128; }

  StringRef getLibcallFuncName() const {
    return TheDef->getValueAsString("LibCallFuncName");
  }

  void emitEnumEntry(raw_ostream &OS) const {
    OS << (isEmittable() ? "RTLIB::impl_" : "RTLIB::sym_") << this->getName();
  }
};

struct LibcallsWithCC {
  std::vector<const RuntimeLibcallImpl *> LibcallImpls;
  const Record *CallingConv = nullptr;
};

class RuntimeLibcalls {
private:
  DenseMap<const Record *, const RuntimeLibcall *> Def2RuntimeLibcall;
  DenseMap<const Record *, const RuntimeLibcallImpl *> Def2RuntimeLibcallImpl;

  std::vector<RuntimeLibcall> RuntimeLibcallDefList;
  std::vector<RuntimeLibcallImpl> RuntimeLibcallImplDefList;

  std::vector<const Record *> FuncArgTypeList;

  size_t NumEmittableLibcalls = 0;
  size_t NumEmittableLibcallImpls = 0;

public:
  RuntimeLibcalls(const RecordKeeper &Records);

  /// All libcalls in enum order; the emittable libcalls are first.
  ArrayRef<RuntimeLibcall> getRuntimeLibcallDefList() const {
    return RuntimeLibcallDefList;
  }

  size_t getNumEmittableLibcalls() const { return NumEmittableLibcalls; }

  /// All libcall implementations in enum order; the emittable
  /// implementations are first.
  ArrayRef<RuntimeLibcallImpl> getRuntimeLibcallImplDefList() const {
    return RuntimeLibcallImplDefList;
  }

  /// The implementations the compiler may introduce a reference to.
  ArrayRef<RuntimeLibcallImpl> getEmittableImpls() const {
    return getRuntimeLibcallImplDefList().take_front(NumEmittableLibcallImpls);
  }

  const RuntimeLibcall *getRuntimeLibcall(const Record *Def) const {
    return Def2RuntimeLibcall.lookup(Def);
  }

  const RuntimeLibcallImpl *getRuntimeLibcallImpl(const Record *Def) const {
    return Def2RuntimeLibcallImpl.lookup(Def);
  }

  ArrayRef<const Record *> getFuncArgTypeList() const {
    return FuncArgTypeList;
  }
};

} // namespace llvm

#endif // LLVM_UTILS_TABLEGEN_COMMON_RUNTIMELIBCALLS_H
