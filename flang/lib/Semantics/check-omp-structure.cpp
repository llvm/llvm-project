//===-- lib/Semantics/check-omp-structure.cpp -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "check-omp-structure.h"

#include "check-directive-structure.h"
#include "definable.h"
#include "resolve-names-utils.h"

#include "flang/Common/idioms.h"
#include "flang/Common/indirection.h"
#include "flang/Common/visit.h"
#include "flang/Evaluate/fold.h"
#include "flang/Evaluate/shape.h"
#include "flang/Evaluate/tools.h"
#include "flang/Evaluate/type.h"
#include "flang/Parser/char-block.h"
#include "flang/Parser/characters.h"
#include "flang/Parser/message.h"
#include "flang/Parser/openmp-utils.h"
#include "flang/Parser/parse-tree-visitor.h"
#include "flang/Parser/parse-tree.h"
#include "flang/Parser/tools.h"
#include "flang/Semantics/expression.h"
#include "flang/Semantics/openmp-directive-sets.h"
#include "flang/Semantics/openmp-modifiers.h"
#include "flang/Semantics/openmp-utils.h"
#include "flang/Semantics/scope.h"
#include "flang/Semantics/semantics.h"
#include "flang/Semantics/symbol.h"
#include "flang/Semantics/tools.h"
#include "flang/Semantics/type.h"
#include "flang/Support/Fortran-features.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Frontend/OpenMP/OMP.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <list>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

namespace Fortran::semantics {

using namespace Fortran::semantics::omp;
using namespace Fortran::parser::omp;

template <>
void IterateOverMembers(const llvm::omp::Clauses &set,
    std::function<void(llvm::omp::Clause)> visitor) {
  for (llvm::omp::Clause c : set) {
    visitor(c);
  }
}

static const parser::Name *GetBaseName(const parser::DataRef &dataRef);

static bool ContainsStructureComponent(const parser::DataRef &dataRef) {
  return common::visit(
      common::visitors{
          [](const parser::Name &) { return false; },
          [](const common::Indirection<parser::StructureComponent> &) {
            return true;
          },
          [](const common::Indirection<parser::ArrayElement> &x) {
            return ContainsStructureComponent(x.value().Base());
          },
          [](const common::Indirection<parser::CoindexedNamedObject> &x) {
            return ContainsStructureComponent(
                std::get<parser::DataRef>(x.value().t));
          },
      },
      dataRef.u);
}

static bool ContainsStructureComponent(const parser::OmpObject &object) {
  if (const auto *designator{GetDesignatorFromObj(object)}) {
    return common::visit(common::visitors{
                             [](const parser::DataRef &dataRef) {
                               return ContainsStructureComponent(dataRef);
                             },
                             [](const parser::Substring &substring) {
                               return ContainsStructureComponent(
                                   std::get<parser::DataRef>(substring.t));
                             },
                         },
        designator->u);
  }
  return false;
}

static const parser::Name *GetBaseName(const parser::DataRef &dataRef) {
  return common::visit(
      common::visitors{
          [](const parser::Name &name) { return &name; },
          [](const common::Indirection<parser::StructureComponent> &x) {
            return GetBaseName(x.value().Base());
          },
          [](const common::Indirection<parser::ArrayElement> &x) {
            return GetBaseName(x.value().Base());
          },
          [](const common::Indirection<parser::CoindexedNamedObject> &x) {
            return GetBaseName(std::get<parser::DataRef>(x.value().t));
          },
      },
      dataRef.u);
}

static const Symbol *GetBaseObjectSymbol(const parser::OmpObject &object) {
  if (const parser::Name *name{GetCommonBlockFromObj(object)}) {
    return name->symbol ? &name->symbol->GetUltimate() : nullptr;
  }

  if (const parser::Designator *designator{GetDesignatorFromObj(object)}) {
    const parser::Name *name{common::visit(
        common::visitors{
            [](const parser::DataRef &dataRef) { return GetBaseName(dataRef); },
            [](const parser::Substring &substring) {
              return GetBaseName(std::get<parser::DataRef>(substring.t));
            },
        },
        designator->u)};
    return name && name->symbol ? &name->symbol->GetUltimate() : nullptr;
  }

  return nullptr;
}

static bool HasCloseMapModifier(const parser::OmpMapClause &clause) {
  const auto &modifiers{OmpGetModifiers(clause)};
  if (OmpGetUniqueModifier<parser::OmpCloseModifier>(modifiers)) {
    return true;
  }

  for (const parser::OmpMapTypeModifier *modifier :
      OmpGetRepeatableModifier<parser::OmpMapTypeModifier>(modifiers))
    if (modifier->v == parser::OmpMapTypeModifier::Value::Close) {
      return true;
    }

  return false;
}

OmpStructureChecker::OmpStructureChecker(SemanticsContext &context)
    : DirectiveStructureChecker(context,
#define GEN_FLANG_DIRECTIVE_CLAUSE_MAP
#include "llvm/Frontend/OpenMP/OMP.inc"
      ) {
  scopeStack_.push_back(&context.globalScope());
}

void OmpStructureChecker::Enter(const parser::ProgramUnit &) { //
  ClearLabels();
  declareVariantPairs_.clear();
  warnedNonDeclareTargetDeviceUseSymbols_.clear();
  // A REQUIRES directive with unified_address, unified_shared_memory, or
  // reverse_offload must appear lexically before any device construct or
  // device routine is scoped to a program unit.
  deviceConstructFound_ = false;
}

void OmpStructureChecker::Leave(const parser::ProgramUnit &) {
  if (!metadirectiveLoopVariants_.empty()) {
    // A declaration-only unit (module, submodule, or block data) has no
    // execution part to follow the metadirective, so its loop-associated
    // variants were never validated. A subprogram validates them while
    // scanning the execution part, leaving none pending here.
    CheckMetadirectiveVariantsWithoutLoop();
  }
}

void OmpStructureChecker::Enter(const parser::MainProgram &x) {
  using StatementProgramStmt = parser::Statement<parser::ProgramStmt>;
  if (auto &stmt{std::get<std::optional<StatementProgramStmt>>(x.t)}) {
    scopeStack_.push_back(stmt->statement.v.symbol->scope());
  } else {
    for (const Scope &scope : context_.globalScope().children()) {
      // There can only be one main program.
      if (scope.kind() == Scope::Kind::MainProgram) {
        scopeStack_.push_back(&scope);
        break;
      }
    }
  }
}

void OmpStructureChecker::Leave(const parser::MainProgram &x) {
  scopeStack_.pop_back();
}

void OmpStructureChecker::Enter(const parser::BlockData &x) {
  // The BLOCK DATA name is optional, so we need to look for the
  // corresponding scope in the global scope.
  auto &stmt{std::get<parser::Statement<parser::BlockDataStmt>>(x.t)};
  if (auto &name{stmt.statement.v}) {
    scopeStack_.push_back(name->symbol->scope());
  } else {
    for (const Scope &scope : context_.globalScope().children()) {
      if (scope.kind() == Scope::Kind::BlockData) {
        if (auto *s{scope.symbol()}; !s || s->name().empty()) {
          scopeStack_.push_back(&scope);
          break;
        }
      }
    }
  }
}

void OmpStructureChecker::Leave(const parser::BlockData &x) {
  scopeStack_.pop_back();
}

void OmpStructureChecker::Enter(const parser::Module &x) {
  auto &stmt{std::get<parser::Statement<parser::ModuleStmt>>(x.t)};
  const Symbol *sym{stmt.statement.v.symbol};
  scopeStack_.push_back(sym->scope());
}

void OmpStructureChecker::Leave(const parser::Module &x) {
  scopeStack_.pop_back();
}

void OmpStructureChecker::Enter(const parser::Submodule &x) {
  auto &stmt{std::get<parser::Statement<parser::SubmoduleStmt>>(x.t)};
  const Symbol *sym{std::get<parser::Name>(stmt.statement.t).symbol};
  scopeStack_.push_back(sym->scope());
}

void OmpStructureChecker::Leave(const parser::Submodule &x) {
  scopeStack_.pop_back();
}

// Function/subroutine subprogram nodes don't appear in INTERFACEs, but
// the subprogram/end statements do.
void OmpStructureChecker::Enter(const parser::SubroutineStmt &x) {
  const Symbol *sym{std::get<parser::Name>(x.t).symbol};
  scopeStack_.push_back(sym->scope());
}

void OmpStructureChecker::CheckTempDescriptorMappings() {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  for (const auto &[symbol, source] : tempDescriptorEnterMaps_) {
    if (tempDescriptorExitMaps_.find(symbol) == tempDescriptorExitMaps_.end()) {
      parser::Message *message{nullptr};
      if (symbol->owner().IsDerivedType() && IsAllocatable(*symbol)) {
        // A component's descriptor belongs to the containing object and can
        // be released from another scope.
        message = context_.Warn(common::UsageWarning::OpenMPUsage, source,
            "Mapping allocatable component '%s' may leave its descriptor mapped when only the allocated storage is released"_warn_en_US,
            source);
        if (message) {
          message->Attach(source,
              "A TARGET EXIT DATA through a nonallocatable assumed-shape dummy does not identify the original descriptor; release the component directly or through an ALLOCATABLE dummy"_en_US);
        }
      } else {
        message = context_.Warn(common::UsageWarning::OpenMPUsage, source,
            "The map of '%s' may include a descriptor that is created locally. Mapping this descriptor without an appropriate TARGET EXIT DATA in the same scope may result in the device retaining an invalid descriptor reference"_warn_en_US,
            symbol->name());
      }
      if (message && version >= 60) {
        message->Attach(source,
            "Use the 'ref_ptee' map modifier to map only the data"_en_US);
      }
    }
  }
  tempDescriptorEnterMaps_.clear();
  tempDescriptorExitMaps_.clear();
}

void OmpStructureChecker::Enter(const parser::EndSubroutineStmt &x) {
  CheckTempDescriptorMappings();
  scopeStack_.pop_back();
}

void OmpStructureChecker::Enter(const parser::FunctionStmt &x) {
  const Symbol *sym{std::get<parser::Name>(x.t).symbol};
  scopeStack_.push_back(sym->scope());
}

void OmpStructureChecker::Enter(const parser::EndFunctionStmt &x) {
  CheckTempDescriptorMappings();
  scopeStack_.pop_back();
}

void OmpStructureChecker::Enter(const parser::MpSubprogramStmt &x) {
  const Symbol *sym{x.v.symbol};
  scopeStack_.push_back(sym->scope());
}

void OmpStructureChecker::Enter(const parser::EndMpSubprogramStmt &x) {
  CheckTempDescriptorMappings();
  scopeStack_.pop_back();
}

void OmpStructureChecker::BeginMetadirectiveVariantScope() {
  metadirectiveVariantScopeStarts_.push_back(metadirectiveLoopVariants_.size());
}

void OmpStructureChecker::EndMetadirectiveVariantScope() {
  CHECK(!metadirectiveVariantScopeStarts_.empty());
  std::size_t firstVariant{metadirectiveVariantScopeStarts_.back()};
  metadirectiveVariantScopeStarts_.pop_back();
  if (firstVariant < metadirectiveLoopVariants_.size()) {
    // Diagnose variants that were recorded in this scope but not consumed by
    // one of its executable constructs, preserving variants from an enclosing
    // scope.
    CheckMetadirectiveVariantsWithoutLoop(firstVariant);
  }
}

void OmpStructureChecker::Enter(const parser::Block &) {
  BeginMetadirectiveVariantScope();
}

void OmpStructureChecker::Leave(const parser::Block &) {
  EndMetadirectiveVariantScope();
}

void OmpStructureChecker::Enter(const parser::BlockConstruct &x) {
  BeginMetadirectiveVariantScope();
  auto &endBlockStmt{std::get<parser::Statement<parser::EndBlockStmt>>(x.t)};
  scopeStack_.push_back(&context_.FindScope(endBlockStmt.source));
}

void OmpStructureChecker::Leave(const parser::BlockConstruct &x) {
  EndMetadirectiveVariantScope();
  scopeStack_.pop_back();
}

void OmpStructureChecker::Enter(const parser::InternalSubprogram &) {
  ClearLabels();
}

void OmpStructureChecker::Enter(const parser::ModuleSubprogram &) {
  ClearLabels();
}

void OmpStructureChecker::Enter(const parser::ModuleSubprogramPart &) {
  if (!metadirectiveLoopVariants_.empty()) {
    // The enclosing module or submodule has no execution part. Diagnose its
    // pending loop-associated variants before a contained procedure starts a
    // new specification part and resets the worklist.
    CheckMetadirectiveVariantsWithoutLoop();
  }
}

void OmpStructureChecker::Enter(const parser::InterfaceBody &) {
  BeginMetadirectiveVariantScope();
}

void OmpStructureChecker::Leave(const parser::InterfaceBody &) {
  EndMetadirectiveVariantScope();
}

void OmpStructureChecker::Enter(const parser::SpecificationPart &specPart) {
  // Clear pending metadirective loop variants at the start of a program unit.
  // An empty partStack_ marks the unit's top-level specification part, so a
  // nested one such as an interface body does not reset them.
  if (partStack_.empty()) {
    metadirectiveLoopVariants_.clear();
  }
  partStack_.push_back(PartKind::SpecificationPart);

  using UseStmts =
      std::list<parser::Statement<common::Indirection<parser::UseStmt>>>;
  using ImportStmts =
      std::list<parser::Statement<common::Indirection<parser::ImportStmt>>>;
  if (!std::get<UseStmts>(specPart.t).empty() ||
      !std::get<ImportStmts>(specPart.t).empty() ||
      llvm::any_of(std::get<parser::ImplicitPart>(specPart.t).v,
          [](const parser::ImplicitPartStmt &stmt) {
            return parser::Unwrap<parser::ImplicitStmt>(stmt) != nullptr;
          })) {
    for (const auto &directive :
        std::get<std::list<parser::OpenMPDeclarativeConstruct>>(specPart.t)) {
      if (const auto *assumes{
              parser::Unwrap<parser::OmpAssumesDirective>(directive)}) {
        context_.Say(assumes->v.DirName().source,
            "ASSUMES directive must appear after all USE, IMPORT, and IMPLICIT statements"_err_en_US);
      }
    }
  }
}

void OmpStructureChecker::Leave(const parser::SpecificationPart &) {
  partStack_.pop_back();
}

void OmpStructureChecker::Enter(const parser::ExecutionPart &) {
  partStack_.push_back(PartKind::ExecutionPart);
}

void OmpStructureChecker::Leave(const parser::ExecutionPart &) {
  if (!metadirectiveLoopVariants_.empty()) {
    // No loop nest followed the metadirective in this execution part, so its
    // loop-associated variants were never validated.
    CheckMetadirectiveVariantsWithoutLoop();
  }
  partStack_.pop_back();
}

// 'OmpWorkshareBlockChecker' is used to check the validity of the assignment
// statements and the expressions enclosed in an OpenMP Workshare construct
class OmpWorkshareBlockChecker {
public:
  OmpWorkshareBlockChecker(SemanticsContext &context, parser::CharBlock source)
      : context_{context}, source_{source} {}

  template <typename T> bool Pre(const T &) { return true; }
  template <typename T> void Post(const T &) {}

  bool Pre(const parser::AssignmentStmt &assignment) {
    const auto &var{std::get<parser::Variable>(assignment.t)};
    const auto &expr{std::get<parser::Expr>(assignment.t)};
    const auto *lhs{GetExpr(context_, var)};
    const auto *rhs{GetExpr(context_, expr)};
    if (lhs && rhs) {
      Tristate isDefined{semantics::IsDefinedAssignment(
          lhs->GetType(), lhs->Rank(), rhs->GetType(), rhs->Rank())};
      if (isDefined == Tristate::Yes) {
        context_.Say(expr.source,
            "Defined assignment statement is not "
            "allowed in a WORKSHARE construct"_err_en_US);
      }
    }
    return true;
  }

  bool Pre(const parser::Expr &expr) {
    if (const auto *e{GetExpr(context_, expr)}) {
      for (const Symbol &symbol : evaluate::CollectSymbols(*e)) {
        const Symbol &root{GetAssociationRoot(symbol)};
        if (IsFunction(root)) {
          std::string attrs{""};
          if (!IsElementalProcedure(root)) {
            attrs = " non-ELEMENTAL";
          }
          if (root.attrs().test(Attr::IMPURE)) {
            if (attrs != "") {
              attrs = "," + attrs;
            }
            attrs = " IMPURE" + attrs;
          }
          if (attrs != "") {
            context_.Say(expr.source,
                "User defined%s function '%s' is not allowed in a "
                "WORKSHARE construct"_err_en_US,
                attrs, root.name());
          }
        }
      }
    }
    return false;
  }

private:
  SemanticsContext &context_;
  parser::CharBlock source_;
};

// 'OmpWorkdistributeBlockChecker' is used to check the validity of the
// assignment statements and the expressions enclosed in an OpenMP
// WORKDISTRIBUTE construct
class OmpWorkdistributeBlockChecker {
public:
  OmpWorkdistributeBlockChecker(
      SemanticsContext &context, parser::CharBlock source)
      : context_{context}, source_{source} {}

  template <typename T> bool Pre(const T &) { return true; }
  template <typename T> void Post(const T &) {}

  bool Pre(const parser::AssignmentStmt &assignment) {
    const auto &var{std::get<parser::Variable>(assignment.t)};
    const auto &expr{std::get<parser::Expr>(assignment.t)};
    const auto *lhs{GetExpr(context_, var)};
    const auto *rhs{GetExpr(context_, expr)};
    if (lhs && rhs) {
      Tristate isDefined{semantics::IsDefinedAssignment(
          lhs->GetType(), lhs->Rank(), rhs->GetType(), rhs->Rank())};
      if (isDefined == Tristate::Yes) {
        context_.Say(expr.source,
            "Defined assignment statement is not allowed in a WORKDISTRIBUTE construct"_err_en_US);
      }
    }
    return true;
  }

  bool Pre(const parser::Expr &expr) {
    if (const auto *e{GetExpr(context_, expr)}) {
      if (!e)
        return false;
      for (const Symbol &symbol : evaluate::CollectSymbols(*e)) {
        const Symbol &root{GetAssociationRoot(symbol)};
        if (IsFunction(root)) {
          std::vector<std::string> attrs;
          if (!IsElementalProcedure(root)) {
            attrs.push_back("non-ELEMENTAL");
          }
          if (root.attrs().test(Attr::IMPURE)) {
            attrs.push_back("IMPURE");
          }
          std::string attrsStr =
              attrs.empty() ? "" : " " + llvm::join(attrs, ", ");
          context_.Say(expr.source,
              "User defined%s function '%s' is not allowed in a WORKDISTRIBUTE construct"_err_en_US,
              attrsStr, root.name());
        }
      }
    }
    return false;
  }

private:
  SemanticsContext &context_;
  parser::CharBlock source_;
};

// `OmpUnitedTaskDesignatorChecker` is used to check if the designator
// can appear within the TASK construct
class OmpUnitedTaskDesignatorChecker {
public:
  OmpUnitedTaskDesignatorChecker(SemanticsContext &context)
      : context_{context} {}

  template <typename T> bool Pre(const T &) { return true; }
  template <typename T> void Post(const T &) {}

  bool Pre(const parser::Name &name) {
    if (name.symbol->test(Symbol::Flag::OmpThreadprivate)) {
      // OpenMP 5.2: 5.2 threadprivate directive restriction
      context_.Say(name.source,
          "A THREADPRIVATE variable `%s` cannot appear in an UNTIED TASK region"_err_en_US,
          name.source);
    }
    return true;
  }

private:
  SemanticsContext &context_;
};

class OmpIteratorReferenceChecker {
public:
  explicit OmpIteratorReferenceChecker(
      const UnorderedSymbolSet &iteratorSymbols)
      : iteratorSymbols_{iteratorSymbols} {}

  template <typename T> bool Pre(const T &) { return !found_; }
  template <typename T> void Post(const T &) {}

  bool Pre(const parser::Name &name) {
    if (name.symbol && iteratorSymbols_.count(name.symbol->GetUltimate()) != 0)
      found_ = true;
    return !found_;
  }

  bool found() const { return found_; }

private:
  const UnorderedSymbolSet &iteratorSymbols_;
  bool found_{false};
};

bool OmpStructureChecker::InExecutionPart() const {
  return !partStack_.empty() && partStack_.back() == PartKind::ExecutionPart;
}

bool OmpStructureChecker::InSpecificationPart() const {
  return !partStack_.empty() &&
      partStack_.back() == PartKind::SpecificationPart;
}

bool OmpStructureChecker::IsAllowedClause(llvm::omp::Clause clauseId) {
  // Do not do clause checks while processing METADIRECTIVE.
  if (GetDirectiveNest(ContextSelectorNest) > 0) {
    return true;
  }
  return IsClauseAllowedOnDirective(clauseId, GetContext().directive,
      context_.langOptions().getOpenMPVersion(), &context_);
}

void OmpStructureChecker::AnalyzeObject(const parser::OmpObject &object) {
  if (GetCommonBlockFromObj(object) ||
      std::holds_alternative<parser::OmpObject::Invalid>(object.u)) {
    // Do not analyze common block names. The analyzer will flag an error
    // on those.
    return;
  }
  if (auto *symbol{GetObjectSymbol(object, /*ultimate=*/true)}) {
    // Eliminate certain kinds of symbols before running the analyzer to
    // avoid confusing error messages. The analyzer assumes that the context
    // of the object use is an expression, and some diagnostics are tailored
    // to that.
    if (symbol->has<DerivedTypeDetails>() || symbol->has<MiscDetails>()) {
      // Type names, construct names, etc.
      return;
    }
    if (auto *typeSpec{symbol->GetType()}) {
      if (typeSpec->category() == DeclTypeSpec::Category::Character) {
        // Don't pass character objects to the analyzer, it can emit somewhat
        // cryptic errors (e.g. "'obj' is not an array"). Substrings are
        // checked elsewhere in OmpStructureChecker.
        return;
      }
    }
  }

  evaluate::ExpressionAnalyzer ea{context_};
  auto restore{ea.AllowWholeAssumedSizeArray(true)};
  common::visit( //
      common::visitors{
          [&](auto &&s) { ea.Analyze(s); },
          [&](const parser::OmpLocator &x) {
            if (auto *ref{std::get_if<parser::FunctionReference>(&x.u)}) {
              ea.Analyze(*ref);
            }
          },
          [&](const parser::OmpObject::Invalid &) {},
      },
      object.u);
}

void OmpStructureChecker::AnalyzeSubstring(const parser::OmpObject &object) {
  const auto *designator{GetDesignatorFromObj(object)};
  if (!designator) {
    return;
  }
  if (const auto *array{GetArrayElementFromObj(object)}) {
    // Scalar character substrings can be parsed as array elements, including
    // scalar components of array-valued parents.
    const auto *symbol{GetObjectSymbol(object, /*ultimate=*/true)};
    if (!symbol || symbol->Rank() != 0 || IsProcedure(*symbol) ||
        IsStmtFunction(*symbol) || !symbol->GetType() ||
        symbol->GetType()->category() != DeclTypeSpec::Category::Character) {
      return;
    }
    // CheckArraySection already diagnoses substring strides. Do not emit
    // another diagnostic for the same error.
    if (llvm::any_of(array->Subscripts(), [](const auto &subscript) {
          const auto *triplet{
              std::get_if<parser::SubscriptTriplet>(&subscript.u)};
          return triplet && std::get<2>(triplet->t).has_value();
        })) {
      return;
    }
  } else if (!std::holds_alternative<parser::Substring>(designator->u)) {
    return;
  }
  // Keep diagnostics, and only rewrite the parse tree after clause-specific
  // checks that distinguish ArrayElement from Substring have completed.
  evaluate::ExpressionAnalyzer ea{context_};
  ea.Analyze(*designator);
}

const parser::OpenMPConstruct *
OmpStructureChecker::GetCurrentConstruct() const {
  for (const LoopOrConstruct &c : llvm::reverse(constructStack_)) {
    if (auto *omp{std::get_if<const parser::OpenMPConstruct *>(&c)}) {
      return *omp;
    }
  }
  return nullptr;
}

void OmpStructureChecker::CheckSourceLabel(const parser::Label &label) {
  // Get the context to check if the statement causing a jump to the 'label' is
  // in an enclosing OpenMP construct
  const parser::OpenMPConstruct *thisConstruct{GetCurrentConstruct()};
  sourceLabels_.emplace(
      label, std::make_pair(currentStatementSource_, thisConstruct));
  // Check if the statement with 'label' to which a jump is being introduced
  // has already been encountered
  auto it{targetLabels_.find(label)};
  if (it != targetLabels_.end()) {
    // Check if both the statement with 'label' and the statement that causes a
    // jump to the 'label' are in the same block.
    CheckLabelContext(currentStatementSource_, it->second.first, thisConstruct,
        it->second.second);
  }
}

// Check for invalid branch into or out of OpenMP structured blocks
void OmpStructureChecker::CheckLabelContext(const parser::CharBlock source,
    const parser::CharBlock target, const parser::OpenMPConstruct *srcOmp,
    const parser::OpenMPConstruct *tgtOmp) {
  auto isSameOrIncludes = [&](const parser::OpenMPConstruct *lhs,
                              const parser::OpenMPConstruct *rhs) -> bool {
    assert(lhs && "Expecting first argument");
    if (!rhs) {
      return false;
    }
    if (lhs == rhs) {
      return true;
    }

    auto getSource{[](const parser::OpenMPConstruct &c) -> parser::CharBlock {
      std::optional<parser::CharBlock> src{parser::GetSource(c)};
      assert(src.has_value() && "OpenMPConstruct should have source");
      return *src;
    }};

    return getSource(*lhs).Contains(getSource(*rhs));
  };

  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  if (tgtOmp && !isSameOrIncludes(tgtOmp, srcOmp)) {
    parser::OmpDirectiveName name{GetOmpDirectiveName(*tgtOmp)};
    context_
        .Say(source, "invalid branch into an OpenMP structured block"_err_en_US)
        .Attach(target, "In the enclosing %s directive branched into"_en_US,
            parser::omp::GetUpperName(name.v, version));
  }
  if (srcOmp && !isSameOrIncludes(srcOmp, tgtOmp)) {
    parser::OmpDirectiveName name{GetOmpDirectiveName(*srcOmp)};
    context_
        .Say(source,
            "invalid branch leaving an OpenMP structured block"_err_en_US)
        .Attach(target, "Outside the enclosing %s directive"_en_US,
            parser::omp::GetUpperName(name.v, version));
  }
}

// Keep track of labels in the statements that causes jumps to target labels
void OmpStructureChecker::Leave(const parser::GotoStmt &x) {
  CheckSourceLabel(x.v);
}

void OmpStructureChecker::Leave(const parser::ComputedGotoStmt &x) {
  for (auto &label : std::get<std::list<parser::Label>>(x.t)) {
    CheckSourceLabel(label);
  }
}

void OmpStructureChecker::Leave(const parser::ArithmeticIfStmt &x) {
  CheckSourceLabel(std::get<1>(x.t));
  CheckSourceLabel(std::get<2>(x.t));
  CheckSourceLabel(std::get<3>(x.t));
}

void OmpStructureChecker::Leave(const parser::AssignedGotoStmt &x) {
  for (auto &label : std::get<std::list<parser::Label>>(x.t)) {
    CheckSourceLabel(label);
  }
}

void OmpStructureChecker::Leave(const parser::AltReturnSpec &x) {
  CheckSourceLabel(x.v);
}

void OmpStructureChecker::Leave(const parser::ErrLabel &x) {
  CheckSourceLabel(x.v);
}

void OmpStructureChecker::Leave(const parser::EndLabel &x) {
  CheckSourceLabel(x.v);
}

void OmpStructureChecker::Leave(const parser::EorLabel &x) {
  CheckSourceLabel(x.v);
}

void OmpStructureChecker::ClearLabels() {
  sourceLabels_.clear();
  targetLabels_.clear();
}

bool OmpStructureChecker::IsCloselyNestedRegion(
    const llvm::omp::Directives &set) {
  // Definition of close nesting:
  //
  // `A region nested inside another region with no parallel region nested
  // between them`
  //
  // Examples:
  //   non-parallel construct 1
  //    non-parallel construct 2
  //      parallel construct
  //        construct 3
  // In the above example, construct 3 is NOT closely nested inside construct 1
  // or 2
  //
  //   non-parallel construct 1
  //    non-parallel construct 2
  //        construct 3
  // In the above example, construct 3 is closely nested inside BOTH construct 1
  // and 2
  //
  // Algorithm:
  // Starting from the parent context, Check in a bottom-up fashion, each level
  // of the context stack. If we have a match for one of the (supplied)
  // violating directives, `close nesting` is satisfied. If no match is there in
  // the entire stack, `close nesting` is not satisfied. If at any level, a
  // `parallel` region is found, `close nesting` is not satisfied.

  if (CurrentDirectiveIsNested()) {
    int index = dirContext_.size() - 2;
    while (index != -1) {
      if (set.test(dirContext_[index].directive)) {
        return true;
      } else if (llvm::omp::allParallelSet.test(dirContext_[index].directive)) {
        return false;
      }
      index--;
    }
  }
  return false;
}

bool OmpStructureChecker::IsNestedInDirective(llvm::omp::Directive directive) {
  if (dirContext_.size() >= 1) {
    for (size_t i = dirContext_.size() - 1; i > 0; --i) {
      if (dirContext_[i - 1].directive == directive) {
        return true;
      }
    }
  }
  return false;
}

static const WithOmpDeclarative *GetOmpDeclarative(const Symbol &symbol) {
  const Symbol &ultimate{symbol.GetUltimate()};
  return common::visit(
      [&](const auto &details) -> const WithOmpDeclarative * {
        using TypeD = llvm::remove_cvref_t<decltype(details)>;
        if constexpr (std::is_base_of_v<WithOmpDeclarative, TypeD>) {
          return &static_cast<const WithOmpDeclarative &>(details);
        } else {
          return nullptr;
        }
      },
      ultimate.details());
}

static bool IsDeclareTarget(const Symbol &symbol) {
  const Symbol &ultimate{symbol.GetUltimate()};
  const WithOmpDeclarative *ompDecl{GetOmpDeclarative(ultimate)};
  return ultimate.test(Symbol::Flag::OmpDeclareTarget) ||
      (ompDecl && ompDecl->ompDeclTarget().count() != 0);
}

static bool IsHostOnlyDeclareTarget(const Symbol &symbol) {
  const WithOmpDeclarative *ompDecl{GetOmpDeclarative(symbol)};
  if (!ompDecl) {
    return false;
  }
  if (const auto &deviceType{ompDecl->ompDeclTargetDeviceType()}) {
    return *deviceType == common::OmpDeviceType::Host;
  }
  return false;
}

bool OmpStructureChecker::InTargetRegion() {
  if (IsNestedInDirective(llvm::omp::Directive::OMPD_target)) {
    // Return true even for device_type(host).
    return true;
  }
  for (const Scope *scope : llvm::reverse(scopeStack_)) {
    if (const auto *symbol{scope->symbol()}) {
      if (symbol->test(Symbol::Flag::OmpDeclareTarget)) {
        return true;
      }
    }
  }
  return false;
}

// Return the enclosing subprogram if it is a declare target routine that can
// execute on the device. Host-only declare target routines are intentionally
// ignored.
const Symbol *OmpStructureChecker::GetEnclosingNonHostDeclareTargetSubprogram(
    parser::CharBlock source) {
  const Scope &scope{context_.FindScope(source)};
  if (scope.IsTopLevel()) {
    return nullptr;
  }

  // Track the innermost executable subprogram containing the reference as the
  // effective routine to diagnose/deduplicate. Continue walking outward because
  // an internal procedure may not itself be explicitly DECLARE TARGET, but can
  // be device-reachable through an enclosing non-host DECLARE TARGET routine.
  const Symbol *effectiveSubprogram{nullptr};
  for (const Scope *programUnit{&GetProgramUnitContaining(scope)};
      !programUnit->IsTopLevel(); programUnit = &programUnit->parent()) {
    const Symbol *symbol{programUnit->symbol()};
    if (!symbol || !symbol->IsSubprogram()) {
      continue;
    }

    const Symbol &ultimate{symbol->GetUltimate()};
    if (const auto *subprogram{ultimate.detailsIf<SubprogramDetails>()};
        subprogram && subprogram->isInterface()) {
      return nullptr;
    }

    if (!effectiveSubprogram) {
      effectiveSubprogram = &ultimate;
    }

    if (!IsDeclareTarget(ultimate)) {
      continue;
    }

    if (IsHostOnlyDeclareTarget(ultimate)) {
      return nullptr;
    }

    return effectiveSubprogram;
  }

  return nullptr;
}

void OmpStructureChecker::WarnIfNonDeclareTargetDeviceUse(
    const parser::Name &name) {
  if (!name.symbol || privateClauseDepth_ > 0) {
    return;
  }

  const Symbol &symbol{name.symbol->GetUltimate()};
  if (IsDeclareTarget(symbol) || symbol.test(Symbol::Flag::OmpThreadprivate) ||
      symbol.test(Symbol::Flag::CompilerCreated) || symbol.IsSubprogram() ||
      !symbol.has<ObjectEntityDetails>() || IsNamedConstant(symbol) ||
      IsDummy(symbol) || symbol.owner().kind() != Scope::Kind::Module) {
    return;
  }

  const Symbol *declareTargetSubprogram{
      GetEnclosingNonHostDeclareTargetSubprogram(name.source)};
  if (!declareTargetSubprogram ||
      !warnedNonDeclareTargetDeviceUseSymbols_
          .insert({declareTargetSubprogram, &symbol})
          .second) {
    return;
  }

  context_.Warn(common::UsageWarning::OpenMPUsage, name.source,
      "Variable '%s' is referenced from an OpenMP DECLARE TARGET procedure but is not marked DECLARE TARGET"_warn_en_US,
      symbol.name());
}

void OmpStructureChecker::Enter(const parser::Name &name) {
  WarnIfNonDeclareTargetDeviceUse(name);
}

bool OmpStructureChecker::HasRequires(llvm::omp::Clause req) {
  const Scope &unit{GetProgramUnit(*scopeStack_.back())};
  return common::visit(
      [&](const auto &details) {
        if constexpr (std::is_convertible_v<decltype(details),
                          const WithOmpDeclarative &>) {
          return details.ompRequires().test(req);
        }
        return false;
      },
      DEREF(unit.symbol()).details());
}

void OmpStructureChecker::CheckArgumentObjectKind(const parser::OmpClause &x) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  llvm::omp::Directive dirId{GetContext().directive};
  llvm::omp::Clause clauseId{x.Id()};

  // Filter out clauses that don't take OmpObjectList.
  auto argType{GetArgumentListItemKind(clauseId, version)};
  if (!argType) {
    return;
  }
  switch (*argType) {
  case ListItemKind::Extended:
  case ListItemKind::Locator:
  case ListItemKind::Variable:
    break;
  default:
    return;
  }

  // Corner cases:
  if (clauseId == llvm::omp::Clause::OMPC_to) {
    //                      4.5       5+
    // TO (declare target)  extended  extended
    // TO (target update)   variable  locator
    if (dirId == llvm::omp::Directive::OMPD_declare_target) {
      argType = ListItemKind::Extended;
    } else {
      assert(dirId == llvm::omp::Directive::OMPD_target_update &&
          "Unexpected directive");
      argType = version < 50 ? ListItemKind::Variable : ListItemKind::Locator;
    }
  } else if (clauseId == llvm::omp::Clause::OMPC_uniform) {
    //          4.5       5+
    // UNIFORM  variable  parameter
    // The uniform clause takes std::list<Name> at the moment and cannot
    // be verified here.
    return;
  } else if (clauseId == llvm::omp::Clause::OMPC_depend) {
    //          6.0-              6.1+
    // DEPEND   locator/doacross  depend
    if (version >= 61) {
      return;
    }
    // The DEPEND clause with SINK/SOURCE will not have an object list.
    if (auto *depend{parser::Unwrap<parser::OmpDependClause>(x)}) {
      if (parser::Unwrap<parser::OmpDoacross>(*depend)) {
        return;
      }
    }
  }

  // Named constants are OK to be used within 'shared' and 'firstprivate'
  // clauses. Assumed-size arrays are allowed on "map", "shared", and
  // "use_device_addr". The check for this happens a few lines below.
  bool AssumedSizeArrayAllowed{false};
  bool CommonBlockAllowed{true};
  bool NamedConstantAllowed{false};
  switch (clauseId) {
  case llvm::omp::Clause::OMPC_firstprivate:
    NamedConstantAllowed = true;
    break;
  case llvm::omp::Clause::OMPC_linear:
    CommonBlockAllowed = false;
    break;
  case llvm::omp::Clause::OMPC_map:
    AssumedSizeArrayAllowed = true;
    break;
  case llvm::omp::Clause::OMPC_shared:
    AssumedSizeArrayAllowed = true;
    NamedConstantAllowed = true;
    break;
  case llvm::omp::Clause::OMPC_use_device_addr:
    AssumedSizeArrayAllowed = true;
    break;
  default:
    break;
  }

  for (auto &object : DEREF(GetOmpObjectList(x)).v) {
    AnalyzeObject(object);
    const Symbol *symbol{GetObjectSymbol(object, /*ultimate=*/true)};
    if (symbol == nullptr) {
      // This may happen with a blank common block. Skip these cases.
      continue;
    }
    auto source{*parser::omp::GetObjectSource(object)};
    if (NamedConstantAllowed && IsNamedConstant(*symbol)) {
      continue;
    }
    if (!AssumedSizeArrayAllowed && IsWholeAssumedSizeArray(object)) {
      context_.Say(source,
          "A whole assumed-size array is not allowed as a list item on %s clause"_err_en_US,
          parser::omp::GetUpperName(clauseId, version));
      continue;
    }
    if (!CommonBlockAllowed && IsCommonBlock(*symbol)) {
      context_.Say(source,
          "'%s' is a common block name and must not appear in a %s clause"_err_en_US,
          symbol->name(), parser::omp::GetUpperName(clauseId, version));
      continue;
    }
    if (IsCoindexedObject(object)) {
      context_.Say(*parser::omp::GetObjectSource(object),
          "A coindexed object is not allowed as a list item on %s clause"_err_en_US,
          parser::omp::GetUpperName(clauseId, version));
      continue;
    }
    // Emit a more user-friendly diagnostic than "'kind' must be a variable
    // list item" for x%kind, or for cplx%re.
    if (IsTypeParamInquiry(*symbol)) {
      context_.Say(source,
          "Type parameter inquiry is not allowed as a list item on %s clause"_err_en_US,
          parser::omp::GetUpperName(clauseId, version));
      continue;
    }
    if (IsComplexPart(*symbol)) {
      // We have been tolerating complex part designators.
      continue;
    }

    const char *neededType{nullptr};

    switch (*argType) {
    case ListItemKind::Extended:
      if (!IsExtendedListItem(object, &context_)) {
        neededType = "an extended";
      }
      break;
    case ListItemKind::Locator:
      if (!IsLocatorListItem(object, &context_)) {
        neededType = "a locator";
      }
      break;
    case ListItemKind::Variable:
      if (!IsVariableListItem(object, &context_)) {
        neededType = "a variable";
      }
      break;
    default:
      break;
    }

    if (neededType) {
      context_.SayWithDecl(*symbol, source,
          "'%s' must be %s list item"_err_en_US, symbol->name(), neededType);
    }
  }

  // OpenMP 5.2 3.2.1 and 6.0 5.2.1 exclude substrings from variable
  // list items, and consequently from extended and locator list items.
  // DEPEND and AFFINITY retain their existing substring extensions and
  // diagnostics in CheckArraySection and the clause-specific checks.
  if (version >= 52 && clauseId != llvm::omp::Clause::OMPC_depend &&
      clauseId != llvm::omp::Clause::OMPC_affinity) {
    if (const auto *objects{GetOmpObjectList(x)}) {
      CheckSubstring(*objects, clauseId);
    }
  }
}

void OmpStructureChecker::CheckDirectiveSpelling(
    parser::CharBlock spelling, llvm::omp::Directive id) {
  // Directive names that contain spaces can be spelled in the source without
  // any of the spaces. Because of that getOpenMPKind* is not guaranteed to
  // work with the source spelling as the argument.
  //
  // To verify the source spellings, we have to get the spelling for a given
  // version, remove spaces and compare it with the source spelling (also
  // with spaces removed).
  auto removeSpaces = [](llvm::StringRef s) {
    std::string n{s.str()};
    for (size_t idx{n.size()}; idx > 0; --idx) {
      if (isspace(n[idx - 1])) {
        n.erase(idx - 1, 1);
      }
    }
    return n;
  };

  std::string lowerNoWS{removeSpaces(
      parser::ToLowerCaseLetters({spelling.begin(), spelling.size()}))};
  llvm::StringRef ref(lowerNoWS);
  if (ref.starts_with("end")) {
    ref = ref.drop_front(3);
  }

  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  // For every "future" version v, check if the check if the corresponding
  // spelling of id was introduced later than the current version. If so,
  // and if that spelling matches the source spelling, issue a warning.
  for (llvm::omp::Version v : llvm::omp::getOpenMPVersions()) {
    if (v <= version) {
      continue;
    }
    llvm::StringRef name{llvm::omp::getOpenMPDirectiveName(id, v)};
    auto [kind, versions]{llvm::omp::getOpenMPDirectiveKindAndVersions(name)};
    if (kind != llvm::omp::Directive::OMPD_ordered_blockassoc &&
        kind != llvm::omp::Directive::OMPD_ordered_standalone) {
      assert(kind == id && "Directive kind mismatch");
    }

    if (version >= versions.Min) {
      continue;
    }
    if (ref == removeSpaces(name)) {
      context_.Say(spelling,
          "Directive spelling '%s' is introduced in a later OpenMP version, %s"_warn_en_US,
          parser::ToUpperCaseLetters(ref),
          TryVersion(llvm::omp::Version(versions.Min)));
      break;
    }
  }
}

static bool ContainsLeafs(
    llvm::omp::Directive dir, llvm::ArrayRef<llvm::omp::Directive> leafs) {
  llvm::ArrayRef<llvm::omp::Directive> dirLeafs{getLeafConstructsOrSelf(dir)};

  size_t at = 0, end = dirLeafs.size();
  for (; at != end; ++at) {
    if (leafs[0] == dirLeafs[at]) {
      break;
    }
  }
  return leafs == dirLeafs.drop_front(at).take_front(leafs.size());
}

void OmpStructureChecker::CheckCompoundDirective(
    const parser::OmpDirectiveSpecification *beginSpec,
    const parser::OmpDirectiveSpecification *endSpec) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  parser::OmpDirectiveName dirName{DEREF(beginSpec).DirName()};
  auto leafs{llvm::omp::getLeafConstructsOrSelf(beginSpec->DirId())};
  if (leafs.size() == 1) {
    return;
  }

  auto findClause{[&](llvm::omp::Clause clauseId) {
    if (auto *clause{parser::omp::FindClause(*beginSpec, clauseId)}) {
      return clause;
    }
    if (endSpec) {
      if (auto *clause{parser::omp::FindClause(*endSpec, clauseId)}) {
        return clause;
      }
    }
    return static_cast<const parser::OmpClause *>(nullptr);
  }};

  if (version < 60) {
    using namespace llvm::omp;

    auto compTxt{"This compound directive does not allow %s clause"_err_en_US};
    auto clauseTxt{"The clause is specified here"_en_US};

    // Compound directives with these constituents do not allow NOWAIT:
    // - parallel do
    // - parallel loop
    // - parallel sections
    // - parallel workshare
    llvm::SmallVector<llvm::SmallVector<Directive>> wait{
        {Directive::OMPD_parallel, Directive::OMPD_do},
        {Directive::OMPD_parallel, Directive::OMPD_loop},
        {Directive::OMPD_parallel, Directive::OMPD_sections},
        {Directive::OMPD_parallel, Directive::OMPD_workshare},
    };
    if (auto *clause{findClause(llvm::omp::Clause::OMPC_nowait)}) {
      // NOWAIT on a combined TARGET applies to TARGET, not to an inner
      // construct. Before 5.2 it must be on the begin directive.
      bool appliesToTarget{llvm::is_contained(leafs, Directive::OMPD_target) &&
          (version >= 52 ||
              parser::omp::FindClause(*beginSpec, Clause::OMPC_nowait))};
      if (!appliesToTarget &&
          llvm::any_of(wait, [&](const llvm::SmallVector<Directive> &v) {
            return ContainsLeafs(dirName.v, v);
          })) {
        context_
            .Say(dirName.source, compTxt,
                GetUpperName(Clause::OMPC_nowait, version))
            .Attach(clause->source, clauseTxt);
      }
    }

    // Compound directives with these constituents does not allow IN_REDUCTION:
    // - parallel master taskloop
    // - parallel masked taskloop
    llvm::SmallVector<llvm::SmallVector<Directive>> nored{
        {Directive::OMPD_parallel, Directive::OMPD_master,
            Directive::OMPD_taskloop},
        {Directive::OMPD_parallel, Directive::OMPD_masked,
            Directive::OMPD_taskloop},
    };
    if (auto *clause{findClause(llvm::omp::Clause::OMPC_in_reduction)}) {
      if (llvm::any_of(nored, [&](const llvm::SmallVector<Directive> &v) {
            return ContainsLeafs(dirName.v, v);
          })) {
        context_
            .Say(dirName.source, compTxt,
                GetUpperName(Clause::OMPC_in_reduction, version))
            .Attach(clause->source, clauseTxt);
      }
    }
  }
}

void OmpStructureChecker::CheckDirectiveDeprecation(
    const parser::OpenMPConstruct &x) {
  parser::OmpDirectiveName dirName{GetOmpDirectiveName(x)};
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  // We only want to emit the warning when the version being used has the
  // directive deprecated
  if (version >= 52) {
    // Check MASTER.
    llvm::SmallVector<llvm::omp::Directive> leafs{
        llvm::omp::getLeafConstructsOrSelf(dirName.v)};
    if (llvm::is_contained(leafs, llvm::omp::Directive::OMPD_master)) {
      for (auto &id : leafs) {
        if (id == llvm::omp::Directive::OMPD_master) {
          id = llvm::omp::Directive::OMPD_masked;
        }
      }

      auto preferredId{llvm::omp::getCompoundConstruct(leafs)};
      context_.Warn(common::UsageWarning::OpenMPUsage, dirName.source,
          "OpenMP directive %s has been deprecated, please use %s instead"_warn_en_US,
          GetUpperName(dirName.v, version), GetUpperName(preferredId, version));
    }
  }

  // Executable allocate is checked separately because these can be nested in
  // one another, but only the top-level directive should cause a warning.
}

void OmpStructureChecker::CheckDirectivePureSince(parser::CharBlock source,
    llvm::omp::Directive id, const char *where,
    const parser::OmpDirectiveSpecification &spec) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  // A directive's "pure" property is version-specific: pureSince is the
  // OpenMP version at which the directive gained that property.
  llvm::omp::Version pureSince{llvm::omp::getDirectivePureSince(id)};
  if (id == llvm::omp::Directive::OMPD_error &&
      GetErrorDirectiveArgs(spec).at !=
          parser::OmpAtClause::ActionTime::Compilation) {
    // ERROR is only "pure" when its action-time is compilation.
    pureSince = llvm::omp::Version{0x7FFFFFFF};
  }
  if (version >= pureSince) {
    return;
  }
  if (pureSince != 0x7FFFFFFF) {
    context_.Say(source,
        "The OpenMP directive '%s' is not allowed in %s in %s, %s"_err_en_US,
        parser::omp::GetUpperName(id, version), where, ThisVersion(version),
        TryVersion(pureSince));
  } else {
    context_.Say(source,
        "The OpenMP directive '%s' is not allowed in %s"_err_en_US,
        parser::omp::GetUpperName(id, version), where);
  }
}

void OmpStructureChecker::CheckDirectiveInPureProcedure(
    parser::CharBlock source, llvm::omp::Directive id,
    const parser::OmpDirectiveSpecification &spec) {
  const Scope &scope{context_.FindScope(source)};
  if (!FindPureProcedureContaining(scope)) {
    return;
  }
  CheckDirectivePureSince(source, id, "a PURE procedure", spec);
}

void OmpStructureChecker::CheckDirectiveInDoConcurrent(parser::CharBlock source,
    llvm::omp::Directive id, const parser::OmpDirectiveSpecification &spec) {
  // Look for any enclosing DO CONCURRENT, not just the nearest DO, since a
  // plain DO nested inside DO CONCURRENT is still part of its body.
  for (const LoopOrConstruct &c : llvm::reverse(constructStack_)) {
    auto *doConstruct{std::get_if<const parser::DoConstruct *>(&c)};
    if (!doConstruct || !(*doConstruct)->IsDoConcurrent()) {
      continue;
    }
    llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
    if (!IsDoConcurrentLegal(version)) {
      // Prior to OpenMP 6.0, no OpenMP directive, regardless of its "pure"
      // property, was allowed inside a DO CONCURRENT construct.
      context_.Say(source,
          "The OpenMP directive '%s' is not allowed in a DO CONCURRENT construct"_err_en_US,
          parser::omp::GetUpperName(id, version));
    } else {
      // Starting with OpenMP 6.0, directives that have the "pure" property
      // are permitted inside a DO CONCURRENT construct.
      CheckDirectivePureSince(source, id, "a DO CONCURRENT construct", spec);
    }
    return;
  }
}

void OmpStructureChecker::AddClauses(
    llvm::iterator_range<ClauseIterator> beginClauses,
    llvm::iterator_range<ClauseIterator> endClauses) {
  llvm::SmallVector<const parser::OmpClause *> reductionClauses;
  // Record the clauses in the directive context.
  auto addClause{[&](const parser::OmpClause &clause) {
    llvm::omp::Clause clauseId{clause.Id()};
    AddClauseToCrtContext(clauseId);
    SetContextClause(clause);
    SetContextClauseInfo(clauseId);
    if (clauseId == llvm::omp::OMPC_reduction ||
        clauseId == llvm::omp::OMPC_in_reduction ||
        clauseId == llvm::omp::OMPC_task_reduction) {
      reductionClauses.push_back(&clause);
    }
  }};

  for (const parser::OmpClause &clause : beginClauses) {
    addClause(clause);
  }
  for (const parser::OmpClause &clause : endClauses) {
    if (llvm::omp::isEndClause(clause.Id())) {
      addClause(clause);
    }
  }
  CheckReductionStorageOverlap(reductionClauses);
}

void OmpStructureChecker::CheckMultipleOccurrence(
    semantics::UnorderedSymbolSet &listVars,
    const std::list<parser::Name> &nameList, const parser::CharBlock &item,
    const std::string &clauseName) {
  for (auto const &var : nameList) {
    if (llvm::is_contained(listVars, *(var.symbol))) {
      context_.Say(item,
          "List item '%s' present at multiple %s clauses"_err_en_US,
          var.ToString(), clauseName);
    }
    listVars.insert(*(var.symbol));
  }
}

void OmpStructureChecker::CheckMultListItems() {
  semantics::UnorderedSymbolSet listVars;

  // Aligned clause
  for (auto [_, clause] : FindClauses(llvm::omp::Clause::OMPC_aligned)) {
    const auto &alignedClause{std::get<parser::OmpClause::Aligned>(clause->u)};
    const auto &alignedList{std::get<0>(alignedClause.v.t)};
    std::list<parser::Name> alignedNameList;
    for (const auto &ompObject : alignedList.v) {
      if (const auto *name{parser::Unwrap<parser::Name>(ompObject)}) {
        if (name->symbol) {
          if (name->symbol->has<CommonBlockDetails>()) {
            context_.Say(clause->source,
                "'%s' is a common block name and can not appear in an "
                "ALIGNED clause"_err_en_US,
                name->ToString());
          } else if (!(IsBuiltinCPtr(*(name->symbol)) ||
                         IsAllocatableOrObjectPointer(
                             &name->symbol->GetUltimate()))) {
            context_.Say(clause->source,
                "'%s' in ALIGNED clause must be of type C_PTR, POINTER or "
                "ALLOCATABLE"_err_en_US,
                name->ToString());
          } else {
            alignedNameList.push_back(*name);
          }
        } else {
          // The symbol is null, return early
          return;
        }
      }
    }
    CheckMultipleOccurrence(
        listVars, alignedNameList, clause->source, "ALIGNED");
  }

  // Nontemporal clause
  for (auto [_, clause] : FindClauses(llvm::omp::Clause::OMPC_nontemporal)) {
    const auto &nontempClause{
        std::get<parser::OmpClause::Nontemporal>(clause->u)};
    std::list<parser::Name> nontempNameList;
    for (auto &ompObject : nontempClause.v.v) {
      if (const auto *name{parser::Unwrap<parser::Name>(ompObject)}) {
        nontempNameList.push_back(*name);
      }
    }
    CheckMultipleOccurrence(
        listVars, nontempNameList, clause->source, "NONTEMPORAL");
  }

  // Linear clause
  for (auto [_, clause] : FindClauses(llvm::omp::Clause::OMPC_linear)) {
    std::list<parser::Name> nameList;
    SymbolSourceMap symbols;
    GetSymbolsInObjectList(*GetOmpObjectList(*clause), symbols);
    llvm::transform(symbols, std::back_inserter(nameList), [&](auto &&pair) {
      return parser::Name{pair.second, const_cast<Symbol *>(pair.first)};
    });
    CheckMultipleOccurrence(listVars, nameList, clause->source, "LINEAR");
  }
}
bool OmpStructureChecker::IsCombinedParallelWorksharing(
    llvm::omp::Directive directive) const {
  // Combined parallel-worksharing constructs create their own parallel region
  // They should not be subject to worksharing nesting restrictions
  switch (directive) {
  case llvm::omp::OMPD_parallel_do:
  case llvm::omp::OMPD_parallel_do_simd:
  case llvm::omp::OMPD_parallel_sections:
  case llvm::omp::OMPD_parallel_workshare:
    return true;
  default:
    return false;
  }
}

bool OmpStructureChecker::HasInvalidWorksharingNesting(
    const parser::OmpDirectiveName &name, const llvm::omp::Directives &set) {
  // set contains all the invalid closely nested directives
  // for the given directive (`source` here)
  if (IsCombinedParallelWorksharing(name.v)) {
    return false;
  }
  if (IsCloselyNestedRegion(set)) {
    context_.Say(name.source,
        "A worksharing region may not be closely nested inside a "
        "worksharing, explicit task, taskloop, critical, ordered, atomic, or "
        "master region"_err_en_US);
    return true;
  }
  return false;
}

void OmpStructureChecker::HasInvalidTeamsNesting(
    const llvm::omp::Directive &dir, const parser::CharBlock &source) {
  if (!llvm::omp::nestedTeamsAllowedSet.test(dir)) {
    context_.Say(source,
        "Only `DISTRIBUTE`, `PARALLEL`, or `LOOP` regions are allowed to be "
        "strictly nested inside `TEAMS` region."_err_en_US);
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::Hint &x) {
  auto &dirCtx{GetContext()};

  if (std::optional<int64_t> maybeVal{GetIntValue(x.v.v)}) {
    int64_t val{*maybeVal};
    if (val >= 0) {
      // Check contradictory values.
      if ((val & 0xC) == 0xC || // omp_sync_hint_speculative and nonspeculative
          (val & 0x3) == 0x3) { // omp_sync_hint_contended and uncontended
        context_.Say(dirCtx.clauseSource,
            "The synchronization hint is not valid"_err_en_US);
      }
    } else {
      context_.Say(dirCtx.clauseSource,
          "Synchronization hint must be non-negative"_err_en_US);
    }
  } else {
    context_.Say(dirCtx.clauseSource,
        "Synchronization hint must be a constant integer value"_err_en_US);
  }
}

template <typename Checker> struct DirectiveSpellingVisitor {
  using Directive = llvm::omp::Directive;

  DirectiveSpellingVisitor(Checker &&checker) : checker_(std::move(checker)) {}

  template <typename T> bool Pre(const T &) { return true; }
  template <typename T> void Post(const T &) {}

  template <typename... Ts>
  static const parser::OmpDirectiveName &GetDirName(
      const std::tuple<Ts...> &t) {
    return std::get<parser::OmpBeginDirective>(t).DirName();
  }

  bool Pre(const parser::OpenMPDispatchConstruct &x) {
    checker_(GetDirName(x.t).source, Directive::OMPD_dispatch);
    return false;
  }
  bool Pre(const parser::OpenMPAllocatorsConstruct &x) {
    checker_(GetDirName(x.t).source, Directive::OMPD_allocators);
    return false;
  }
  bool Pre(const parser::OmpGroupprivateDirective &x) {
    checker_(x.v.DirName().source, Directive::OMPD_groupprivate);
    return false;
  }
  bool Pre(const parser::OmpBeginDirective &x) {
    checker_(x.DirName().source, x.DirId());
    return false;
  }
  bool Pre(const parser::OmpEndDirective &x) {
    checker_(x.DirName().source, x.DirId());
    return false;
  }

  bool Pre(const parser::OmpDirectiveSpecification &x) {
    auto &name = std::get<parser::OmpDirectiveName>(x.t);
    checker_(name.source, name.v);
    return false;
  }

private:
  Checker checker_;
};

template <typename T>
DirectiveSpellingVisitor(T &&) -> DirectiveSpellingVisitor<T>;

void OmpStructureChecker::CheckNoOpenMPAssumption(
    const parser::OmpDirectiveName &dirName) {
  if (llvm::any_of(llvm::reverse(dirStack_), [this](const auto *parent) {
        return omp::IsActiveNoOpenMPAssumption(*parent, context_);
      })) {
    context_.Warn(common::UsageWarning::OpenMPUsage, dirName.source,
        "The %s directive may violate an enclosing ASSUME NO_OPENMP assumption"_warn_en_US,
        GetUpperName(dirName.v, context_.langOptions().getOpenMPVersion()));
  }
}

void OmpStructureChecker::Enter(const parser::OpenMPConstruct &x) {
  constructStack_.push_back(&x);

  DirectiveSpellingVisitor visitor(
      [this](parser::CharBlock source, llvm::omp::Directive id) {
        return CheckDirectiveSpelling(source, id);
      });
  parser::Walk(x, visitor);

  parser::OmpDirectiveName dirName{GetOmpDirectiveName(x)};
  if (dirName.v == llvm::omp::Directive::OMPD_section) {
    return;
  }
  const auto &spec{GetOmpDirectiveSpecification(x)};
  if (omp::IsExecutableDirective(spec)) {
    CheckNoOpenMPAssumption(dirName);
  }
  PushContextAndClauseSets(dirName.source, dirName.v);
  dirStack_.push_back(&spec);
  CheckDirectiveDeprecation(x);
  CheckDirectiveInPureProcedure(dirName.source, dirName.v, *dirStack_.back());
  CheckDirectiveInDoConcurrent(dirName.source, dirName.v, *dirStack_.back());

  // Verify clauses
  common::visit(
      [&](auto &&s) {
        using TypeS = llvm::remove_cvref_t<decltype(s)>;
        if constexpr ( //
            std::is_base_of_v<parser::OmpBlockConstruct, TypeS> ||
            std::is_same_v<parser::OpenMPSectionsConstruct, TypeS>) {
          if (auto &endSpec{s.EndDir()}) {
            CheckCompoundDirective(&s.BeginDir(), &*endSpec);
            VerifyClauseSyntax(&s.BeginDir(), &*endSpec);
            AddClauses(llvm::iterator_range(s.BeginDir().Clauses().v),
                llvm::iterator_range(endSpec->Clauses().v));
            return;
          }
        }
        CheckCompoundDirective(dirStack_.back(), nullptr);
        VerifyClauseSyntax(dirStack_.back(), nullptr);
        AddClauses(llvm::iterator_range(dirStack_.back()->Clauses().v),
            llvm::iterator_range(std::list<parser::OmpClause>{}));
      },
      x.u);

  // Simd Construct with Ordered Construct Nesting check.
  if (CurrentDirectiveIsNested()) {
    if (GetDirectiveNest(SIMDNest) > 0) {
      CheckSIMDNest(x);
    }
    if (GetDirectiveNest(TargetNest) > 0) {
      CheckTargetNest(x);
    }
  }
}

void OmpStructureChecker::Leave(const parser::OpenMPConstruct &x) {
  parser::OmpDirectiveName dirName{GetOmpDirectiveName(x)};
  if (dirName.v != llvm::omp::Directive::OMPD_section) {
    dirStack_.pop_back();
    assert(dirName.v == GetContext().directive && "Context mismatch");
    dirContext_.pop_back();
  }
  constructStack_.pop_back();
}

void OmpStructureChecker::Enter(const parser::OpenMPDeclarativeConstruct &x) {
  DirectiveSpellingVisitor visitor(
      [this](parser::CharBlock source, llvm::omp::Directive id) {
        return CheckDirectiveSpelling(source, id);
      });
  parser::Walk(x, visitor);

  parser::OmpDirectiveName dirName{GetOmpDirectiveName(x)};
  PushContextAndClauseSets(dirName.source, dirName.v);
  dirStack_.push_back(&GetOmpDirectiveSpecification(x));

  VerifyClauseSyntax(dirStack_.back(), nullptr);
  AddClauses(llvm::iterator_range(dirStack_.back()->Clauses().v),
      llvm::iterator_range(std::list<parser::OmpClause>{}));

  CheckDirectiveInPureProcedure(dirName.source, dirName.v, *dirStack_.back());
  CheckDirectiveInDoConcurrent(dirName.source, dirName.v, *dirStack_.back());
  EnterDirectiveNest(DeclarativeNest);
}

void OmpStructureChecker::Leave(const parser::OpenMPDeclarativeConstruct &x) {
  ExitDirectiveNest(DeclarativeNest);
  dirStack_.pop_back();
  [[maybe_unused]] parser::OmpDirectiveName dirName{GetOmpDirectiveName(x)};
  assert(dirName.v == GetContext().directive && "Context mismatch");
  dirContext_.pop_back();
}

void OmpStructureChecker::AddEndDirectiveClauses(
    const parser::OmpClauseList &clauses) {
  for (const parser::OmpClause &clause : clauses.v) {
    GetContext().endDirectiveClauses.push_back(clause.Id());
  }
}

void OmpStructureChecker::CheckIteratorRange(
    const parser::OmpIteratorSpecifier &x) {
  // Check:
  // 1. Whether begin/end are present.
  // 2. Whether the step value is non-zero.
  // 3. If the step has a known sign, whether the lower/upper bounds form
  // a proper interval.
  const auto &[begin, end, step]{std::get<parser::SubscriptTriplet>(x.t).t};
  if (!begin || !end) {
    context_.Say(x.source,
        "The begin and end expressions in iterator range-specification are "
        "mandatory"_err_en_US);
  }
  // GetIntValue keeps only the low 64 bits, so skip wider constants.
  auto getIntValue{[](const auto &e) -> std::optional<int64_t> {
    if (const auto *expr{GetExpr(nullptr, e)}) {
      if (auto type{expr->GetType()}; type && type->kind() <= 8) {
        return evaluate::ToInt64(*expr);
      }
    }
    return std::nullopt;
  }};
  // [5.2:67:19] In a range-specification, if the step is not specified its
  // value is implicitly defined to be 1.
  if (auto stepv{step ? getIntValue(*step) : std::optional<int64_t>{1}}) {
    if (*stepv == 0) {
      context_.Say(
          x.source, "The step value in the iterator range is 0"_warn_en_US);
    } else if (begin && end) {
      std::optional<int64_t> beginv{getIntValue(*begin)};
      std::optional<int64_t> endv{getIntValue(*end)};
      if (beginv && endv) {
        if (*stepv > 0 && *beginv > *endv) {
          context_.Say(x.source,
              "The begin value is greater than the end value in iterator "
              "range-specification with a positive step"_warn_en_US);
        } else if (*stepv < 0 && *beginv < *endv) {
          context_.Say(x.source,
              "The begin value is less than the end value in iterator "
              "range-specification with a negative step"_warn_en_US);
        }
      }
    }
  }
}

void OmpStructureChecker::CheckIteratorModifier(const parser::OmpIterator &x) {
  // Check if all iterator variables have integer type.
  for (auto &&iterSpec : x.v) {
    bool isInteger{true};
    auto &typeDecl{std::get<parser::TypeDeclarationStmt>(iterSpec.t)};
    auto &typeSpec{std::get<parser::DeclarationTypeSpec>(typeDecl.t)};
    if (!std::holds_alternative<parser::IntrinsicTypeSpec>(typeSpec.u)) {
      isInteger = false;
    } else {
      auto &intrinType{std::get<parser::IntrinsicTypeSpec>(typeSpec.u)};
      if (!std::holds_alternative<parser::IntegerTypeSpec>(intrinType.u)) {
        isInteger = false;
      }
    }
    if (!isInteger) {
      context_.Say(iterSpec.source,
          "The iterator variable must be of integer type"_err_en_US);
    }
    CheckIteratorRange(iterSpec);
  }
}

void OmpStructureChecker::CheckTargetNest(const parser::OpenMPConstruct &c) {
  // 2.12.5 Target Construct Restriction
  bool eligibleTarget{true};
  llvm::omp::Directive ineligibleTargetDir;
  parser::CharBlock source;
  common::visit(
      common::visitors{
          [&](const parser::OmpBlockConstruct &c) {
            const parser::OmpDirectiveName &beginName{c.BeginDir().DirName()};
            source = beginName.source;
            if (beginName.v == llvm::omp::Directive::OMPD_target_data) {
              eligibleTarget = false;
              ineligibleTargetDir = beginName.v;
            }
          },
          [&](const parser::OpenMPStandaloneConstruct &c) {
            common::visit(
                common::visitors{
                    [&](const parser::OpenMPSimpleStandaloneConstruct &c) {
                      source = c.v.DirName().source;
                      switch (llvm::omp::Directive dirId{c.v.DirId()}) {
                      case llvm::omp::Directive::OMPD_target_update:
                      case llvm::omp::Directive::OMPD_target_enter_data:
                      case llvm::omp::Directive::OMPD_target_exit_data:
                        eligibleTarget = false;
                        ineligibleTargetDir = dirId;
                        break;
                      default:
                        break;
                      }
                    },
                    [&](const auto &c) {},
                },
                c.u);
          },
          [&](const parser::OpenMPLoopConstruct &c) {
            const parser::OmpDirectiveName &beginName{c.BeginDir().DirName()};
            source = beginName.source;
            if (llvm::omp::allTargetSet.test(beginName.v)) {
              eligibleTarget = false;
              ineligibleTargetDir = beginName.v;
            }
          },
          [&](const auto &c) {},
      },
      c.u);
  if (!eligibleTarget) {
    llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
    context_.Warn(common::UsageWarning::OpenMPUsage, source,
        "If %s directive is nested inside TARGET region, the behaviour is unspecified"_port_en_US,
        parser::omp::GetUpperName(ineligibleTargetDir, version));
  }
}

void OmpStructureChecker::Enter(const parser::OmpBlockConstruct &x) {
  const parser::OmpDirectiveSpecification &beginSpec{x.BeginDir()};
  const std::optional<parser::OmpEndDirective> &endSpec{x.EndDir()};
  const parser::Block &block{std::get<parser::Block>(x.t)};
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  // Missing mandatory end block: this is checked in semantics because that
  // makes it easier to control the error messages.
  // The end block is mandatory when the construct is not applied to a strictly
  // structured block (aka it is applied to a loosely structured block).
  if (!endSpec && !IsStrictlyStructuredBlock(block)) {
    llvm::omp::Directive dirId{beginSpec.DirId()};
    auto &msg{context_.Say(beginSpec.source,
        "Expected OpenMP END %s directive"_err_en_US,
        parser::omp::GetUpperName(dirId, version, /*annotate=*/false))};
    // ORDERED has two variants, so be explicit about which variant we think
    // this is.
    if (dirId == llvm::omp::Directive::OMPD_ordered_blockassoc) {
      msg.Attach(
          beginSpec.source, "The ORDERED directive is block-associated"_en_US);
    }
  }

  if (llvm::omp::allTargetSet.test(GetContext().directive)) {
    EnterDirectiveNest(TargetNest);
  }

  if (CurrentDirectiveIsNested()) {
    if (llvm::omp::bottomTeamsSet.test(GetContextParent().directive)) {
      HasInvalidTeamsNesting(beginSpec.DirId(), beginSpec.source);
    }
    if (GetContext().directive == llvm::omp::Directive::OMPD_master) {
      CheckMasterNesting(x);
    }
    // A teams region can only be strictly nested within the implicit parallel
    // region or a target region.
    if (GetContext().directive == llvm::omp::Directive::OMPD_teams &&
        GetContextParent().directive != llvm::omp::Directive::OMPD_target) {
      context_.Say(x.BeginDir().DirName().source,
          "%s region can only be strictly nested within the implicit parallel "
          "region or TARGET region"_err_en_US,
          ContextDirectiveAsFortran());
    }
    // If a teams construct is nested within a target construct, that target
    // construct must contain no statements, declarations or directives outside
    // of the teams construct.
    if (GetContext().directive == llvm::omp::Directive::OMPD_teams &&
        GetContextParent().directive == llvm::omp::Directive::OMPD_target &&
        !GetDirectiveNest(TargetBlockOnlyTeams)) {
      context_.Say(GetContextParent().directiveSource,
          "TARGET construct with nested TEAMS region contains statements or "
          "directives outside of the TEAMS construct"_err_en_US);
    }
    if (GetContext().directive == llvm::omp::Directive::OMPD_workdistribute &&
        !llvm::omp::bottomTeamsSet.test(GetContextParent().directive)) {
      context_.Say(x.BeginDir().DirName().source,
          "%s region can only be strictly nested within TEAMS region"_err_en_US,
          ContextDirectiveAsFortran());
    }
  }

  CheckNoBranching(block, beginSpec.DirId(), beginSpec.source);

  // Target block constructs are target device constructs. Keep track of
  // whether any such construct has been visited to later check that REQUIRES
  // directives for target-related options don't appear after them.
  if (llvm::omp::allTargetSet.test(beginSpec.DirId())) {
    deviceConstructFound_ = true;
  }

  if (GetContext().directive == llvm::omp::Directive::OMPD_single) {
    CheckSingleConstruct(x);
  }

  switch (beginSpec.DirId()) {
  case llvm::omp::Directive::OMPD_target:
    if (CheckTargetBlockOnlyTeams(block)) {
      EnterDirectiveNest(TargetBlockOnlyTeams);
    }
    break;
  case llvm::omp::OMPD_workshare:
  case llvm::omp::OMPD_parallel_workshare:
    CheckWorkshareBlockStmts(block, beginSpec.source);
    HasInvalidWorksharingNesting(
        std::get<parser::OmpDirectiveName>(beginSpec.t),
        llvm::omp::nestedWorkshareErrSet);
    break;
  case llvm::omp::OMPD_workdistribute:
    if (!CurrentDirectiveIsNested()) {
      context_.Say(beginSpec.source,
          "A WORKDISTRIBUTE region must be nested inside TEAMS region only."_err_en_US);
    }
    CheckWorkdistributeBlockStmts(block, beginSpec.source);
    break;
  case llvm::omp::OMPD_teams_workdistribute:
  case llvm::omp::OMPD_target_teams_workdistribute:
    CheckWorkdistributeBlockStmts(block, beginSpec.source);
    break;
  case llvm::omp::Directive::OMPD_scope:
  case llvm::omp::Directive::OMPD_single:
    // TODO: This check needs to be extended while implementing nesting of
    // regions checks.
    HasInvalidWorksharingNesting(
        std::get<parser::OmpDirectiveName>(beginSpec.t),
        llvm::omp::nestedWorkshareErrSet);
    break;
  case llvm::omp::Directive::OMPD_task:
    for (const auto &clause : beginSpec.Clauses().v) {
      if (std::get_if<parser::OmpClause::Untied>(&clause.u)) {
        OmpUnitedTaskDesignatorChecker check{context_};
        parser::Walk(block, check);
      }
    }
    break;
  default:
    break;
  }
}

void OmpStructureChecker::CheckSingleConstruct(
    const parser::OmpBlockConstruct &x) {
  const parser::OmpDirectiveSpecification &beginSpec{x.BeginDir()};
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  SymbolSourceMap copyPrivateSyms;

  auto collectCopyprivateSymbols =
      [&](const parser::OmpDirectiveSpecification &spec) {
        for (auto &clause : spec.Clauses().v) {
          llvm::omp::Clause clauseId{clause.Id()};
          if (clauseId == llvm::omp::Clause::OMPC_copyprivate) {
            GetSymbolsInObjectList(*GetOmpObjectList(clause), copyPrivateSyms);
          }
        }
      };

  collectCopyprivateSymbols(beginSpec);
  if (auto &endSpec{x.EndDir()}) {
    collectCopyprivateSymbols(*endSpec);
  }

  std::string copyPrivateName{
      GetUpperName(llvm::omp::Clause::OMPC_copyprivate, version)};

  std::pair<const Symbol *, parser::CharBlock> last{nullptr, {}};
  bool reported{false};

  for (auto [symbol, source] : copyPrivateSyms) {
    if (symbol == last.first) {
      if (!reported) {
        context_
            .Say(source, "'%s' appears more than once in a %s clause"_err_en_US,
                symbol->name().ToString(), copyPrivateName)
            .Attach(last.second, "Previous occurrence of '%s'"_en_US,
                symbol->name().ToString());
        reported = true;
      }
    } else {
      reported = false;
    }
    last = std::make_pair(symbol, source);
  }
}

void OmpStructureChecker::CheckMasterNesting(
    const parser::OmpBlockConstruct &x) {
  // A MASTER region may not be `closely nested` inside a worksharing, loop,
  // task, taskloop, or atomic region.
  // TODO:  Expand the check to include `LOOP` construct as well when it is
  // supported.
  if (IsCloselyNestedRegion(llvm::omp::nestedMasterErrSet)) {
    context_.Say(x.BeginDir().source,
        "`MASTER` region may not be closely nested inside of `WORKSHARING`, "
        "`LOOP`, `TASK`, `TASKLOOP`,"
        " or `ATOMIC` region."_err_en_US);
  }
}

void OmpStructureChecker::Leave(const parser::OmpBlockConstruct &x) {
  if (GetContext().directive == llvm::omp::Directive::OMPD_taskgraph) {
    CheckTaskgraph(x);
  }
  if (GetDirectiveNest(TargetBlockOnlyTeams)) {
    ExitDirectiveNest(TargetBlockOnlyTeams);
  }
  if (llvm::omp::allTargetSet.test(GetContext().directive)) {
    ExitDirectiveNest(TargetNest);
  }
}

void OmpStructureChecker::ChecksOnOrderedAsBlock() {
  if (FindClause(llvm::omp::Clause::OMPC_depend)) {
    context_.Say(GetContext().clauseSource,
        "DEPEND clauses are not allowed when ORDERED construct is a block construct with an ORDERED region"_err_en_US);
    return;
  }

  bool isNestedInDo{false};
  bool isNestedInDoSIMD{false};
  bool isNestedInSIMD{false};
  bool noOrderedClause{false};
  bool isOrderedClauseWithPara{false};
  bool isCloselyNestedRegion{true};
  if (CurrentDirectiveIsNested()) {
    for (int i = (int)dirContext_.size() - 2; i >= 0; i--) {
      if (llvm::omp::nestedOrderedErrSet.test(dirContext_[i].directive)) {
        context_.Say(GetContext().directiveSource,
            "`ORDERED` region may not be closely nested inside of `CRITICAL`, "
            "`ORDERED`, explicit `TASK` or `TASKLOOP` region."_err_en_US);
        break;
      } else if (llvm::omp::allDoSet.test(dirContext_[i].directive)) {
        isNestedInDo = true;
        isNestedInDoSIMD =
            llvm::omp::allDoSimdSet.test(dirContext_[i].directive);
        if (const auto *clause{
                FindClause(dirContext_[i], llvm::omp::Clause::OMPC_ordered)}) {
          const auto &orderedClause{
              std::get<parser::OmpClause::Ordered>(clause->u)};
          const auto orderedValue{GetIntValue(orderedClause.v)};
          isOrderedClauseWithPara = orderedValue > 0;
        } else {
          noOrderedClause = true;
        }
        break;
      } else if (llvm::omp::allSimdSet.test(dirContext_[i].directive)) {
        isNestedInSIMD = true;
        break;
      } else if (llvm::omp::nestedOrderedParallelErrSet.test(
                     dirContext_[i].directive)) {
        isCloselyNestedRegion = false;
        break;
      }
    }
  }

  if (!isCloselyNestedRegion) {
    context_.Say(GetContext().directiveSource,
        "An ORDERED directive without the DEPEND clause must be closely nested "
        "in a SIMD, worksharing-loop, or worksharing-loop SIMD "
        "region"_err_en_US);
  } else {
    if (CurrentDirectiveIsNested() &&
        FindClause(llvm::omp::Clause::OMPC_simd) &&
        (!isNestedInDoSIMD && !isNestedInSIMD)) {
      context_.Say(GetContext().directiveSource,
          "An ORDERED directive with SIMD clause must be closely nested in a "
          "SIMD or worksharing-loop SIMD region"_err_en_US);
    } else if (CurrentDirectiveIsNested() &&
        FindClause(llvm::omp::Clause::OMPC_simd) &&
        FindClause(llvm::omp::Clause::OMPC_threads) && isNestedInSIMD &&
        !isNestedInDoSIMD) {
      context_.Say(GetContext().directiveSource,
          "An ORDERED directive with SIMD and THREADS clauses must be closely "
          "nested in a worksharing-loop SIMD region"_err_en_US);
    }
    if (isNestedInDo && (noOrderedClause || isOrderedClauseWithPara)) {
      context_.Say(GetContext().directiveSource,
          "An ORDERED directive without the DEPEND clause must be closely "
          "nested in a worksharing-loop (or worksharing-loop SIMD) region with "
          "ORDERED clause without the parameter"_err_en_US);
    }
  }
}

void OmpStructureChecker::CheckCoindexedArguments(
    const parser::OmpDirectiveSpecification &x) {
  for (const auto &arg : x.Arguments().v) {
    if (const auto *object{GetArgumentObject(arg)};
        object && IsCoindexedObject(*object)) {
      context_.Say(arg.source,
          "A coindexed object is not allowed as a list item on %s directive"_err_en_US,
          parser::omp::GetUpperName(
              x.DirName().v, context_.langOptions().getOpenMPVersion()));
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpBeginDirective &x) {
  switch (x.DirId()) {
  case llvm::omp::Directive::OMPD_metadirective:
    // Delimited METADIRECTIVE
    FindUnreachableMetadirectiveVariants(x.Clauses());
    EnterDirectiveNest(MetadirectiveNest);
    break;
  default:
    break;
  }
}

void OmpStructureChecker::Leave(const parser::OmpBeginDirective &x) {
  switch (x.DirId()) {
  case llvm::omp::Directive::OMPD_ordered_blockassoc:
    // [5.1] 2.19.9 Ordered Construct Restriction
    ChecksOnOrderedAsBlock();
    break;
  case llvm::omp::Directive::OMPD_metadirective:
    // Delimited METADIRECTIVE
    ExitDirectiveNest(MetadirectiveNest);
    break;
  default:
    break;
  }
}

void OmpStructureChecker::Enter(const parser::OpenMPSectionsConstruct &x) {
  const parser::OmpDirectiveSpecification &beginSpec{x.BeginDir()};
  const parser::OmpDirectiveName &beginName{beginSpec.DirName()};
  const auto &endSpec{x.EndDir()};

  if (!endSpec) {
    context_.Say(
        beginName.source, "Expected OpenMP END SECTIONS directive"_err_en_US);
    // Following code assumes the option is present.
    return;
  }

  CheckMatching<parser::OmpDirectiveName>(beginName, endSpec->DirName());

  AddEndDirectiveClauses(endSpec->Clauses());

  const auto &sectionBlocks{std::get<std::list<parser::OpenMPConstruct>>(x.t)};
  for (const parser::OpenMPConstruct &construct : sectionBlocks) {
    auto &section{std::get<parser::OmpSectionDirective>(construct.u)};
    CheckNoBranching(
        std::get<parser::Block>(section.t), beginName.v, beginName.source);
  }
  HasInvalidWorksharingNesting(std::get<parser::OmpDirectiveName>(beginSpec.t),
      llvm::omp::nestedWorkshareErrSet);
}

void OmpStructureChecker::CheckThreadprivateOrDeclareTargetVar(
    const parser::Designator &designator) {
  auto *name{parser::Unwrap<parser::Name>(designator)};
  // If the symbol is null, return early.
  if (!name || !name->symbol) {
    return;
  }

  llvm::omp::Directive directive{GetContext().directive};

  if (name->symbol->GetUltimate().IsSubprogram()) {
    if (directive == llvm::omp::Directive::OMPD_threadprivate)
      context_.Say(name->source,
          "The procedure name cannot be in a %s directive"_err_en_US,
          ContextDirectiveAsFortran());
    // TODO: Check for procedure name in declare target directive.
  } else if (name->symbol->attrs().test(Attr::PARAMETER)) {
    if (directive == llvm::omp::Directive::OMPD_threadprivate)
      context_.Say(name->source,
          "The entity with PARAMETER attribute cannot be in a %s directive"_err_en_US,
          ContextDirectiveAsFortran());
    else if (directive == llvm::omp::Directive::OMPD_declare_target)
      context_.Warn(common::UsageWarning::OpenMPUsage, name->source,
          "The entity with PARAMETER attribute is used in a %s directive"_warn_en_US,
          ContextDirectiveAsFortran());
  } else if (FindCommonBlockContaining(*name->symbol)) {
    context_.Say(name->source,
        "A variable in a %s directive cannot be an element of a common block"_err_en_US,
        ContextDirectiveAsFortran());
  } else if (FindEquivalenceSet(*name->symbol)) {
    context_.Say(name->source,
        "A variable in a %s directive cannot appear in an EQUIVALENCE statement"_err_en_US,
        ContextDirectiveAsFortran());
  } else if (IsDummy(*name->symbol)) {
    context_.Say(name->source,
        "A dummy argument cannot appear in %s, because it cannot be given the SAVE attribute"_err_en_US,
        ContextDirectiveAsFortran());
  } else if (IsAutomatic(*name->symbol)) {
    context_.Say(name->source,
        "An automatic data object cannot appear in %s, because it cannot be given the SAVE attribute"_err_en_US,
        ContextDirectiveAsFortran());
  } else if (IsFunctionResult(*name->symbol)) {
    context_.Say(name->source,
        "A function result object cannot appear in %s, because it cannot be given the SAVE attribute"_err_en_US,
        ContextDirectiveAsFortran());
  } else if (name->symbol->test(Symbol::Flag::OmpThreadprivate) &&
      directive == llvm::omp::Directive::OMPD_declare_target) {
    context_.Say(name->source,
        "A THREADPRIVATE variable cannot appear in a %s directive"_err_en_US,
        ContextDirectiveAsFortran());
  } else {
    const semantics::Scope &useScope{
        context_.FindScope(GetContext().directiveSource)};
    const semantics::Scope &curScope = name->symbol->GetUltimate().owner();
    if (!curScope.IsTopLevel()) {
      const semantics::Scope &declScope =
          GetProgramUnitOrBlockConstructContaining(curScope);
      const semantics::Symbol *sym{
          declScope.parent().FindSymbol(name->symbol->name())};
      if (sym &&
          (sym->has<MainProgramDetails>() || sym->has<ModuleDetails>())) {
        context_.Say(name->source,
            "The module name cannot be in a %s directive"_err_en_US,
            ContextDirectiveAsFortran());
      } else if (!IsSaved(*name->symbol) &&
          declScope.kind() != Scope::Kind::MainProgram &&
          declScope.kind() != Scope::Kind::Module &&
          !name->symbol->attrs().test(Attr::EXTERNAL)) {
        context_.Say(name->source,
            "A variable that appears in a %s directive must be declared in the scope of a module or have the SAVE attribute, either explicitly or implicitly"_err_en_US,
            ContextDirectiveAsFortran());
      } else if (useScope != declScope) {
        context_.Say(name->source,
            "The %s directive and the common block or variable in it must appear in the same declaration section of a scoping unit"_err_en_US,
            ContextDirectiveAsFortran());
      }
    }
  }
}

void OmpStructureChecker::CheckThreadprivateOrDeclareTargetVar(
    const parser::Name &name) {
  if (!name.symbol) {
    return;
  }

  if (auto *cb{name.symbol->detailsIf<CommonBlockDetails>()}) {
    llvm::omp::Directive directive{GetContext().directive};
    for (const auto &obj : cb->objects()) {
      if (FindEquivalenceSet(*obj)) {
        if (directive == llvm::omp::Directive::OMPD_threadprivate) {
          context_.Warn(common::LanguageFeature::OpenMPThreadprivateEquivalence,
              name.source,
              "A variable in a %s directive used in an EQUIVALENCE statement is an OpenMP extension (variable '%s' from common block '/%s/')"_warn_en_US,
              ContextDirectiveAsFortran(), obj->name(), name.symbol->name());
        } else {
          context_.Say(name.source,
              "A variable in a %s directive cannot appear in an EQUIVALENCE statement (variable '%s' from common block '/%s/')"_err_en_US,
              ContextDirectiveAsFortran(), obj->name(), name.symbol->name());
        }
      }
    }
  }
}

void OmpStructureChecker::CheckThreadprivateOrDeclareTargetVar(
    const parser::OmpObject &object) {
  common::visit( //
      common::visitors{
          [&](auto &&s) { CheckThreadprivateOrDeclareTargetVar(s); },
          [&](const parser::OmpLocator &) {},
          [&](const parser::OmpObject::Invalid &) {},
      },
      object.u);
}

void OmpStructureChecker::CheckThreadprivateOrDeclareTargetVar(
    const parser::OmpObjectList &objList) {
  for (const auto &ompObject : objList.v) {
    CheckThreadprivateOrDeclareTargetVar(ompObject);
  }
}

void OmpStructureChecker::Enter(const parser::OmpGroupprivateDirective &x) {
  CheckCoindexedArguments(x.v);
  for (const parser::OmpArgument &arg : x.v.Arguments().v) {
    auto *object{GetArgumentObject(arg)};
    const Symbol *sym{GetArgumentSymbol(arg, /*ultimate=*/true)};

    if (!object || !sym ||
        (!IsVariableListItem(*sym) && !IsCommonBlock(*sym))) {
      context_.Say(arg.source,
          "GROUPPRIVATE argument should be a variable or a named common block"_err_en_US);
      continue;
    }

    if (sym->has<AssocEntityDetails>()) {
      context_.SayWithDecl(*sym, arg.source,
          "GROUPPRIVATE argument cannot be an ASSOCIATE name"_err_en_US);
      continue;
    }
    if (auto *obj{sym->detailsIf<ObjectEntityDetails>()}) {
      if (obj->IsCoarray()) {
        context_.Say(
            arg.source, "GROUPPRIVATE argument cannot be a coarray"_err_en_US);
        continue;
      }
      if (obj->init()) {
        context_.SayWithDecl(*sym, arg.source,
            "GROUPPRIVATE argument cannot be declared with an initializer"_err_en_US);
        continue;
      }
    }
    if (sym->test(Symbol::Flag::InCommonBlock)) {
      context_.Say(arg.source,
          "GROUPPRIVATE argument cannot be a member of a common block"_err_en_US);
      continue;
    }
    if (!IsCommonBlock(*sym)) {
      const Scope &thisScope{context_.FindScope(x.v.source)};
      if (thisScope != sym->owner()) {
        context_.SayWithDecl(*sym, arg.source,
            "GROUPPRIVATE argument variable must be declared in the same scope as the construct on which it appears"_err_en_US);
        continue;
      } else if (!thisScope.IsModule() && !sym->attrs().test(Attr::SAVE)) {
        context_.SayWithDecl(*sym, arg.source,
            "GROUPPRIVATE argument variable must be declared in the module scope or have SAVE attribute"_err_en_US);
        continue;
      }
    }
  }
}

void OmpStructureChecker::Leave(const parser::OmpThreadprivateDirective &x) {
  CheckCoindexedArguments(x.v);
  const parser::OmpDirectiveSpecification &dirSpec{x.v};
  for (const parser::OmpArgument &arg : x.v.Arguments().v) {
    if (auto *object{GetArgumentObject(arg)}) {
      CheckTypeParamInquiry(
          dirSpec.source, *object, llvm::omp::Directive::OMPD_threadprivate);
      CheckVarIsNotPartOfAnotherVar(dirSpec.source, *object);
      CheckThreadprivateOrDeclareTargetVar(*object);
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpAssumesDirective &directive) {
  const parser::CharBlock source{directive.v.DirName().source};
  const Scope &scope{
      GetProgramUnitOrBlockConstructContaining(context_.FindScope(source))};
  // An interface body is not a subprogram. Its specification part is the only
  // one nested in another specification part. Its scope alone cannot tell it
  // apart from a MODULE PROCEDURE in the same module or submodule, which
  // shares that scope.
  bool inInterfaceBody{partStack_.size() > 1 &&
      partStack_[partStack_.size() - 2] == PartKind::SpecificationPart};
  if (inInterfaceBody ||
      (!scope.IsModule() && scope.kind() != Scope::Kind::Subprogram)) {
    context_.Say(source,
        "ASSUMES directive must appear in the specification part of a module or subprogram"_err_en_US);
  }
}

void OmpStructureChecker::Enter(const parser::OmpDeclareSimdDirective &x) {
  const parser::OmpDirectiveName &dirName{x.v.DirName()};

  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  context_.Say(dirName.source,
      "%s directive is not implemented yet and will be ignored"_warn_en_US,
      GetUpperName(dirName.v, version));

  const Scope &containingScope = context_.FindScope(dirName.source);
  const Scope &progUnitScope = GetProgramUnitContaining(containingScope);

  // OpenMP 6.0, 9.8 declare_simd Directive, Fortran restriction:
  // "Any declare_simd directive must appear in the specification part of a
  // subroutine subprogram, function subprogram, or interface body to which it
  // applies."
  // An interface body has a Subprogram scope as well, so checking the scope
  // kind is sufficient to accept the three allowed contexts, while rejecting
  // modules, main programs and block data. A BLOCK construct has a scope of
  // its own, which excludes its specification part from that of the enclosing
  // subprogram. Placing the directive in an execution part is diagnosed by the
  // parser.
  if (GetProgramUnitOrBlockConstructContaining(containingScope).kind() !=
      Scope::Kind::Subprogram) {
    context_.Say(dirName.source,
        "%s directive must appear in the specification part of a subroutine subprogram, function subprogram, or interface body"_err_en_US,
        GetUpperName(dirName.v, version));
    return;
  }

  // A DECLARE SIMD directive may legally appear in an interface body, but it
  // applies to the external procedure being declared rather than to any
  // definition in this compilation. Flang does not propagate the directive to
  // callers, so it has no effect; warn the user instead of silently ignoring
  // it. See https://github.com/llvm/llvm-project/issues/192581.
  if (const Symbol *progUnitSym{progUnitScope.symbol()}) {
    if (const auto *subpDetails{progUnitSym->detailsIf<SubprogramDetails>()};
        subpDetails && subpDetails->isInterface()) {
      context_.Warn(common::UsageWarning::OpenMPUsage, dirName.source,
          "'DECLARE SIMD' directive in an interface body has no effect"_warn_en_US);
    }
  }

  for (const parser::OmpClause &clause : x.v.Clauses().v) {
    const auto *u = std::get_if<parser::OmpClause::Uniform>(&clause.u);
    if (!u) {
      continue;
    }
    assert(clause.Id() == llvm::omp::Clause::OMPC_uniform);

    for (const parser::Name &name : u->v) {
      const Symbol *sym{name.symbol};
      if (!sym || !IsDummy(*sym) ||
          &GetProgramUnitContaining(sym->owner()) != &progUnitScope) {
        context_.Say(name.source,
            "Variable '%s' in UNIFORM clause must be a dummy argument of the "
            "enclosing procedure"_err_en_US,
            name.ToString());
      }
    }
  }

  const parser::OmpArgumentList &args{x.v.Arguments()};
  if (args.v.empty()) {
    return;
  } else if (args.v.size() > 1) {
    context_.Say(args.source,
        "DECLARE_SIMD directive should have at most one argument"_err_en_US);
    return;
  }

  auto isValidSymbol{[](const Symbol *sym) {
    if (IsProcedure(*sym) || IsFunction(*sym)) {
      return true;
    }
    if (const Symbol *owner{GetScopingUnit(sym->owner()).symbol()}) {
      return IsProcedure(*owner) || IsFunction(*owner);
    }
    return false;
  }};

  const parser::OmpArgument &arg{args.v.front()};
  if (auto *sym{GetArgumentSymbol(arg, /*ultimate=*/true)}) {
    if (!isValidSymbol(sym)) {
      auto &msg{context_.Say(arg.source,
          "The name '%s' should refer to a procedure"_err_en_US, sym->name())};
      if (sym->test(Symbol::Flag::Implicit)) {
        msg.Attach(arg.source,
            "The name '%s' has been implicitly declared"_en_US, sym->name());
      }
    }
  } else {
    context_.Say(arg.source,
        "The argument to the DECLARE_SIMD directive should be a procedure name"_err_en_US);
  }
}

void OmpStructureChecker::CheckInitOnDepobj(
    const parser::OpenMPDepobjConstruct &depobj,
    const parser::OmpClause &initClause) {
  const parser::OmpDirectiveSpecification &dirSpec{depobj.v};
  const parser::OmpArgumentList &args{dirSpec.Arguments()};
  const parser::OmpInitClause &init{
      std::get<parser::OmpClause::Init>(initClause.u).v};

  if (!args.v.empty()) {
    context_.Say(args.source,
        "The INIT clause is not allowed when the DEPOBJ directive has an argument"_err_en_US);
  }

  CheckTypeParamInquiry(initClause.source, std::get<parser::OmpObject>(init.t),
      llvm::omp::Clause::OMPC_init);

  auto &modifiers{OmpGetModifiers(init)};
  if (auto *depInfo{
          OmpGetUniqueModifier<parser::OmpDepinfoModifier>(modifiers)}) {
    auto depKind{std::get<common::OmpDependenceKind>(depInfo->t)};
    if (depKind == common::OmpDependenceKind::Depobj) {
      auto &desc{
          llvm::omp::getDescriptor(llvm::omp::Modifier::DepinfoModifier)};
      context_.Say(OmpGetModifierSource(modifiers, depInfo),
          "'%s' is not an allowed value of the '%s' modifier"_err_en_US,
          parser::ToUpperCaseLetters(EnumToString(depKind)), desc.getName());
    }
  } else {
    auto &desc{llvm::omp::getDescriptor(llvm::omp::Modifier::DepinfoModifier)};
    context_.Say(initClause.source,
        "The '%s' modifier is required on a DEPOBJ construct"_err_en_US,
        desc.getName());
  }
  if (auto *prefType{OmpGetUniqueModifier<parser::OmpPreferType>(modifiers)}) {
    auto &desc{llvm::omp::getDescriptor(llvm::omp::Modifier::PreferType)};
    context_.Say(OmpGetModifierSource(modifiers, prefType),
        "The '%s' modifier is not allowed on a DEPOBJ construct"_err_en_US,
        desc.getName());
  }
}

void OmpStructureChecker::Enter(const parser::OpenMPDepobjConstruct &x) {
  const auto &dirName{std::get<parser::OmpDirectiveName>(x.v.t)};
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  const parser::OmpArgumentList &arguments{x.v.Arguments()};
  const parser::OmpClauseList &clauses{x.v.Clauses()};

  // Ref: [6.0:505-506]

  if (version < 60) {
    if (arguments.v.size() != 1) {
      parser::CharBlock source(
          arguments.v.empty() ? dirName.source : arguments.source);
      context_.Say(
          source, "The DEPOBJ directive requires a single argument"_err_en_US);
    }
    if (version < 50) {
      // DEPOBJ is not allowed before 5.0, but we're not checking directive
      // versions at this time. Add this check for completeness (the checks
      // for later versions are done in check-omp-syntax.cpp).
      if (clauses.v.size() != 1) {
        context_.Say(x.v.source,
            "The DEPOBJ directive requires a single clause"_err_en_US);
      }
    }
  } else if (!arguments.v.empty()) {
    if (arguments.v.size() > 1) {
      context_.Say(arguments.source,
          "When DEPOBJ directive is specified with an argument only one argument may be present"_err_en_US);
    }
    if (clauses.v.size() != 1) {
      parser::CharBlock source(
          clauses.v.empty() ? dirName.source : clauses.source);
      context_.Say(source,
          "When DEPOBJ directive is specified with an argument a single clause must be present"_err_en_US);
    }
  }

  if (version >= 60 && arguments.v.empty()) {
    context_.Say(x.source,
        "DEPOBJ syntax with no argument is not handled yet"_err_en_US);
  }

  for (auto &clause : clauses.v) {
    llvm::omp::Clause clauseId{clause.Id()};

    if (clauseId == llvm::omp::Clause::OMPC_init) {
      CheckInitOnDepobj(x, clause);
    } else if (clauseId == llvm::omp::Clause::OMPC_destroy) {
      if (arguments.v.empty()) {
        continue;
      }
      // [5.2:73:27-28]
      // If the destroy clause appears on a depobj construct, destroy-var must
      // refer to the same depend object as the depobj argument of the
      // construct.
      auto &wrapper{std::get<parser::OmpClause::Destroy>(clause.u)};
      if (const std::optional<parser::OmpDestroyClause> &destroy{wrapper.v}) {
        assert(!arguments.v.empty() && "Expecting argument");
        const Symbol *constrSym{GetArgumentSymbol(arguments.v.front())};
        const Symbol *clauseSym{GetObjectSymbol(destroy->v)};
        if (constrSym && clauseSym && constrSym != clauseSym) {
          context_.Say(x.source,
              "The DESTROY clause must refer to the same object as the "
              "DEPOBJ construct"_err_en_US);
        }
      }
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpRequiresDirective &x) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  for (const parser::OmpClause &clause : x.v.Clauses().v) {
    llvm::omp::Clause id{clause.Id()};
    if (id == llvm::omp::Clause::OMPC_atomic_default_mem_order) {
      if (!visitedAtomicSource_.empty()) {
        parser::MessageFormattedText txt(
            "REQUIRES directive with '%s' clause found lexically after atomic operation without a memory order clause"_err_en_US,
            parser::omp::GetUpperName(id, version));
        parser::Message message(clause.source, txt);
        message.Attach(visitedAtomicSource_, "Previous atomic construct"_en_US);
        context_.Say(std::move(message));
      }
    } else {
      bool hasArgument{common::visit(
          [&](auto &&s) {
            using TypeS = llvm::remove_cvref_t<decltype(s)>;
            if constexpr ( //
                std::is_same_v<TypeS, parser::OmpClause::DeviceSafesync> ||
                std::is_same_v<TypeS, parser::OmpClause::DynamicAllocators> ||
                std::is_same_v<TypeS, parser::OmpClause::ReverseOffload> ||
                std::is_same_v<TypeS, parser::OmpClause::SelfMaps> ||
                std::is_same_v<TypeS, parser::OmpClause::UnifiedAddress> ||
                std::is_same_v<TypeS, parser::OmpClause::UnifiedSharedMemory>) {
              return s.v.has_value();
            } else {
              return false;
            }
          },
          clause.u)};
      llvm::omp::Version v60(60);
      if (version < v60 && hasArgument) {
        context_.Say(clause.source,
            "An argument to %s is an %s feature, %s"_warn_en_US,
            parser::omp::GetUpperName(clause.Id(), version), ThisVersion(v60),
            TryVersion(v60));
      }
    }
  }
}

static std::pair<const parser::AllocateStmt *, parser::CharBlock>
getAllocateStmtAndSource(const parser::ExecutionPartConstruct *epc) {
  if (SourcedActionStmt as{GetActionStmt(epc)}) {
    using IndirectionAllocateStmt = common::Indirection<parser::AllocateStmt>;
    if (auto *indirect{std::get_if<IndirectionAllocateStmt>(&as.stmt()->u)}) {
      return {&indirect->value(), as.source};
    }
  }
  return {nullptr, ""};
}

// Collect symbols that correspond to non-component objects on the
// ALLOCATE statement.
static UnorderedSymbolSet GetNonComponentSymbols(
    const parser::AllocateStmt &stmt) {
  UnorderedSymbolSet symbols;
  for (auto &alloc : std::get<std::list<parser::Allocation>>(stmt.t)) {
    auto &object{std::get<parser::AllocateObject>(alloc.t)};
    if (auto *name{std::get_if<parser::Name>(&object.u)}) {
      if (name->symbol) {
        symbols.insert(name->symbol->GetUltimate());
      }
    }
  }
  return symbols;
}

void OmpStructureChecker::CheckIndividualAllocateDirective(
    const parser::OmpAllocateDirective &x, bool isExecutable) {
  const parser::OmpDirectiveSpecification &beginSpec{x.BeginDir()};
  const parser::OmpDirectiveName &dirName{beginSpec.DirName()};

  const Scope &thisScope{context_.FindScope(dirName.source)};

  auto maybeHasPredefinedAllocator{[&](const parser::OmpClause *calloc) {
    // Return "true" if the ALLOCATOR clause was provided with an argument
    // that is either a prefdefined allocator, or a run-time value.
    // Otherwise return "false".
    if (!calloc) {
      return false;
    }
    auto *allocator{std::get_if<parser::OmpClause::Allocator>(&calloc->u)};
    if (auto val{ToInt64(GetEvaluateExpr(DEREF(allocator).v))}) {
      // Predefined allocators (defined in OpenMP 6.0 20.8.1):
      //   omp_null_allocator = 0,
      //   omp_default_mem_alloc = 1,
      //   omp_large_cap_mem_alloc = 2,
      //   omp_const_mem_alloc = 3,
      //   omp_high_bw_mem_alloc = 4,
      //   omp_low_lat_mem_alloc = 5,
      //   omp_cgroup_mem_alloc = 6,
      //   omp_pteam_mem_alloc = 7,
      //   omp_thread_mem_alloc = 8
      return *val >= 0 && *val <= 8;
    }
    return true;
  }};

  const auto *allocator{
      parser::omp::FindClause(beginSpec, llvm::omp::Clause::OMPC_allocator)};

  if (InTargetRegion()) {
    bool hasDynAllocators{
        HasRequires(llvm::omp::Clause::OMPC_dynamic_allocators)};
    if (!allocator && !hasDynAllocators) {
      context_.Say(dirName.source,
          "An ALLOCATE directive in a TARGET region must specify an ALLOCATOR clause or REQUIRES(DYNAMIC_ALLOCATORS) must be specified"_err_en_US);
    }
  }

  auto maybePredefined{maybeHasPredefinedAllocator(allocator)};

  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  std::string condStr{version == 50
          ? "a named common block, has SAVE attribute or is declared in the "
            "scope of a module"
          : "a named common block or has SAVE attribute"};

  auto checkSymbol{[&](const Symbol &symbol, parser::CharBlock source) {
    if (!isExecutable) {
      // For structure members, the scope is the derived type, which is
      // never "this" scope. Ignore this check for members, they will be
      // flagged anyway.
      if (symbol.owner() != thisScope && !IsStructureComponent(symbol)) {
        context_.Say(source,
            "A list item on a declarative ALLOCATE must be declared in the same scope in which the directive appears"_err_en_US);
      }
      if (IsPointer(symbol) || IsAllocatable(symbol)) {
        context_.Say(source,
            "A list item in a declarative ALLOCATE cannot have the ALLOCATABLE or POINTER attribute"_err_en_US);
      }
    }
    if (symbol.GetUltimate().has<AssocEntityDetails>()) {
      context_.Say(source,
          "A list item in a declarative ALLOCATE cannot be an associate name"_err_en_US);
    }
    bool inModule{
        version == 50 && symbol.owner().kind() == Scope::Kind::Module};
    if (symbol.attrs().test(Attr::SAVE) || IsCommonBlock(symbol) || inModule) {
      if (!allocator) {
        context_.Say(source,
            "If a list item is %s, an ALLOCATOR clause must be present with a predefined allocator"_err_en_US,
            condStr);
      } else if (!maybePredefined) {
        context_.Say(source,
            "If a list item is %s, only a predefined allocator may be used on the ALLOCATOR clause"_err_en_US,
            condStr);
      }
    }
    if (FindCommonBlockContaining(symbol)) {
      context_.Say(source,
          "A variable that is part of a common block may not be specified as a list item in an ALLOCATE directive, except implicitly via the named common block"_err_en_US);
    }
    if (version >= 60 && IsDummy(symbol)) {
      context_.Say(source,
          "A dummy argument may not appear in a declarative ALLOCATE directive"_err_en_US);
    }
  }};

  for (const parser::OmpArgument &arg : beginSpec.Arguments().v) {
    const parser::OmpObject *object{GetArgumentObject(arg)};
    if (!object) {
      context_.Say(arg.source,
          "An argument to ALLOCATE directive must be a variable list item"_err_en_US);
      continue;
    }

    if (const Symbol *symbol{GetObjectSymbol(*object, /*ultimate=*/true)}) {
      if (!IsTypeParamInquiry(*symbol)) {
        checkSymbol(*symbol, arg.source);
      }
      CheckTypeParamInquiry(
          dirName.source, *object, llvm::omp::Directive::OMPD_allocate);
      CheckVarIsNotPartOfAnotherVar(dirName.source, *object);
    }
  }
}

void OmpStructureChecker::CheckExecutableAllocateDirective(
    const parser::OmpAllocateDirective &x) {
  parser::omp::OmpAllocateInfo info{SplitOmpAllocate(x)};

  auto [allocStmt, allocSource]{getAllocateStmtAndSource(info.body)};
  if (!allocStmt) {
    // This has been diagnosed already.
    return;
  }

  UnorderedSymbolSet allocateSyms{GetNonComponentSymbols(*allocStmt)};
  SymbolSourceMap directiveSyms;
  bool hasEmptyList{false};

  for (const parser::OmpAllocateDirective *ompAlloc : info.dirs) {
    const parser::OmpDirectiveSpecification &spec{DEREF(ompAlloc).BeginDir()};
    if (spec.Arguments().v.empty()) {
      if (hasEmptyList && info.dirs.size() > 1) {
        context_.Say(spec.DirName().source,
            "If multiple directives are present in an executable ALLOCATE directive, at most one of them may specify no list items"_err_en_US);
      }
      hasEmptyList = true;
    }
    for (const parser::OmpArgument &arg : spec.Arguments().v) {
      if (auto *sym{GetArgumentSymbol(arg, /*ultimate=*/true)}) {
        // Ignore these checks for structure members. They are not allowed
        // in the first place, so don't tell the users that they need to
        // be specified somewhere,
        if (IsStructureComponent(*sym)) {
          continue;
        }
        if (auto f{directiveSyms.find(sym)}; f != directiveSyms.end()) {
          parser::MessageFormattedText txt(
              "A list item on an executable ALLOCATE may only be specified once"_err_en_US);
          parser::Message message(arg.source, txt);
          message.Attach(f->second, "The list item was specified here"_en_US);
          context_.Say(std::move(message));
        } else {
          directiveSyms.insert(std::make_pair(sym, arg.source));
        }

        if (auto f{allocateSyms.find(*sym)}; f == allocateSyms.end()) {
          context_
              .Say(arg.source,
                  "A list item on an executable ALLOCATE must be specified on the associated ALLOCATE statement"_err_en_US)
              .Attach(allocSource, "The ALLOCATE statement"_en_US);
        }
      }
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpAllocateDirective &x) {
  CheckCoindexedArguments(x.BeginDir());
  const parser::OmpDirectiveSpecification &beginSpec{x.BeginDir()};
  const parser::OmpDirectiveName &dirName{beginSpec.DirName()};
  ++allocateDirectiveLevel_;

  bool isExecutable{InExecutionPart()};

  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  if (isExecutable && allocateDirectiveLevel_ == 1) {
    CheckNoOpenMPAssumption(dirName);
    if (version >= 52) {
      context_.Warn(common::UsageWarning::OpenMPUsage, dirName.source,
          "The executable form of the OpenMP ALLOCATE directive has been deprecated, please use ALLOCATORS instead"_warn_en_US);
    }
  }

  CheckIndividualAllocateDirective(x, isExecutable);

  if (isExecutable) {
    auto isOmpAllocate{[](const parser::ExecutionPartConstruct &epc) {
      if (auto *omp{GetOmp(epc)}) {
        auto odn{GetOmpDirectiveName(*omp)};
        return odn.v == llvm::omp::Directive::OMPD_allocate;
      }
      return false;
    }};

    auto &body{std::get<parser::Block>(x.t)};
    // The parser should put at most one statement in the body.
    assert(body.size() <= 1 && "Multiple statements in allocate");
    if (body.empty()) {
      context_.Say(dirName.source,
          "An executable ALLOCATE directive must be associated with an ALLOCATE statement"_err_en_US);
    } else {
      const parser::ExecutionPartConstruct &first{body.front()};
      auto [allocStmt, _]{getAllocateStmtAndSource(&body.front())};
      if (!isOmpAllocate(first) && !allocStmt) {
        parser::CharBlock source{[&]() {
          if (auto &&maybeSource{parser::GetSource(first)}) {
            return *maybeSource;
          }
          return dirName.source;
        }()};
        context_.Say(source,
            "The statement associated with executable ALLOCATE directive must be an ALLOCATE statement"_err_en_US);
      }
    }
  }
}

void OmpStructureChecker::Leave(const parser::OmpAllocateDirective &x) {
  bool isExecutable{InExecutionPart()};
  if (isExecutable && allocateDirectiveLevel_ == 1) {
    CheckExecutableAllocateDirective(x);
  }

  --allocateDirectiveLevel_;
}

void OmpStructureChecker::Enter(const parser::OmpClause::Allocator &x) {
  RequiresPositiveParameter(llvm::omp::Clause::OMPC_allocator, x.v);
}

void OmpStructureChecker::Enter(const parser::OmpClause::Allocate &x) {
  auto &modifiers{OmpGetModifiers(x.v)};
  if (auto *align{OmpGetUniqueModifier<parser::OmpAlignModifier>(modifiers)}) {
    if (const auto &v{GetIntValue(align->v)}; !v || *v <= 0) {
      context_.Say(OmpGetModifierSource(modifiers, align),
          "The alignment value should be a constant positive integer"_err_en_US);
    } else if (!llvm::isPowerOf2_64(*v)) {
      context_.Say(OmpGetModifierSource(modifiers, align),
          "The alignment value should be a power of 2"_err_en_US);
    }
  }

  // If the clause is not allowed, don't diagnose specific problems with it.
  if (!IsAllowedClause(llvm::omp::Clause::OMPC_allocate)) {
    return;
  }

  llvm::omp::Directive dirId{GetContext().directive};
  // For any list item that is specified in the allocate clause on a directive
  // other than the allocators directive, a data-sharing attribute clause that
  // may create a private copy of that list item must be specified on the same
  // directive.
  if (dirId != llvm::omp::Directive::OMPD_allocators &&
      dirId != llvm::omp::Directive::OMPD_section) {
    static llvm::omp::Clause privatizingDSAClauses[] = {
        llvm::omp::Clause::OMPC_private,
        llvm::omp::Clause::OMPC_firstprivate,
        llvm::omp::Clause::OMPC_lastprivate,
        llvm::omp::Clause::OMPC_is_device_ptr,
        llvm::omp::Clause::OMPC_use_device_ptr,
    };
    const parser::OmpDirectiveSpecification &spec{*dirStack_.back()};

    std::set<const Symbol *> privatized;
    for (auto dsaClause : privatizingDSAClauses) {
      if (auto *found{parser::omp::FindClause(spec, dsaClause)}) {
        for (auto &object : GetOmpObjectList(*found)->v) {
          if (auto *symbol{GetObjectSymbol(object)}) {
            privatized.insert(&symbol->GetUltimate());
          }
        }
      }
    }

    for (auto &object : GetOmpObjectList(x)->v) {
      if (auto *symbol{GetObjectSymbol(object)}) {
        if (!privatized.count(&symbol->GetUltimate())) {
          context_.Say(
              GetObjectSource(object).value_or(GetContext().clauseSource),
              "The ALLOCATE clause requires that '%s' must be listed in a private data-sharing attribute clause on the same directive"_err_en_US,
              symbol->name());
        }
      }
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpDeclareMapperDirective &x) {
  const parser::OmpArgumentList &args{x.v.Arguments()};
  if (args.v.size() != 1) {
    context_.Say(args.source,
        "DECLARE_MAPPER directive should have a single argument"_err_en_US);
    return;
  }

  const parser::OmpArgument &arg{args.v.front()};
  if (auto *spec{std::get_if<parser::OmpMapperSpecifier>(&arg.u)}) {
    const auto &type = std::get<parser::TypeSpec>(spec->t);
    if (!std::get_if<parser::DerivedTypeSpec>(&type.u)) {
      context_.Say(arg.source, "Type is not a derived type"_err_en_US);
    }
  } else {
    context_.Say(arg.source,
        "The argument to the DECLARE_MAPPER directive should be a mapper-specifier"_err_en_US);
  }
}

void OmpStructureChecker::CheckDeclareReduction(
    const parser::OmpDirectiveSpecification &x) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  std::string dirName{
      GetUpperName(llvm::omp::Directive::OMPD_declare_reduction, version)};

  const parser::OmpArgumentList &args{x.Arguments()};
  if (args.v.size() != 1) {
    context_.Say(args.source,
        "%s directive should have a single argument"_err_en_US, dirName);
    return;
  }

  const parser::OmpArgument &arg{args.v.front()};
  if (auto *spec{std::get_if<parser::OmpReductionSpecifier>(&arg.u)}) {
    auto &ident{std::get<parser::OmpReductionIdentifier>(spec->t)};
    using IntrinsicOperator = parser::DefinedOperator::IntrinsicOperator;
    if (auto *intOp{parser::Unwrap<IntrinsicOperator>(ident)}) {
      if (!CheckReductionIntrinsicOperator(*intOp, arg.source)) {
        context_.Say(arg.source,
            "Invalid reduction intrinsic operator in %s directive"_err_en_US,
            dirName);
      }
    }
  } else {
    context_.Say(arg.source,
        "The argument to the %s directive should be a reduction-specifier"_err_en_US,
        dirName);
  }
}

void OmpStructureChecker::Enter(const parser::OmpDeclareReductionDirective &x) {
  CheckDeclareReduction(x.v);
}

void OmpStructureChecker::Enter(const parser::OmpDeclareTargetDirective &x) {
  CheckCoindexedArguments(x.v);
  const parser::OmpDirectiveName &dirName{x.v.DirName()};

  // Check if arguments are extended-list-items.
  for (const parser::OmpArgument &arg : x.v.Arguments().v) {
    const Symbol *symbol{GetArgumentSymbol(arg, /*ultimate=*/true)};
    if (!symbol) {
      context_.Say(arg.source,
          "An argument to the DECLARE TARGET directive should be an extended-list-item"_err_en_US);
      continue;
    }
    const GenericDetails *genericDetails = symbol->detailsIf<GenericDetails>();
    if (genericDetails) {
      context_.Say(arg.source,
          "The procedure '%s' in DECLARE TARGET construct cannot be a generic name."_err_en_US,
          symbol->name());
      genericDetails->specific();
    }
    if (IsProcedurePointer(*symbol)) {
      context_.Say(arg.source,
          "The procedure '%s' in DECLARE TARGET construct cannot be a procedure pointer."_err_en_US,
          symbol->name());
    }
    const SubprogramDetails *entryDetails =
        symbol->detailsIf<SubprogramDetails>();
    if (entryDetails && entryDetails->entryScope()) {
      context_.Say(arg.source,
          "The procedure '%s' in DECLARE TARGET construct cannot be an entry name."_err_en_US,
          symbol->name());
    }
    if (IsStmtFunction(*symbol)) {
      context_.Say(arg.source,
          "The procedure '%s' in DECLARE TARGET construct cannot be a statement function."_err_en_US,
          symbol->name());
    }
  }

  // The bare form (no arguments, no clauses) is only permitted in the
  // specification part of a subroutine, function, or interface body
  // (OpenMP 5.2 §7.8.2).
  if (x.v.Arguments().v.empty() && x.v.Clauses().v.empty()) {
    const Scope &scope{GetScopingUnit(*scopeStack_.back())};
    if (scope.kind() != Scope::Kind::Subprogram) {
      context_.Say(dirName.source,
          "DECLARE TARGET directive without arguments or clauses must appear in a subroutine or function"_err_en_US);
    }
  }

  // Check if there are arguments or clauses, but not both.
  if (!x.v.Clauses().v.empty()) {
    if (!x.v.Arguments().v.empty()) {
      context_.Say(x.source,
          "DECLARE TARGET directive can have argument or clauses, but not both"_err_en_US);
    }
    SetClauseSets(llvm::omp::Directive::OMPD_declare_target);
  }
}

void OmpStructureChecker::Leave(const parser::OmpDeclareTargetDirective &x) {
  const parser::OmpDirectiveName &dirName{x.v.DirName()};

  // Handle both forms of DECLARE TARGET.
  // - Extended list: It behaves as if there was an ENTER/TO clause with the
  //   list of objects as argument. It accepts no explicit clauses.
  // - With clauses.
  for (const parser::OmpArgument &arg : x.v.Arguments().v) {
    if (auto *object{GetArgumentObject(arg)}) {
      deviceConstructFound_ = true;
      CheckTypeParamInquiry(
          dirName.source, *object, llvm::omp::Directive::OMPD_declare_target);
      CheckVarIsNotPartOfAnotherVar(dirName.source, *object);
      CheckThreadprivateOrDeclareTargetVar(*object);
    }
  }

  if (!x.v.Clauses().v.empty()) {
    const parser::OmpClause *enterClause =
        FindClause(llvm::omp::Clause::OMPC_enter);
    const parser::OmpClause *toClause = FindClause(llvm::omp::Clause::OMPC_to);
    const parser::OmpClause *linkClause =
        FindClause(llvm::omp::Clause::OMPC_link);
    const parser::OmpClause *indirectClause =
        FindClause(llvm::omp::Clause::OMPC_indirect);
    if (!enterClause && !toClause && !linkClause) {
      context_.Say(x.source,
          "If the DECLARE TARGET directive has a clause, it must contain at least one ENTER clause or LINK clause"_err_en_US);
    }
    if (indirectClause && !enterClause && !toClause) {
      context_.Say(x.source,
          "The INDIRECT clause cannot be used without the ENTER or TO clause with the DECLARE TARGET directive."_err_en_US);
    }
    llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
    if (toClause && version >= 52) {
      context_.Warn(common::UsageWarning::OpenMPDeprecated, toClause->source,
          "The usage of TO clause on DECLARE TARGET directive has been deprecated. Use ENTER clause instead."_warn_en_US);
      SetAllowedClauseOverride(llvm::omp::Clause::OMPC_to,
          llvm::omp::Directive::OMPD_declare_target, /*ignored*/ version);
    }
    if (indirectClause) {
      // The restriction applies only when the argument evaluates to true; an
      // absent argument defaults to true.
      bool isIndirect{true};
      if (const auto &indirectExpr{
              std::get<parser::OmpClause::Indirect>(indirectClause->u).v.v}) {
        const auto &parserExpr{parser::UnwrapRef<parser::Expr>(*indirectExpr)};
        if (auto &&expr{GetEvaluateExpr(parserExpr)}) {
          if (evaluate::IsConstantExpr(*expr)) {
            isIndirect = GetLogicalValue(*expr).value_or(true);
          } else {
            context_.Say(indirectClause->source,
                "The argument of the INDIRECT clause must be a constant scalar logical expression"_err_en_US);
            // Avoid a secondary DEVICE_TYPE diagnostic for an invalid argument.
            isIndirect = false;
          }
        }
      }
      // The INDIRECT clause is only allowed together with DEVICE_TYPE(ANY) (an
      // absent DEVICE_TYPE clause also implies ANY). A host- or device-only
      // procedure cannot be the target of an indirect device invocation.
      const parser::OmpClause *deviceTypeClause{
          FindClause(llvm::omp::Clause::OMPC_device_type)};
      if (isIndirect && deviceTypeClause) {
        const auto &deviceType{
            std::get<parser::OmpClause::DeviceType>(deviceTypeClause->u)};
        if (deviceType.v.v !=
            parser::OmpDeviceTypeClause::DeviceTypeDescription::Any) {
          context_.Say(x.source,
              "Only the DEVICE_TYPE(ANY) clause is allowed with the INDIRECT clause on the DECLARE TARGET directive"_err_en_US);
        }
      }
    }
  }

  bool toClauseFound{false};
  bool deviceTypeClauseFound{false};
  bool enterClauseFound{false};
  for (const parser::OmpClause &clause : x.v.Clauses().v) {
    common::visit(
        common::visitors{
            [&](const auto &c) {
              using TypeC = llvm::remove_cvref_t<decltype(c)>;
              if constexpr ( //
                  std::is_same_v<TypeC, parser::OmpClause::Enter> ||
                  std::is_same_v<TypeC, parser::OmpClause::Link> ||
                  std::is_same_v<TypeC, parser::OmpClause::To>) {
                auto &objList{*GetOmpObjectList(c)};
                CheckVarIsNotPartOfAnotherVar(dirName.source, objList, "",
                    /*checkSubstrings=*/
                    context_.langOptions().getOpenMPVersion() < 52);
                CheckThreadprivateOrDeclareTargetVar(objList);
              }
              if constexpr (std::is_same_v<TypeC, parser::OmpClause::Enter>) {
                enterClauseFound = true;
              }
              if constexpr (std::is_same_v<TypeC, parser::OmpClause::To>) {
                toClauseFound = true;
              }
            },
            [&](const parser::OmpClause::DeviceType &deviceTypeClause) {
              deviceTypeClauseFound = true;
              if (deviceTypeClause.v.v !=
                  parser::OmpDeviceTypeClause::DeviceTypeDescription::Host) {
                // Function / subroutine explicitly marked as runnable by the
                // target device.
                deviceConstructFound_ = true;
              }
            },
        },
        clause.u);

    if ((toClauseFound || enterClauseFound) && !deviceTypeClauseFound) {
      deviceConstructFound_ = true;
    }
  }
}

void OmpStructureChecker::Enter(const parser::OpenMPDispatchConstruct &x) {
  const auto &block{std::get<parser::Block>(x.t)};

  if (block.empty()) {
    context_.Say(x.source,
        "The DISPATCH construct should contain a single function or subroutine call"_err_en_US);
    return;
  }

  bool passChecks{false};
  omp::SourcedActionStmt action{omp::GetActionStmt(block)};
  if (const auto *assignStmt{
          parser::Unwrap<parser::AssignmentStmt>(*action.stmt())}) {
    if (parser::Unwrap<parser::FunctionReference>(assignStmt->t)) {
      passChecks = true;
    }
  } else if (parser::Unwrap<parser::CallStmt>(*action.stmt())) {
    passChecks = true;
  }

  if (!passChecks) {
    context_.Say(action.source,
        "The body of the DISPATCH construct should be a function or a subroutine call"_err_en_US);
  }
}

void OmpStructureChecker::Enter(const parser::OmpErrorDirective &x) {
  const OmpErrorArgs args{GetErrorDirectiveArgs(x)};

  // The AT(execution) form (non-default) is handled at run time.
  if (args.at != parser::OmpAtClause::ActionTime::Compilation) {
    return;
  }

  std::optional<std::string> message;
  if (args.message) {
    if (auto expr{GetEvaluateExpr(*args.message)}) {
      if (auto val{evaluate::GetScalarConstantValue<evaluate::Ascii>(
              evaluate::AsciiKind, *expr)}) {
        message = val->AsStdString();
      }
    }
  }

  if (args.severity == parser::OmpSeverityClause::SevLevel::Warning) {
    context_.Say(x.v.source, "%s"_warn_en_US, message.value_or("WARNING"));
  } else {
    context_.Say(x.v.source, "%s"_err_en_US, message.value_or("ERROR"));
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::At &x) {
  if (GetDirectiveNest(DeclarativeNest) > 0) {
    if (x.v.v == parser::OmpAtClause::ActionTime::Execution) {
      context_.Say(GetContext().clauseSource,
          "The ERROR directive with AT(EXECUTION) cannot appear in the specification part"_err_en_US);
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::Message &x) {
  if (const auto expr{GetEvaluateExpr(x.v.v)}) {
    const std::optional<evaluate::DynamicType> type{expr->GetType()};
    if (!type || type->category() != evaluate::TypeCategory::Character) {
      context_.Say(GetContext().clauseSource,
          "The MESSAGE clause expression must be of type CHARACTER"_err_en_US);
    } else if (expr->Rank() != 0) {
      context_.Say(GetContext().clauseSource,
          "The MESSAGE clause expression must be scalar"_err_en_US);
    } else if (type->kind() !=
        context_.defaultKinds().GetDefaultKind(
            evaluate::TypeCategory::Character)) {
      context_.Say(GetContext().clauseSource,
          "The MESSAGE clause expression must be of default character kind"_err_en_US);
    }
  }
}

void OmpStructureChecker::Enter(const parser::OpenMPAllocatorsConstruct &x) {
  const parser::OmpDirectiveSpecification &beginSpec{x.BeginDir()};
  const parser::OmpDirectiveName &dirName{beginSpec.DirName()};

  for (const auto &clause : beginSpec.Clauses().v) {
    auto *alloc{std::get_if<parser::OmpClause::Allocate>(&clause.u)};
    if (!alloc) {
      continue;
    }
    using OmpAllocatorSimpleModifier = parser::OmpAllocatorSimpleModifier;
    using OmpAllocatorComplexModifier = parser::OmpAllocatorComplexModifier;

    if (InTargetRegion()) {
      auto &modifiers{OmpGetModifiers(alloc->v)};
      bool hasAllocator{
          OmpGetUniqueModifier<OmpAllocatorSimpleModifier>(modifiers) ||
          OmpGetUniqueModifier<OmpAllocatorComplexModifier>(modifiers)};
      bool hasDynAllocators{
          HasRequires(llvm::omp::Clause::OMPC_dynamic_allocators)};
      if (!hasAllocator && !hasDynAllocators) {
        context_.Say(clause.source,
            "An ALLOCATE clause in a TARGET region must specify an allocator or REQUIRES(DYNAMIC_ALLOCATORS) must be specified"_err_en_US);
      }
    }
  }

  auto &body{std::get<parser::Block>(x.t)};
  // The parser should put at most one statement in the body.
  assert(body.size() <= 1 && "Malformed body in allocators");
  if (body.empty()) {
    context_.Say(dirName.source,
        "The body of an ALLOCATORS construct should be an ALLOCATE statement"_err_en_US);
    return;
  }

  auto [allocStmt, allocSource]{getAllocateStmtAndSource(&body.front())};
  if (!allocStmt) {
    parser::CharBlock source{[&]() {
      if (auto &&maybeSource{parser::GetSource(body.front())}) {
        return *maybeSource;
      }
      return dirName.source;
    }()};
    context_.Say(source,
        "The body of an ALLOCATORS construct should be an ALLOCATE statement"_err_en_US);
    return;
  }

  UnorderedSymbolSet allocateSyms{GetNonComponentSymbols(*allocStmt)};
  for (const auto &clause : beginSpec.Clauses().v) {
    auto *alloc{std::get_if<parser::OmpClause::Allocate>(&clause.u)};
    if (!alloc) {
      continue;
    }
    for (auto &object : DEREF(GetOmpObjectList(clause)).v) {
      CheckVarIsNotPartOfAnotherVar(dirName.source, object);
      if (auto *symbol{GetObjectSymbol(object, /*ultimate=*/true)}) {
        if (IsStructureComponent(*symbol)) {
          continue;
        }
        parser::CharBlock source{[&]() {
          if (auto &&objectSource{GetObjectSource(object)}) {
            return *objectSource;
          }
          return clause.source;
        }()};
        if (!IsTypeParamInquiry(*symbol)) {
          if (auto f{allocateSyms.find(*symbol)}; f == allocateSyms.end()) {
            context_
                .Say(source,
                    "A list item in an ALLOCATORS construct must be specified on the associated ALLOCATE statement"_err_en_US)
                .Attach(allocSource, "The ALLOCATE statement"_en_US);
          }
        }
      }
    }
  }
}

void OmpStructureChecker::CheckScan(
    const parser::OpenMPSimpleStandaloneConstruct &x) {
  if (!CurrentDirectiveIsNested() ||
      !llvm::omp::scanParentAllowedSet.test(GetContextParent().directive)) {
    context_.Say(x.source,
        "Orphaned SCAN directives are prohibited; perhaps you forgot "
        "to enclose the directive in to a WORKSHARING LOOP, a WORKSHARING "
        "LOOP SIMD or a SIMD directive."_err_en_US);
  }
}

void OmpStructureChecker::CheckBarrierNesting(
    const parser::OpenMPSimpleStandaloneConstruct &x) {
  // A barrier region may not be `closely nested` inside a worksharing, loop,
  // task, taskloop, critical, ordered, atomic, or master region.
  // TODO:  Expand the check to include `LOOP` construct as well when it is
  // supported.
  if (IsCloselyNestedRegion(llvm::omp::nestedBarrierErrSet)) {
    context_.Say(x.v.DirName().source,
        "`BARRIER` region may not be closely nested inside of `WORKSHARING`, "
        "`LOOP`, `TASK`, `TASKLOOP`,"
        "`CRITICAL`, `ORDERED`, `ATOMIC` or `MASTER` region."_err_en_US);
  }
}

void OmpStructureChecker::ChecksOnOrderedAsStandalone() {
  if (FindClause(llvm::omp::Clause::OMPC_threads) ||
      FindClause(llvm::omp::Clause::OMPC_simd)) {
    context_.Say(GetContext().clauseSource,
        "THREADS and SIMD clauses are not allowed when ORDERED construct is a standalone construct with no ORDERED region"_err_en_US);
  }

  int dependSinkCount{0}, dependSourceCount{0};
  bool exclusiveShown{false}, duplicateSourceShown{false};

  auto visitDoacross{[&](const parser::OmpDoacross &doa,
                         const parser::CharBlock &src) {
    // Modifiers should have been verified by now.
    auto &modifiers{OmpGetModifiers(doa)};
    if (auto *source{
            OmpGetUniqueModifier<parser::OmpDependenceType>(modifiers)}) {
      if (source->v == parser::OmpDependenceType::Value::Source) {
        ++dependSourceCount;
      } else {
        ++dependSinkCount;
      }
    }
    if (!exclusiveShown && dependSinkCount > 0 && dependSourceCount > 0) {
      exclusiveShown = true;
      context_.Say(src,
          "The SINK and SOURCE dependence types are mutually exclusive"_err_en_US);
    }
    if (!duplicateSourceShown && dependSourceCount > 1) {
      duplicateSourceShown = true;
      context_.Say(src,
          "At most one SOURCE dependence type can appear on ORDERED directive"_err_en_US);
    }
  }};

  // Visit the DEPEND and DOACROSS clauses.
  for (auto [_, clause] : FindClauses(llvm::omp::Clause::OMPC_depend)) {
    const auto &dependClause{std::get<parser::OmpClause::Depend>(clause->u)};
    if (auto *doAcross{std::get_if<parser::OmpDoacross>(&dependClause.v.u)}) {
      visitDoacross(*doAcross, clause->source);
    } else {
      context_.Say(clause->source,
          "Only SINK or SOURCE dependence types are allowed when ORDERED construct is a standalone construct with no ORDERED region"_err_en_US);
    }
  }
  for (auto [_, clause] : FindClauses(llvm::omp::Clause::OMPC_doacross)) {
    auto &doaClause{std::get<parser::OmpClause::Doacross>(clause->u)};
    visitDoacross(doaClause.v.v, clause->source);
  }

  bool isNestedInDoOrderedWithPara{false};
  if (CurrentDirectiveIsNested() &&
      llvm::omp::nestedOrderedDoAllowedSet.test(GetContextParent().directive)) {
    if (const auto *clause{
            FindClause(GetContextParent(), llvm::omp::Clause::OMPC_ordered)}) {
      const auto &orderedClause{
          std::get<parser::OmpClause::Ordered>(clause->u)};
      const auto orderedValue{GetIntValue(orderedClause.v)};
      if (orderedValue > 0) {
        isNestedInDoOrderedWithPara = true;
        CheckOrderedDependClause(orderedValue);
      }
    }
  }

  if (FindClause(llvm::omp::Clause::OMPC_depend) &&
      !isNestedInDoOrderedWithPara) {
    context_.Say(GetContext().clauseSource,
        "An ORDERED construct with the DEPEND clause must be closely nested "
        "in a worksharing-loop (or parallel worksharing-loop) construct with "
        "ORDERED clause with a parameter"_err_en_US);
  }
}

void OmpStructureChecker::CheckOrderedDependClause(
    std::optional<int64_t> orderedValue) {
  auto visitDoacross{[&](const parser::OmpDoacross &doa,
                         const parser::CharBlock &src) {
    auto &modifiers{OmpGetModifiers(doa)};
    auto *depType{OmpGetUniqueModifier<parser::OmpDependenceType>(modifiers)};
    assert(depType && "Expecting dependence-type");
    if (depType->v == parser::OmpDependenceType::Value::Sink) {
      auto &iterVec{std::get<std::optional<parser::OmpIterationVector>>(doa.t)};
      if (iterVec) {
        int64_t numVar = iterVec->v.size();
        if (orderedValue != numVar) {
          context_.Say(src,
              "The number of variables in the SINK iteration vector does not match the parameter specified in ORDERED clause"_err_en_US);
        }
      }
    }
  }};
  for (auto [_, clause] : FindClauses(llvm::omp::Clause::OMPC_depend)) {
    auto &dependClause{std::get<parser::OmpClause::Depend>(clause->u)};
    if (auto *doAcross{std::get_if<parser::OmpDoacross>(&dependClause.v.u)}) {
      visitDoacross(*doAcross, clause->source);
    }
  }
  for (auto [_, clause] : FindClauses(llvm::omp::Clause::OMPC_doacross)) {
    auto &doaClause{std::get<parser::OmpClause::Doacross>(clause->u)};
    visitDoacross(doaClause.v.v, clause->source);
  }
}

void OmpStructureChecker::CheckTargetUpdate() {
  const parser::OmpClause *toWrapper{FindClause(llvm::omp::Clause::OMPC_to)};
  const parser::OmpClause *fromWrapper{
      FindClause(llvm::omp::Clause::OMPC_from)};
  if (toWrapper && fromWrapper) {
    SymbolSourceMap toSymbols, fromSymbols;
    GetSymbolsInObjectList(*GetOmpObjectList(*fromWrapper), fromSymbols);
    GetSymbolsInObjectList(*GetOmpObjectList(*toWrapper), toSymbols);

    for (auto &[symbol, source] : toSymbols) {
      auto fromSymbol{fromSymbols.find(symbol)};
      if (fromSymbol != fromSymbols.end()) {
        context_.Say(source,
            "A list item ('%s') can only appear in a TO or FROM clause, but not in both."_err_en_US,
            symbol->name());
        context_.Say(source, "'%s' appears in the TO clause."_because_en_US,
            symbol->name());
        context_.Say(fromSymbol->second,
            "'%s' appears in the FROM clause."_because_en_US,
            fromSymbol->first->name());
      }
    }
  }
}

namespace {
struct TaskgraphVisitor {
  TaskgraphVisitor(SemanticsContext &context) : context_(context) {}

  template <typename T> bool Pre(const T &) { return true; }
  template <typename T> void Post(const T &) {}

  bool Pre(const parser::OpenMPConstruct &x) {
    parser::OmpDirectiveName name{GetOmpDirectiveName(x)};
    llvm::ArrayRef<llvm::omp::Directive> leafs{getLeafConstructsOrSelf(name.v)};

    if (!IsTaskGenerating(leafs)) {
      context_.Say(name.source,
          "Only task-generating constructs are allowed inside TASKGRAPH region"_err_en_US);
      // Only visit top-level constructs.
      return false;
    }

    const parser::OmpDirectiveSpecification &dirSpec{GetDirSpec(x)};

    // Most restrictions apply to replayable constructs. All constructs are
    // replayable unless REPLAYABLE(false) is present.
    bool isReplayable{IsReplayable(dirSpec)};
    const parser::OmpClause *nogroup{nullptr};

    for (const parser::OmpClause &clause : dirSpec.Clauses().v) {
      switch (clause.Id()) {
      case llvm::omp::Clause::OMPC_transparent:
        if (isReplayable) {
          CheckTransparent(clause);
        }
        break;
      case llvm::omp::Clause::OMPC_detach:
        if (isReplayable) {
          context_.Say(clause.source,
              "Detachable replayable tasks are not allowed in a TASKGRAPH region"_err_en_US);
        }
        break;
      case llvm::omp::Clause::OMPC_if:
        if (isReplayable) {
          CheckIf(clause, leafs);
        }
        break;
      case llvm::omp::Clause::OMPC_nogroup:
        nogroup = &clause;
        break;
      default:
        break;
      }
    }

    llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
    bool allowsNogroup{IsClauseAllowedOnDirective(
        llvm::omp::Clause::OMPC_nogroup, leafs[0], version, &context_)};

    if (allowsNogroup) {
      if (!nogroup) {
        context_.Say(dirSpec.source,
            "The NOGROUP clause must be specified on every construct in a TASKGRAPH region that could be enclosed in an implicit TASKGROUP"_err_en_US);
      }
    }

    // Only visit top-level constructs.
    return false;
  }

private:
  const parser::OmpDirectiveSpecification &GetDirSpec(
      const parser::OpenMPConstruct &x) const {
    return common::visit(
        common::visitors{
            [&](const parser::OmpBlockConstruct &y)
                -> const parser::OmpDirectiveSpecification & {
              return y.BeginDir();
            },
            [&](const parser::OpenMPLoopConstruct &y)
                -> const parser::OmpDirectiveSpecification & {
              return y.BeginDir();
            },
            [&](const parser::OpenMPStandaloneConstruct &y)
                -> const parser::OmpDirectiveSpecification & {
              return std::get<parser::OpenMPSimpleStandaloneConstruct>(y.u).v;
            },
            [&](const auto &) -> const parser::OmpDirectiveSpecification & {
              llvm_unreachable("Invalid construct");
            },
        },
        x.u);
  }

  bool IsTaskGenerating(llvm::ArrayRef<llvm::omp::Directive> leafs) const {
    const static llvm::omp::Directive taskGen[] = {
        llvm::omp::Directive::OMPD_target,
        llvm::omp::Directive::OMPD_target_data,
        llvm::omp::Directive::OMPD_target_enter_data,
        llvm::omp::Directive::OMPD_target_exit_data,
        llvm::omp::Directive::OMPD_target_update,
        llvm::omp::Directive::OMPD_task,
        llvm::omp::Directive::OMPD_taskloop,
    };
    return llvm::all_of(leafs,
        [](llvm::omp::Directive d) { return llvm::is_contained(taskGen, d); });
  }

  bool IsReplayable(const parser::OmpDirectiveSpecification &dirSpec) const {
    for (const parser::OmpClause &clause : dirSpec.Clauses().v) {
      if (clause.Id() != llvm::omp::Clause::OMPC_replayable) {
        continue;
      }
      if (auto &repl{std::get<parser::OmpClause::Replayable>(clause.u).v}) {
        // Scalar<Logical<Constant<indirection<Expr>>>>
        const auto &parserExpr{parser::UnwrapRef<parser::Expr>(repl)};
        if (auto &&expr{GetEvaluateExpr(parserExpr)}) {
          return GetLogicalValue(*expr).value_or(true);
        }
      }
      break;
    }
    return true;
  }

  void CheckTransparent(const parser::OmpClause &clause) const {
    bool isTransparent{true};
    if (auto &transp{std::get<parser::OmpClause::Transparent>(clause.u).v}) {
      // Scalar<Integer<indirection<Expr>>>
      const auto &parserExpr{parser::UnwrapRef<parser::Expr>(transp)};
      if (auto &&expr{GetEvaluateExpr(parserExpr)}) {
        // If the argument is omp_not_impex (defined as 0), then
        // the task is not transparent, otherwise it is.
        const int64_t omp_not_impex{0};
        if (auto &&val{evaluate::ToInt64(*expr)}) {
          isTransparent = *val != omp_not_impex;
        }
      }
    }
    if (isTransparent) {
      context_.Say(clause.source,
          "Transparent replayable tasks are not allowed in a TASKGRAPH region"_err_en_US);
    }
  }

  void CheckIf(const parser::OmpClause &clause,
      llvm::ArrayRef<llvm::omp::Directive> leafs) const {
    // The only constructs that can generate undeferred tasks (via IF clause)
    // are TASK and TASKLOOP.
    if (leafs[0] != llvm::omp::Directive::OMPD_task &&
        leafs[0] != llvm::omp::Directive::OMPD_taskloop) {
      return;
    }

    auto &&ifc{std::get<parser::OmpClause::If>(clause.u)};
    // Check if there is a directive-name-modifier first.
    auto &modifiers{OmpGetModifiers(ifc.v)};
    if (auto *dnm{OmpGetUniqueModifier<parser::OmpDirectiveNameModifier>(
            modifiers)}) {
      llvm::omp::Directive sub{dnm->v};
      auto subLeafs{llvm::omp::getLeafConstructsOrSelf(sub)};
      // Only interested in the outermost constructs. The body of the created
      // task is not a part of the TASKGRAPH region.
      if (subLeafs[0] != leafs[0]) {
        return;
      }
    }
    // Scalar<Logical<indirection<Expr>>>
    const auto &parserExpr{parser::UnwrapRef<parser::Expr>(
        std::get<parser::ScalarLogicalExpr>(ifc.v.t))};
    if (auto &&expr{GetEvaluateExpr(parserExpr)}) {
      // If the value is known to be false, an undeferred task will be
      // generated.
      if (!GetLogicalValue(*expr).value_or(true)) {
        context_.Say(clause.source,
            "Undeferred replayable tasks are not allowed in a TASKGRAPH region"_err_en_US);
      }
    }
  }

  SemanticsContext &context_;
};
} // namespace

void OmpStructureChecker::CheckTaskgraph(const parser::OmpBlockConstruct &x) {
  const parser::Block &block{std::get<parser::Block>(x.t)};

  TaskgraphVisitor visitor{context_};
  parser::Walk(block, visitor);
}

void OmpStructureChecker::CheckTaskDependenceType(
    const parser::OmpTaskDependenceType::Value &x) {
  // Common checks for task-dependence-type (DEPEND and UPDATE clauses).
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  llvm::omp::Version since;

  switch (x) {
  case parser::OmpTaskDependenceType::Value::In:
  case parser::OmpTaskDependenceType::Value::Out:
  case parser::OmpTaskDependenceType::Value::Inout:
    break;
  case parser::OmpTaskDependenceType::Value::Mutexinoutset:
  case parser::OmpTaskDependenceType::Value::Depobj:
    since = llvm::omp::Version(50);
    break;
  case parser::OmpTaskDependenceType::Value::Inoutset:
    since = llvm::omp::Version(52);
    break;
  }

  if (version < since) {
    context_.Say(GetContext().clauseSource,
        "%s task dependence type is not supported in %s, %s"_warn_en_US,
        parser::ToUpperCaseLetters(EnumToString(x)), ThisVersion(version),
        TryVersion(since));
  }
}

void OmpStructureChecker::Enter(
    const parser::OpenMPSimpleStandaloneConstruct &x) {
  const auto &dir{std::get<parser::OmpDirectiveName>(x.v.t)};
  switch (dir.v) {
  case llvm::omp::Directive::OMPD_barrier:
    CheckBarrierNesting(x);
    break;
  case llvm::omp::Directive::OMPD_scan:
    CheckScan(x);
    break;
  default:
    break;
  }
}

void OmpStructureChecker::Leave(
    const parser::OpenMPSimpleStandaloneConstruct &x) {
  switch (GetContext().directive) {
  case llvm::omp::Directive::OMPD_ordered_standalone:
    // [5.1] 2.19.9 Ordered Construct Restriction
    ChecksOnOrderedAsStandalone();
    break;
  case llvm::omp::Directive::OMPD_target_update:
    CheckTargetUpdate();
    break;
  default:
    break;
  }
}

void OmpStructureChecker::Leave(const parser::OpenMPFlushConstruct &x) {
  CheckCoindexedArguments(x.v);
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  auto &flushList{std::get<std::optional<parser::OmpArgumentList>>(x.v.t)};
  std::string flushName{
      GetUpperName(llvm::omp::Directive::OMPD_flush, version)};

  auto &mdesc{llvm::omp::getDescriptor(llvm::omp::ClauseSet::MemoryOrder)};
  llvm::omp::Clauses memOrder{mdesc.getClauses(version)};

  auto isVariableListItemOrCommonBlock{[](const Symbol &sym) {
    return IsVariableListItem(sym) ||
        sym.detailsIf<semantics::CommonBlockDetails>();
  }};

  if (flushList) {
    for (const parser::OmpArgument &arg : flushList->v) {
      if (auto *sym{GetArgumentSymbol(arg, /*ultimate=*/true)};
          sym && !isVariableListItemOrCommonBlock(*sym)) {
        context_.Say(arg.source,
            "FLUSH argument must be a variable list item"_err_en_US);
      }
    }

    for (const parser::OmpClause &clause : x.v.Clauses().v) {
      if (memOrder.test(clause.Id())) {
        context_.Say(flushList->source,
            "If a '%s' clause is specified, list items must not be specified on the %s directive"_err_en_US,
            mdesc.getName(), flushName);
        break;
      }
    }
  }

  for (const parser::OmpClause &clause : x.v.Clauses().v) {
    llvm::omp::Clause clauseId{clause.Id()};
    if (clauseId == llvm::omp::Clause::OMPC_relaxed) {
      context_.Say(clause.source, "'%s' cannot be %s on %s directive"_err_en_US,
          mdesc.getName(),
          GetUpperName(llvm::omp::Clause::OMPC_relaxed, version), flushName);
    }
  }

  if (version >= 52) {
    auto &flags{std::get<parser::OmpDirectiveSpecification::Flags>(x.v.t)};
    if (flags.test(parser::OmpDirectiveSpecification::Flag::DeprecatedSyntax)) {
      context_.Say(x.source,
          "The syntax \"FLUSH clause (object, ...)\" has been deprecated, use \"%s(object, ...) clause\" instead"_warn_en_US,
          flushName);
    }
  }
}

void OmpStructureChecker::Enter(const parser::OpenMPCancelConstruct &x) {
  auto &dirName{std::get<parser::OmpDirectiveName>(x.v.t)};
  auto &maybeClauses{std::get<std::optional<parser::OmpClauseList>>(x.v.t)};

  if (auto maybeConstruct{GetCancelType(
          llvm::omp::Directive::OMPD_cancel, x.source, maybeClauses)}) {
    CheckCancellationNest(dirName.source, *maybeConstruct);

    if (CurrentDirectiveIsNested()) {
      // nowait can be put on the end directive rather than the start directive
      // so we need to check both
      auto getParentClauses{[&]() {
        const DirectiveContext &parent{GetContextParent()};
        return llvm::concat<const llvm::omp::Clause>(
            parent.actualClauses, parent.endDirectiveClauses);
      }};

      if (llvm::omp::nestedCancelDoAllowedSet.test(*maybeConstruct)) {
        for (llvm::omp::Clause clause : getParentClauses()) {
          if (clause == llvm::omp::Clause::OMPC_nowait) {
            context_.Say(dirName.source,
                "The CANCEL construct cannot be nested inside of a worksharing construct with the NOWAIT clause"_err_en_US);
          }
          if (clause == llvm::omp::Clause::OMPC_ordered) {
            context_.Say(dirName.source,
                "The CANCEL construct cannot be nested inside of a worksharing construct with the ORDERED clause"_err_en_US);
          }
        }
      } else if (llvm::omp::nestedCancelSectionsAllowedSet.test(
                     *maybeConstruct)) {
        for (llvm::omp::Clause clause : getParentClauses()) {
          if (clause == llvm::omp::Clause::OMPC_nowait) {
            context_.Say(dirName.source,
                "The CANCEL construct cannot be nested inside of a worksharing construct with the NOWAIT clause"_err_en_US);
          }
        }
      }
    }
  }
}

void OmpStructureChecker::Enter(const parser::OpenMPCriticalConstruct &x) {
  const parser::OmpBeginDirective &beginSpec{x.BeginDir()};
  const std::optional<parser::OmpEndDirective> &endSpec{x.EndDir()};

  const auto &block{std::get<parser::Block>(x.t)};
  CheckNoBranching(
      block, llvm::omp::Directive::OMPD_critical, beginSpec.DirName().source);

  auto getNameFromArg{[](const parser::OmpArgument &arg) {
    if (auto *object{GetArgumentObject(arg)}) {
      if (auto *designator{GetDesignatorFromObj(*object)}) {
        return parser::GetDesignatorNameIfDataRef(*designator);
      } else if (auto *locator{GetLocatorFromObj(*object)}) {
        if (auto *res{
                std::get_if<parser::OmpReservedIdentifier>(&locator->u)}) {
          return &res->v;
        }
      }
    }
    return static_cast<const parser::Name *>(nullptr);
  }};

  auto checkArgumentList{[&](const parser::OmpArgumentList &args) {
    if (args.v.size() > 1) {
      context_.Say(args.source,
          "Only a single argument is allowed in CRITICAL directive"_err_en_US);
    } else if (!args.v.empty()) {
      if (!getNameFromArg(args.v.front())) {
        context_.Say(args.v.front().source,
            "CRITICAL argument should be a name"_err_en_US);
      }
    }
  }};

  const parser::Name *beginName{nullptr};
  const parser::Name *endName{nullptr};

  auto &beginArgs{beginSpec.Arguments()};
  checkArgumentList(beginArgs);

  if (!beginArgs.v.empty()) {
    beginName = getNameFromArg(beginArgs.v.front());
  }

  if (endSpec) {
    auto &endArgs{endSpec->Arguments()};
    checkArgumentList(endArgs);

    if (beginArgs.v.empty() != endArgs.v.empty()) {
      parser::CharBlock source{
          beginArgs.v.empty() ? endArgs.source : beginArgs.source};
      context_.Say(source,
          "Either both CRITICAL and END CRITICAL should have an argument, or none of them should"_err_en_US);
    } else if (!beginArgs.v.empty()) {
      endName = getNameFromArg(endArgs.v.front());
      if (beginName && endName) {
        if (beginName->ToString() != endName->ToString()) {
          context_.Say(endName->source,
              "The names on CRITICAL and END CRITICAL must match"_err_en_US);
        }
      }
    }
  }

  for (auto &clause : beginSpec.Clauses().v) {
    auto *hint{std::get_if<parser::OmpClause::Hint>(&clause.u)};
    if (!hint) {
      continue;
    }
    const int64_t OmpSyncHintNone = 0; // omp_sync_hint_none
    std::optional<int64_t> hintValue{GetIntValue(hint->v.v)};
    if (hintValue && *hintValue != OmpSyncHintNone) {
      // Emit a diagnostic if the name is missing, and point to the directive
      // with a missing name.
      parser::CharBlock source;
      if (!beginName) {
        source = beginSpec.DirName().source;
      } else if (endSpec && !endName) {
        source = endSpec->DirName().source;
      }

      if (!source.empty()) {
        context_.Say(source,
            "When HINT other than 'omp_sync_hint_none' is present, CRITICAL directive should have a name"_err_en_US);
      }
    }
  }
}

void OmpStructureChecker::Enter(
    const parser::OmpClause::CancellationConstructType &x) {
  llvm::omp::Directive dir{GetContext().directive};
  auto &dirName{std::get<parser::OmpDirectiveName>(x.v.t)};
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  if (dir != llvm::omp::Directive::OMPD_cancel &&
      dir != llvm::omp::Directive::OMPD_cancellation_point) {
    // Do not call CheckAllowed because in case of an error it will print
    // "CANCELLATION_CONSTRUCT_TYPE" as the clause name instead of the
    // contained construct name.
    context_.Say(dirName.source, "%s cannot follow %s"_err_en_US,
        parser::omp::GetUpperName(dirName.v, version),
        parser::omp::GetUpperName(dir, version));
  } else {
    switch (dirName.v) {
    case llvm::omp::Directive::OMPD_do:
    case llvm::omp::Directive::OMPD_parallel:
    case llvm::omp::Directive::OMPD_sections:
    case llvm::omp::Directive::OMPD_taskgroup:
      break;
    default:
      context_.Say(dirName.source,
          "%s is not a cancellable construct"_err_en_US,
          parser::omp::GetUpperName(dirName.v, version));
      break;
    }
  }
}

void OmpStructureChecker::Enter(
    const parser::OpenMPCancellationPointConstruct &x) {
  auto &dirName{std::get<parser::OmpDirectiveName>(x.v.t)};
  auto &maybeClauses{std::get<std::optional<parser::OmpClauseList>>(x.v.t)};

  if (auto maybeConstruct{
          GetCancelType(llvm::omp::Directive::OMPD_cancellation_point, x.source,
              maybeClauses)}) {
    CheckCancellationNest(dirName.source, *maybeConstruct);
  }
}

std::optional<llvm::omp::Directive> OmpStructureChecker::GetCancelType(
    llvm::omp::Directive cancelDir, const parser::CharBlock &cancelSource,
    const std::optional<parser::OmpClauseList> &maybeClauses) {
  if (!maybeClauses) {
    return std::nullopt;
  }
  // Given clauses from CANCEL or CANCELLATION_POINT, identify the construct
  // to which the cancellation applies.
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  std::optional<llvm::omp::Directive> cancelee;
  std::string cancelName{parser::omp::GetUpperName(cancelDir, version)};

  for (const parser::OmpClause &clause : maybeClauses->v) {
    using CancellationConstructType =
        parser::OmpClause::CancellationConstructType;
    if (auto *cctype{std::get_if<CancellationConstructType>(&clause.u)}) {
      if (cancelee) {
        return std::nullopt;
      }
      cancelee = std::get<parser::OmpDirectiveName>(cctype->v.t).v;
    }
  }

  if (!cancelee) {
    return std::nullopt;
  }
  return cancelee;
}

void OmpStructureChecker::CheckCancellationNest(
    const parser::CharBlock &source, llvm::omp::Directive type) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  std::string typeName{parser::omp::GetUpperName(type, version)};

  if (CurrentDirectiveIsNested()) {
    // If construct-type-clause is taskgroup, the cancellation construct must be
    // closely nested inside a task or a taskloop construct and the cancellation
    // region must be closely nested inside a taskgroup region. If
    // construct-type-clause is sections, the cancellation construct must be
    // closely nested inside a sections or section construct. Otherwise, the
    // cancellation construct must be closely nested inside an OpenMP construct
    // that matches the type specified in construct-type-clause of the
    // cancellation construct.
    bool eligibleCancellation{false};

    switch (type) {
    case llvm::omp::Directive::OMPD_taskgroup:
      if (llvm::omp::nestedCancelTaskgroupAllowedSet.test(
              GetContextParent().directive)) {
        eligibleCancellation = true;
        if (dirContext_.size() >= 3) {
          // Check if the cancellation region is closely nested inside a
          // taskgroup region when there are more than two levels of directives
          // in the directive context stack.
          if (GetContextParent().directive == llvm::omp::Directive::OMPD_task ||
              FindClauseParent(llvm::omp::Clause::OMPC_nogroup)) {
            for (int i = dirContext_.size() - 3; i >= 0; i--) {
              if (dirContext_[i].directive ==
                  llvm::omp::Directive::OMPD_taskgroup) {
                break;
              }
              if (llvm::omp::nestedCancelParallelAllowedSet.test(
                      dirContext_[i].directive)) {
                eligibleCancellation = false;
                break;
              }
            }
          }
        }
      }
      if (!eligibleCancellation) {
        context_.Say(source,
            "With %s clause, %s construct must be closely nested inside TASK or TASKLOOP construct and %s region must be closely nested inside TASKGROUP region"_err_en_US,
            typeName, ContextDirectiveAsFortran(), ContextDirectiveAsFortran());
      }
      return;
    case llvm::omp::Directive::OMPD_sections:
      if (llvm::omp::nestedCancelSectionsAllowedSet.test(
              GetContextParent().directive)) {
        eligibleCancellation = true;
      }
      break;
    case llvm::omp::Directive::OMPD_do:
      if (llvm::omp::nestedCancelDoAllowedSet.test(
              GetContextParent().directive)) {
        eligibleCancellation = true;
      }
      break;
    case llvm::omp::Directive::OMPD_parallel:
      if (llvm::omp::nestedCancelParallelAllowedSet.test(
              GetContextParent().directive)) {
        eligibleCancellation = true;
      }
      break;
    default:
      // This is diagnosed later.
      return;
    }
    if (!eligibleCancellation) {
      context_.Say(source,
          "With %s clause, %s construct cannot be closely nested inside %s construct"_err_en_US,
          typeName, ContextDirectiveAsFortran(),
          parser::omp::GetUpperName(GetContextParent().directive, version));
    }
  } else {
    // The cancellation directive cannot be orphaned.
    switch (type) {
    case llvm::omp::Directive::OMPD_taskgroup:
      context_.Say(source,
          "%s %s directive is not closely nested inside TASK or TASKLOOP"_err_en_US,
          ContextDirectiveAsFortran(), typeName);
      break;
    case llvm::omp::Directive::OMPD_sections:
      context_.Say(source,
          "%s %s directive is not closely nested inside SECTION or SECTIONS"_err_en_US,
          ContextDirectiveAsFortran(), typeName);
      break;
    case llvm::omp::Directive::OMPD_do:
      context_.Say(source,
          "%s %s directive is not closely nested inside the construct that matches the DO clause type"_err_en_US,
          ContextDirectiveAsFortran(), typeName);
      break;
    case llvm::omp::Directive::OMPD_parallel:
      context_.Say(source,
          "%s %s directive is not closely nested inside the construct that matches the PARALLEL clause type"_err_en_US,
          ContextDirectiveAsFortran(), typeName);
      break;
    default:
      // This is diagnosed later.
      return;
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClauseList &) {
  ifLeafs_.clear();
}

// Clauses
// Mainly categorized as
// 1. Checks on 'OmpClauseList' from 'parse-tree.h'.
// 2. Checks on clauses which fall under 'struct OmpClause' from parse-tree.h.
// 3. Checks on clauses which are not in 'struct OmpClause' from parse-tree.h.

// Warns the user that on certain constructs, decomposition of OpenMP clauses
// may create counterintuitive behaviour.
void OmpStructureChecker::ClauseDecompPortabilityWarn(
    SemanticsContext &context_) {
  if (!context_.ShouldWarn(common::UsageWarning::Portability))
    return;

  // On a composite do simd construct, using the firstprivate and lastprivate
  // clauses on the same variables causes the variable to be uninitialised in
  // the associated body.
  if (llvm::omp::allDoSimdSet.test(GetContext().directive)) {
    SymbolSourceMap firstprivateSymbols, lastprivateSymbols;
    for (auto [_, clause] : FindClauses(llvm::omp::Clause::OMPC_firstprivate)) {
      GetSymbolsInObjectList(*GetOmpObjectList(*clause), firstprivateSymbols);
    }
    for (auto [_, clause] : FindClauses(llvm::omp::Clause::OMPC_lastprivate)) {
      GetSymbolsInObjectList(*GetOmpObjectList(*clause), lastprivateSymbols);
    }
    for (const auto &[symbol, source] : lastprivateSymbols) {
      // Erasing all occurrences emits only one warning per variable.
      if (firstprivateSymbols.erase(symbol)) {
        context_.Warn(common::UsageWarning::Portability, source,
            "Variable '%s' appears in both FIRSTPRIVATE and LASTPRIVATE clauses on a %s construct; '%s' may be uninitialised in the associated structured block"_port_en_US,
            symbol->name(), ContextDirectiveAsFortran(), symbol->name());
      }
    }
  }
}

void OmpStructureChecker::Leave(const parser::OmpClauseList &x) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  ClauseDecompPortabilityWarn(context_);

  // 2.7.1 Loop Construct Restriction
  if (llvm::omp::allDoSet.test(GetContext().directive)) {
    if (auto *clause{FindClause(llvm::omp::Clause::OMPC_schedule)}) {
      // only one schedule clause is allowed
      const auto &schedClause{std::get<parser::OmpClause::Schedule>(clause->u)};
      auto &modifiers{OmpGetModifiers(schedClause.v)};
      auto *ordering{
          OmpGetUniqueModifier<parser::OmpOrderingModifier>(modifiers)};
      if (ordering &&
          ordering->v == parser::OmpOrderingModifier::Value::Nonmonotonic) {
        if (FindClause(llvm::omp::Clause::OMPC_ordered)) {
          context_.Say(clause->source,
              "The NONMONOTONIC modifier cannot be specified "
              "if an ORDERED clause is specified"_err_en_US);
        }
      }
    }

    if (auto *clause{FindClause(llvm::omp::Clause::OMPC_ordered)}) {
      // only one ordered clause is allowed
      const auto &orderedClause{
          std::get<parser::OmpClause::Ordered>(clause->u)};

      if (orderedClause.v) {
        if (auto *clause2{FindClause(llvm::omp::Clause::OMPC_collapse)}) {
          const auto &collapseClause{
              std::get<parser::OmpClause::Collapse>(clause2->u)};
          // ordered and collapse both have parameters
          if (const auto orderedValue{GetIntValue(orderedClause.v)}) {
            if (const auto collapseValue{GetIntValue(collapseClause.v)}) {
              if (*orderedValue > 0 && *orderedValue < *collapseValue) {
                context_.Say(clause->source,
                    "The parameter of the ORDERED clause must be "
                    "greater than or equal to "
                    "the parameter of the COLLAPSE clause"_err_en_US);
              }
            }
          }
        }
      }

      // TODO: ordered region binding check (requires nesting implementation)
    }
  } // doSet

  // 2.8.1 Simd Construct Restriction
  if (llvm::omp::allSimdSet.test(GetContext().directive)) {
    if (auto *clause{FindClause(llvm::omp::Clause::OMPC_simdlen)}) {
      if (auto *clause2{FindClause(llvm::omp::Clause::OMPC_safelen)}) {
        const auto &simdlenClause{
            std::get<parser::OmpClause::Simdlen>(clause->u)};
        const auto &safelenClause{
            std::get<parser::OmpClause::Safelen>(clause2->u)};
        // simdlen and safelen both have parameters
        if (const auto simdlenValue{GetIntValue(simdlenClause.v)}) {
          if (const auto safelenValue{GetIntValue(safelenClause.v)}) {
            if (*safelenValue > 0 && *simdlenValue > *safelenValue) {
              context_.Say(clause->source,
                  "The parameter of the SIMDLEN clause must be less than or "
                  "equal to the parameter of the SAFELEN clause"_err_en_US);
            }
          }
        }
      }
    }

    // 2.11.5 Simd construct restriction (OpenMP 5.1)
    if (auto *sl_clause{FindClause(llvm::omp::Clause::OMPC_safelen)}) {
      if (auto *o_clause{FindClause(llvm::omp::Clause::OMPC_order)}) {
        const auto &orderClause{
            std::get<parser::OmpClause::Order>(o_clause->u)};
        if (std::get<parser::OmpOrderClause::Ordering>(orderClause.v.t) ==
            parser::OmpOrderClause::Ordering::Concurrent) {
          context_.Say(sl_clause->source,
              "The `SAFELEN` clause cannot appear in the `SIMD` directive "
              "with `ORDER(CONCURRENT)` clause"_err_en_US);
        }
      }
    }
  } // SIMD

  // Semantic checks related to presence of multiple list items within the same
  // clause
  CheckMultListItems();
  CheckCloseModifierOnMapMembers();

  if (GetContext().directive == llvm::omp::Directive::OMPD_task) {
    if (auto *detachClause{FindClause(llvm::omp::Clause::OMPC_detach)}) {
      if (version >= 52) {
        // OpenMP 5.2: 12.5.2 Detach construct restrictions
        if (FindClause(llvm::omp::Clause::OMPC_final)) {
          context_.Say(GetContext().clauseSource,
              "If a DETACH clause appears on a directive, then the encountering task must not be a FINAL task"_err_en_US);
        }

        const auto &detach{
            std::get<parser::OmpClause::Detach>(detachClause->u)};
        if (const auto *name{parser::Unwrap<parser::Name>(detach.v.v)}) {
          Symbol *eventHandleSym{name->symbol};
          auto checkVarAppearsInDataEnvClause = [&](const parser::OmpObjectList
                                                        &objs,
                                                    std::string clause) {
            for (const auto &obj : objs.v) {
              if (const parser::Name *objName{
                      parser::Unwrap<parser::Name>(obj)}) {
                if (&objName->symbol->GetUltimate() == eventHandleSym) {
                  context_.Say(GetContext().clauseSource,
                      "A variable: `%s` that appears in a DETACH clause cannot appear on %s clause on the same construct"_err_en_US,
                      objName->source, clause);
                }
              }
            }
          };
          if (auto *dataEnvClause{
                  FindClause(llvm::omp::Clause::OMPC_private)}) {
            const auto &pClause{
                std::get<parser::OmpClause::Private>(dataEnvClause->u)};
            checkVarAppearsInDataEnvClause(pClause.v, "PRIVATE");
          } else if (auto *dataEnvClause{
                         FindClause(llvm::omp::Clause::OMPC_shared)}) {
            const auto &sClause{
                std::get<parser::OmpClause::Shared>(dataEnvClause->u)};
            checkVarAppearsInDataEnvClause(sClause.v, "SHARED");
          } else if (auto *dataEnvClause{
                         FindClause(llvm::omp::Clause::OMPC_firstprivate)}) {
            const auto &fpClause{
                std::get<parser::OmpClause::Firstprivate>(dataEnvClause->u)};
            checkVarAppearsInDataEnvClause(fpClause.v, "FIRSTPRIVATE");
          } else if (auto *dataEnvClause{
                         FindClause(llvm::omp::Clause::OMPC_in_reduction)}) {
            const auto &irClause{
                std::get<parser::OmpClause::InReduction>(dataEnvClause->u)};
            checkVarAppearsInDataEnvClause(
                *GetOmpObjectList(irClause), "IN_REDUCTION");
          }
        }
      }
    }
  }

  auto testThreadprivateVarErr = [&](Symbol sym, parser::Name name,
                                     llvm::omp::Clause clauseTy) {
    if (sym.test(Symbol::Flag::OmpThreadprivate))
      context_.Say(name.source,
          "A THREADPRIVATE variable cannot be in %s clause"_err_en_US,
          parser::omp::GetUpperName(clauseTy, version));
  };

  // [5.1] 2.21.2 Threadprivate Directive Restriction
  llvm::omp::Clauses threadprivateAllowedSet{llvm::omp::Clause::OMPC_copyin,
      llvm::omp::Clause::OMPC_copyprivate, llvm::omp::Clause::OMPC_schedule,
      llvm::omp::Clause::OMPC_num_threads, llvm::omp::Clause::OMPC_thread_limit,
      llvm::omp::Clause::OMPC_if};
  for (auto it : GetContext().clauseInfo) {
    llvm::omp::Clause type = it.first;
    const auto *clause = it.second;
    if (!threadprivateAllowedSet.test(type)) {
      if (const auto *objList{GetOmpObjectList(*clause)}) {
        for (const auto &ompObject : objList->v) {
          common::visit(
              common::visitors{
                  [&](const parser::Designator &) {
                    if (const auto *name{
                            parser::Unwrap<parser::Name>(ompObject)}) {
                      if (name->symbol) {
                        testThreadprivateVarErr(
                            name->symbol->GetUltimate(), *name, type);
                      }
                    }
                  },
                  [&](const parser::Name &name) {
                    if (name.symbol) {
                      for (const auto &mem :
                          name.symbol->get<CommonBlockDetails>().objects()) {
                        testThreadprivateVarErr(mem->GetUltimate(), name, type);
                        break;
                      }
                    }
                  },
                  [&](const parser::OmpLocator &) {},
                  [&](const parser::OmpObject::Invalid &) {},
              },
              ompObject.u);
        }
      }
    }
  }

  // Default access-group for DYN_GROUPPRIVATE is "cgroup". On a given
  // construct there can be at most one DYN_GROUPPRIVATE with a given
  // access-group.
  const parser::OmpClause
      *accGrpClause[parser::OmpAccessGroup::Value_enumSize] = {nullptr};
  for (auto [_, clause] :
      FindClauses(llvm::omp::Clause::OMPC_dyn_groupprivate)) {
    auto &wrapper{std::get<parser::OmpClause::DynGroupprivate>(clause->u)};
    auto &modifiers{OmpGetModifiers(wrapper.v)};
    auto accGrp{parser::OmpAccessGroup::Value::Cgroup};
    if (auto *ag{OmpGetUniqueModifier<parser::OmpAccessGroup>(modifiers)}) {
      accGrp = ag->v;
    }
    auto &firstClause{accGrpClause[llvm::to_underlying(accGrp)]};
    if (firstClause) {
      context_
          .Say(clause->source,
              "The access-group modifier can only occur on a single clause in a construct"_err_en_US)
          .Attach(firstClause->source,
              "Previous clause with access-group modifier"_en_US);
      break;
    } else {
      firstClause = clause;
    }
  }

  // [5.2:308] The nowait clause may only appear on a taskwait directive if the
  // depend clause is present.
  if (GetContext().directive == llvm::omp::OMPD_taskwait) {
    if (FindClause(llvm::omp::Clause::OMPC_nowait) &&
        !FindClause(llvm::omp::Clause::OMPC_depend)) {
      context_.Say(GetContext().clauseSource,
          "A NOWAIT clause may only appear on TASKWAIT if a DEPEND clause is present"_err_en_US);
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause &x) {
  SetContextClause(x);
  CheckArgumentObjectKind(x);
  VerifyModifierSyntax(x);
}

// Restrictions specific to each clause are implemented apart from the
// generalized restrictions.

void OmpStructureChecker::Enter(const parser::OmpClause::Destroy &x) {
  if (auto &present{x.v}) {
    CheckTypeParamInquiry(
        GetContext().clauseSource, present->v, llvm::omp::Clause::OMPC_destroy);
  }

  llvm::omp::Directive dir{GetContext().directive};
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  if (dir == llvm::omp::Directive::OMPD_depobj) {
    llvm::omp::Version argSince(52);
    llvm::omp::Version noargDeprecatedIn(52);
    if (x.v) {
      if (version < argSince) {
        context_.Say(GetContext().clauseSource,
            "The object parameter in DESTROY clause on DEPOPJ construct is not allowed in %s, %s"_warn_en_US,
            ThisVersion(version), TryVersion(argSince));
      }
    } else {
      if (version >= noargDeprecatedIn) {
        context_.Say(GetContext().clauseSource,
            "The DESTROY clause without argument on DEPOBJ construct is deprecated in %s"_warn_en_US,
            ThisVersion(noargDeprecatedIn));
      }
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::Reduction &x) {
  auto &objects{*GetOmpObjectList(x)};
  auto &modifiers{OmpGetModifiers(x.v)};
  const auto *ident{
      OmpGetUniqueModifier<parser::OmpReductionIdentifier>(modifiers)};
  assert(ident && "reduction-identifier is a required modifier");
  if (CheckReductionOperator(*ident, OmpGetModifierSource(modifiers, ident),
          llvm::omp::OMPC_reduction)) {
    CheckReductionObjectTypes(objects, *ident);
  }
  using ReductionModifier = parser::OmpReductionModifier;
  if (auto *modifier{OmpGetUniqueModifier<ReductionModifier>(modifiers)}) {
    CheckReductionModifier(*modifier);
  }
  CheckReductionObjects(objects, llvm::omp::Clause::OMPC_reduction);

  // If this is a worksharing construct then ensure the reduction variable
  // is not private in the parallel region that it binds to.
  if (llvm::omp::nestedReduceWorkshareAllowedSet.test(GetContext().directive)) {
    CheckSharedBindingInOuterContext(objects);
  }

  if (GetContext().directive == llvm::omp::Directive::OMPD_loop) {
    for (auto clause : GetContext().clauseInfo) {
      if (const auto *bindClause{
              std::get_if<parser::OmpClause::Bind>(&clause.second->u)}) {
        if (bindClause->v.v == parser::OmpBindClause::Binding::Teams) {
          context_.Say(GetContext().clauseSource,
              "'REDUCTION' clause not allowed with '!$OMP LOOP BIND(TEAMS)'."_err_en_US);
        }
      }
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::InReduction &x) {
  auto &objects{*GetOmpObjectList(x)};
  auto &modifiers{OmpGetModifiers(x.v)};
  const auto *ident{
      OmpGetUniqueModifier<parser::OmpReductionIdentifier>(modifiers)};
  assert(ident && "reduction-identifier is a required modifier");
  if (CheckReductionOperator(*ident, OmpGetModifierSource(modifiers, ident),
          llvm::omp::OMPC_in_reduction)) {
    CheckReductionObjectTypes(objects, *ident);
  }
  CheckReductionObjects(objects, llvm::omp::Clause::OMPC_in_reduction);
}

void OmpStructureChecker::Enter(const parser::OmpClause::TaskReduction &x) {
  auto &objects{*GetOmpObjectList(x)};
  auto &modifiers{OmpGetModifiers(x.v)};
  const auto *ident{
      OmpGetUniqueModifier<parser::OmpReductionIdentifier>(modifiers)};
  assert(ident && "reduction-identifier is a required modifier");
  if (CheckReductionOperator(*ident, OmpGetModifierSource(modifiers, ident),
          llvm::omp::OMPC_task_reduction)) {
    CheckReductionObjectTypes(objects, *ident);
  }
  CheckReductionObjects(objects, llvm::omp::Clause::OMPC_task_reduction);
}

bool OmpStructureChecker::CheckReductionIntrinsicOperator(
    parser::DefinedOperator::IntrinsicOperator op, parser::CharBlock source) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  switch (op) {
  case parser::DefinedOperator::IntrinsicOperator::Add:
  case parser::DefinedOperator::IntrinsicOperator::Multiply:
  case parser::DefinedOperator::IntrinsicOperator::AND:
  case parser::DefinedOperator::IntrinsicOperator::OR:
  case parser::DefinedOperator::IntrinsicOperator::EQV:
  case parser::DefinedOperator::IntrinsicOperator::NEQV:
    return true;
  case parser::DefinedOperator::IntrinsicOperator::Subtract:
    if (llvm::omp::Version v52(52); version >= v52) {
      context_.Say(source,
          "The minus reduction operator is deprecated since %s"_err_en_US,
          ThisVersion(v52));
    } else {
      context_.Say(source,
          "The minus operator is not supported as a reduction operator"_err_en_US);
    }
    return false;
  default:
    return false;
  }
}

bool OmpStructureChecker::CheckReductionOperator(
    const parser::OmpReductionIdentifier &ident, parser::CharBlock source,
    llvm::omp::Clause clauseId) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  auto visitOperator{[&](const parser::DefinedOperator &dOpr) {
    if (const auto *intrinsicOp{
            std::get_if<parser::DefinedOperator::IntrinsicOperator>(&dOpr.u)}) {
      if (!CheckReductionIntrinsicOperator(*intrinsicOp, source)) {
        context_.Say(source,
            "Invalid reduction operator in %s clause"_err_en_US,
            GetUpperName(clauseId, version));
        return false;
      }
      return true;
    }
    // User-defined operators are OK if there has been a declared reduction
    // for that. We mangle those names to store the user details.
    if (const auto *definedOp{std::get_if<parser::DefinedOpName>(&dOpr.u)}) {
      std::string mangled{MangleDefinedOperator(definedOp->v.symbol->name())};
      // Look up the user-defined reduction in the scope where the clause
      // appears (FindUserReductionSymbol searches enclosing scopes for host
      // association), not in the scope where the operator itself is declared:
      // the DECLARE REDUCTION may be local to a procedure that host-associates
      // the operator from an enclosing module or program unit.
      const Scope &scope{context_.FindScope(source)};
      if (omp::FindUserReductionSymbol(scope, mangled)) {
        return true;
      }
    }
    context_.Say(source, "Invalid reduction operator in %s clause."_err_en_US,
        parser::omp::GetUpperName(clauseId, version));
    return false;
  }};

  auto visitDesignator{[&](const parser::ProcedureDesignator &procD) {
    const parser::Name *name{std::get_if<parser::Name>(&procD.u)};
    bool valid{false};
    if (name && name->symbol) {
      const Symbol &ultimate{name->symbol->GetUltimate()};
      valid = IsAllowedReductionFunction(ultimate.name()) ||
          ultimate.detailsIf<UserReductionDetails>();
    }
    if (!valid) {
      context_.Say(source,
          "Invalid reduction identifier in %s clause."_err_en_US,
          parser::omp::GetUpperName(clauseId, version));
    }
    return valid;
  }};

  return common::visit(
      common::visitors{visitOperator, visitDesignator}, ident.u);
}

/// Check restrictions on objects that are common to all reduction clauses.
void OmpStructureChecker::CheckReductionObjects(
    const parser::OmpObjectList &objects, llvm::omp::Clause clauseId) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  SymbolSourceMap symbols;
  GetSymbolsInObjectList(objects, symbols);

  // Earlier versions prohibit parts of variables in reduction clauses too.
  // From OpenMP 5.2, CheckArgumentObjectKind diagnoses substrings generically.
  if (version < 52) {
    CheckSubstring(objects, clauseId);
  }

  // Array sections must be a contiguous storage, have non-zero length.
  for (const parser::OmpObject &object : objects.v) {
    CheckIfContiguous(object);
  }
  CheckReductionArraySection(objects, clauseId);
  // An object must be definable.
  CheckDefinableObjects(symbols, clauseId);
  // Procedure pointers are not allowed.
  CheckProcedurePointer(symbols, clauseId);
  // Pointers must not have INTENT(IN).
  CheckIntentInPointer(symbols, clauseId);

  // Disallow common blocks.
  // Iterate on objects because `GetSymbolsInObjectList` expands common block
  // names into the lists of their members.
  for (const parser::OmpObject &object : objects.v) {
    auto *symbol{GetObjectSymbol(object, /*ultimate=*/true)};
    if (symbol && IsCommonBlock(*symbol)) {
      auto source{GetObjectSource(object)};
      context_.Say(source ? *source : GetContext().clauseSource,
          "Common block names are not allowed in %s clause"_err_en_US,
          parser::omp::GetUpperName(clauseId, version));
    }
  }

  // Denied in all current versions of the standard because structure components
  // are not definable (i.e. they are expressions not variables).
  // Object cannot be a part of another object (except array elements).
  CheckStructureComponent(objects, clauseId);

  if (version >= 50) {
    // If object is an array section or element, the base expression must be
    // a language identifier.
    for (const parser::OmpObject &object : objects.v) {
      if (auto *elem{GetArrayElementFromObj(object)}) {
        const parser::DataRef &base = elem->Base();
        if (!std::holds_alternative<parser::Name>(base.u)) {
          auto source{GetObjectSource(object)};
          context_.Say(source ? *source : GetContext().clauseSource,
              "The base expression of an array element or section in %s clause must be an identifier"_err_en_US,
              parser::omp::GetUpperName(clauseId, version));
        }
      }
    }
  }
}

static bool CheckSymbolSupportsType(const Scope &scope,
    const parser::CharBlock &name, const DeclTypeSpec &type) {
  // FindUserReductionSymbol only returns a reduction that supports the
  // requested type.
  return omp::FindUserReductionSymbol(scope, name, &type) != nullptr;
}

// Compute the mangled reduction symbol name for a reduction identifier (a
// defined or intrinsic operator, or a special function / named reduction), so a
// declared reduction can be looked up. A defined operator mangles to a
// dynamically built name kept alive in `buffer`; the other kinds return a
// pointer to stable storage.
static std::optional<parser::CharBlock> MangledReductionIdentifier(
    const parser::OmpReductionIdentifier &ident, SemanticsContext &context,
    std::string &buffer) {
  return common::visit(
      common::visitors{
          [&](const parser::DefinedOperator &dOpr)
              -> std::optional<parser::CharBlock> {
            if (const auto *intrinsicOp{
                    std::get_if<parser::DefinedOperator::IntrinsicOperator>(
                        &dOpr.u)}) {
              return MakeNameFromOperator(*intrinsicOp);
            }
            if (const auto *definedOp{
                    std::get_if<parser::DefinedOpName>(&dOpr.u)};
                definedOp && definedOp->v.symbol) {
              buffer = MangleDefinedOperator(definedOp->v.symbol->name());
              return parser::CharBlock{buffer};
            }
            return std::nullopt;
          },
          [&](const parser::ProcedureDesignator &procD)
              -> std::optional<parser::CharBlock> {
            if (const auto *name{std::get_if<parser::Name>(&procD.u)}) {
              return MangleSpecialFunctions(name->source);
            }
            return std::nullopt;
          },
      },
      ident.u);
}

// Diagnose a reduction whose identifier resolves to more than one distinct
// user-defined reduction for `type` (e.g. an operator merged from two modules
// that each declare a reduction for the type, or a mangled reduction name that
// collides across modules). Without this the resolver would silently pick one
// by USE order.
static bool IsAmbiguousUserReduction(
    const parser::OmpReductionIdentifier &ident, const DeclTypeSpec &type,
    const Scope &scope, SemanticsContext &context) {
  std::string buffer;
  if (auto mangled{MangledReductionIdentifier(ident, context, buffer)}) {
    bool ambiguous{false};
    omp::FindUserReductionSymbol(scope, *mangled, &type, &ambiguous);
    return ambiguous;
  }
  return false;
}

static bool IsReductionAllowedForType(
    const parser::OmpReductionIdentifier &ident, const DeclTypeSpec &type,
    bool cannotBeBuiltinReduction, const Scope &scope,
    SemanticsContext &context) {
  auto isLogical{[](const DeclTypeSpec &type) -> bool {
    return type.category() == DeclTypeSpec::Logical;
  }};
  auto isCharacter{[](const DeclTypeSpec &type) -> bool {
    return type.category() == DeclTypeSpec::Character;
  }};

  auto checkOperator{[&](const parser::DefinedOperator &dOpr) {
    if (const auto *intrinsicOp{
            std::get_if<parser::DefinedOperator::IntrinsicOperator>(&dOpr.u)}) {
      if (cannotBeBuiltinReduction) {
        return false;
      }

      // OMP5.2: The type [...] of a list item that appears in a
      // reduction clause must be valid for the combiner expression
      // See F2023: Table 10.2
      // .LT., .LE., .GT., .GE. are handled as procedure designators
      // below.
      switch (*intrinsicOp) {
      case parser::DefinedOperator::IntrinsicOperator::Multiply:
      case parser::DefinedOperator::IntrinsicOperator::Add:
      case parser::DefinedOperator::IntrinsicOperator::Subtract:
        if (type.IsNumeric(TypeCategory::Integer) ||
            type.IsNumeric(TypeCategory::Real) ||
            type.IsNumeric(TypeCategory::Complex))
          return true;
        break;

      case parser::DefinedOperator::IntrinsicOperator::AND:
      case parser::DefinedOperator::IntrinsicOperator::OR:
      case parser::DefinedOperator::IntrinsicOperator::EQV:
      case parser::DefinedOperator::IntrinsicOperator::NEQV:
        if (isLogical(type)) {
          return true;
        }
        break;

      // Reduction identifier is not in OMP5.2 Table 5.2
      default:
        DIE("This should have been caught in CheckIntrinsicOperator");
        return false;
      }
      parser::CharBlock name{MakeNameFromOperator(*intrinsicOp)};
      return CheckSymbolSupportsType(scope, name, type);
    } else if (const auto *definedOp{
                   std::get_if<parser::DefinedOpName>(&dOpr.u)}) {
      return CheckSymbolSupportsType(
          scope, MangleDefinedOperator(definedOp->v.symbol->name()), type);
    }
    llvm_unreachable(
        "A DefinedOperator is either a DefinedOpName or an IntrinsicOperator");
  }};

  auto checkDesignator{[&](const parser::ProcedureDesignator &procD) {
    const parser::Name *name{std::get_if<parser::Name>(&procD.u)};
    CHECK(name && name->symbol);
    if (name && name->symbol) {
      const SourceName &realName{name->symbol->GetUltimate().name()};
      // OMP5.2: The type [...] of a list item that appears in a
      // reduction clause must be valid for the combiner expression
      if (realName == "iand" || realName == "ior" || realName == "ieor") {
        // IAND: arguments must be integers: F2023 16.9.100
        // IEOR: arguments must be integers: F2023 16.9.106
        // IOR: arguments must be integers: F2023 16.9.111
        if (type.IsNumeric(TypeCategory::Integer) &&
            !cannotBeBuiltinReduction) {
          return true;
        }
      } else if (realName == "max" || realName == "min") {
        // MAX: arguments must be integer, real, or character:
        // F2023 16.9.135
        // MIN: arguments must be integer, real, or character:
        // F2023 16.9.141
        if ((type.IsNumeric(TypeCategory::Integer) ||
                type.IsNumeric(TypeCategory::Real) || isCharacter(type)) &&
            !cannotBeBuiltinReduction) {
          return true;
        }
      }

      // If we get here, it may be a user declared reduction, so check
      // if the symbol has UserReductionDetails, and if so, the type is
      // supported.
      if (const auto *reductionDetails{
              name->symbol->GetUltimate().detailsIf<UserReductionDetails>()}) {
        return reductionDetails->SupportsType(type);
      }

      // We also need to check for mangled names (max, min, iand, ieor and ior)
      // and then check if the type is there.
      parser::CharBlock mangledName{MangleSpecialFunctions(name->source)};
      return CheckSymbolSupportsType(scope, mangledName, type);
    }
    // Everything else is "not matching type".
    return false;
  }};

  return common::visit(
      common::visitors{checkOperator, checkDesignator}, ident.u);
}

void OmpStructureChecker::CheckReductionObjectTypes(
    const parser::OmpObjectList &objects,
    const parser::OmpReductionIdentifier &ident) {
  SymbolSourceMap symbols;
  GetSymbolsInObjectList(objects, symbols);

  for (auto &[symbol, source] : symbols) {
    // Built in reductions require types which can be used in their initializer
    // and combiner expressions. For example, for +:
    // r = 0; r = r + r2
    // But it might be valid to use these with DECLARE REDUCTION.
    // Assumed size is already caught elsewhere.
    bool cannotBeBuiltinReduction{IsAssumedRank(*symbol)};
    if (auto *type{symbol->GetType()}) {
      const auto &scope{context_.FindScope(symbol->name())};
      if (!IsReductionAllowedForType(
              ident, *type, cannotBeBuiltinReduction, scope, context_)) {
        context_.Say(source,
            "The type of '%s' is incompatible with the reduction operator."_err_en_US,
            symbol->name());
      } else if (IsAmbiguousUserReduction(ident, *type, scope, context_)) {
        context_.Say(source,
            "The reduction for '%s' is ambiguous: more than one user-defined reduction for its type is accessible."_err_en_US,
            symbol->name());
      }
    } else {
      assert(IsProcedurePointer(*symbol) && "Unexpected symbol properties");
    }
  }
}

void OmpStructureChecker::CheckReductionModifier(
    const parser::OmpReductionModifier &modifier) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  using ReductionModifier = parser::OmpReductionModifier;
  if (modifier.v == ReductionModifier::Value::Default) {
    // The default one is always ok.
    return;
  }
  const DirectiveContext &dirCtx{GetContext()};
  if (dirCtx.directive == llvm::omp::Directive::OMPD_loop ||
      dirCtx.directive == llvm::omp::Directive::OMPD_taskloop) {
    // [5.2:257:33-34]
    // If a reduction-modifier is specified in a reduction clause that
    // appears on the directive, then the reduction modifier must be
    // default.
    // [5.2:268:16]
    // The reduction-modifier must be default.
    context_.Say(GetContext().clauseSource,
        "REDUCTION modifier on %s directive must be DEFAULT"_err_en_US,
        parser::omp::GetUpperName(dirCtx.directive, version));
    return;
  }
  if (modifier.v == ReductionModifier::Value::Task) {
    // NOWAIT on a paired end directive belongs to the same construct and is
    // included in the directive context along with the opening clauses.
    if (FindClause(llvm::omp::Clause::OMPC_nowait)) {
      context_.Say(GetContext().clauseSource,
          "'%s' modifier on REDUCTION clause may not be used with NOWAIT"_err_en_US,
          parser::ToUpperCaseLetters(
              ReductionModifier::EnumToString(modifier.v)));
    }
    using Directive = llvm::omp::Directive;
    llvm::ArrayRef<Directive> leafs{
        llvm::omp::getLeafConstructsOrSelf(dirCtx.directive)};
    // The task modifier belongs to the innermost leaf that accepts it.  A
    // combined directive cannot be checked using only its compound name.
    // "Task" is only allowed on worksharing or "parallel" directive.
    static llvm::omp::Directive worksharing[]{
        llvm::omp::Directive::OMPD_do, //
        llvm::omp::Directive::OMPD_scope, //
        llvm::omp::Directive::OMPD_sections,
        // There are more worksharing directives, but they do not apply:
        // "for" is C++ only,
        // "single" and "workshare" don't allow reduction clause,
        // "loop" has different restrictions (checked above).
    };
    static const Directive excluded[]{
        Directive::OMPD_simd,
        Directive::OMPD_loop,
        Directive::OMPD_taskloop,
    };
    bool hasAcceptingLeaf{llvm::any_of(leafs, [](Directive leaf) {
      return leaf == Directive::OMPD_parallel ||
          llvm::is_contained(worksharing, leaf);
    })};
    bool hasExcludedLeaf{llvm::any_of(leafs,
        [](Directive leaf) { return llvm::is_contained(excluded, leaf); })};
    if (!hasAcceptingLeaf || hasExcludedLeaf) {
      context_.Say(GetContext().clauseSource,
          "Modifier 'TASK' on REDUCTION clause is only allowed with "
          "PARALLEL or worksharing directive"_err_en_US);
    }
  } else if (modifier.v == ReductionModifier::Value::Inscan) {
    // "Inscan" is only allowed on worksharing-loop, worksharing-loop simd,
    // or "simd" directive.
    // The worksharing-loop directives are OMPD_do and OMPD_for. Only the
    // former is allowed in Fortran.
    if (!llvm::omp::scanParentAllowedSet.test(dirCtx.directive)) {
      context_.Say(GetContext().clauseSource,
          "Modifier 'INSCAN' on REDUCTION clause is only allowed with "
          "WORKSHARING LOOP, WORKSHARING LOOP SIMD, "
          "or SIMD directive"_err_en_US);
    }
  } else {
    // Catch-all for potential future modifiers to make sure that this
    // function is up-to-date.
    context_.Say(GetContext().clauseSource,
        "Unexpected modifier on REDUCTION clause"_err_en_US);
  }
}

void OmpStructureChecker::CheckSubstring(
    const parser::OmpObjectList &objects, llvm::omp::Clause clauseId) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  for (const parser::OmpObject &object : objects.v) {
    if (IsSubstringAndValidate(object, &context_).value_or(false)) {
      auto source{GetObjectSource(object)};
      context_.Say(source ? *source : GetContext().clauseSource,
          "A substring cannot appear in a %s clause"_err_en_US,
          parser::omp::GetUpperName(clauseId, version));
    }
  }
}

void OmpStructureChecker::CheckReductionArraySection(
    const parser::OmpObjectList &ompObjectList, llvm::omp::Clause clauseId) {
  for (const auto &ompObject : ompObjectList.v) {
    if (const auto *dataRef{parser::Unwrap<parser::DataRef>(ompObject)}) {
      if (const auto *arrayElement{GetArrayElementFromObj(ompObject)}) {
        CheckArraySection(*arrayElement, GetLastName(*dataRef), clauseId);
      }
    }
  }
}

namespace {
struct ReductionIndexRange {
  std::int64_t lower;
  std::int64_t upper;
};

struct ReductionSelection {
  const Symbol *symbol;
  parser::CharBlock source;
  llvm::omp::Clause clause;
  std::vector<ReductionIndexRange> dimensions;
  bool isBare;
};

std::optional<ReductionIndexRange> GetReductionSubscriptRange(
    evaluate::FoldingContext &foldingContext,
    const evaluate::NamedEntity &entity, std::size_t dimension,
    const parser::SectionSubscript &subscript) {
  std::optional<std::int64_t> lower, upper;
  std::optional<std::int64_t> stride{1};
  if (const auto *index{std::get_if<parser::IntExpr>(&subscript.u)}) {
    lower = upper = GetIntValue(*index);
  } else if (const auto *triplet{
                 std::get_if<parser::SubscriptTriplet>(&subscript.u)}) {
    const std::optional<parser::Subscript> &lo{std::get<0>(triplet->t)};
    const std::optional<parser::Subscript> &hi{std::get<1>(triplet->t)};
    const std::optional<parser::Subscript> &step{std::get<2>(triplet->t)};
    lower = lo ? GetIntValue(*lo)
               : evaluate::ToInt64(evaluate::GetRawLowerBound(
                     foldingContext, entity, dimension));
    upper = hi ? GetIntValue(*hi)
               : evaluate::ToInt64(evaluate::GetRawUpperBound(
                     foldingContext, entity, dimension));
    stride = step ? GetIntValue(*step) : 1;
  }
  // A nonunit stride with more than one element is not contiguous and
  // receives the existing contiguity diagnostic. A singleton still
  // selects exactly its lower bound.
  if (!lower || !upper || !stride || *upper < *lower || *stride <= 0 ||
      (*stride != 1 && *lower != *upper)) {
    return std::nullopt;
  }
  return ReductionIndexRange{*lower, *upper};
}

std::optional<ReductionSelection> GetReductionSelection(
    evaluate::FoldingContext &foldingContext, const parser::OmpObject &object,
    const parser::OmpClause &clause) {
  const parser::ArrayElement *array{GetArrayElementFromObj(object)};
  const parser::Name *base{nullptr};
  if (array) {
    base = std::get_if<parser::Name>(&array->Base().u);
  } else if (const auto *designator{
                 std::get_if<parser::Designator>(&object.u)}) {
    if (const auto *dataRef{std::get_if<parser::DataRef>(&designator->u)}) {
      base = std::get_if<parser::Name>(&dataRef->u);
    }
  }
  if (!base || !base->symbol) {
    return std::nullopt;
  }
  evaluate::NamedEntity entity{base->symbol->GetUltimate()};
  if (entity.Rank() == 0) {
    return std::nullopt; // Scalar duplicates are diagnosed elsewhere.
  }
  ReductionSelection current{&base->symbol->GetUltimate(),
      GetObjectSource(object).value_or(clause.source), clause.Id(), {}, !array};
  // Every valid element of a whole array belongs to it, even when its
  // extent is only known at run time.
  if (!array) {
    return current;
  }
  const std::list<parser::SectionSubscript> &subscripts{array->Subscripts()};
  if (subscripts.size() != static_cast<std::size_t>(entity.Rank())) {
    return std::nullopt;
  }
  for (const auto &[dimension, subscript] : llvm::enumerate(subscripts)) {
    std::optional<ReductionIndexRange> range{GetReductionSubscriptRange(
        foldingContext, entity, dimension, subscript)};
    if (!range) {
      return std::nullopt;
    }
    current.dimensions.push_back(*range);
  }
  return current;
}

bool ReductionSelectionsOverlap(
    const ReductionSelection &x, const ReductionSelection &y) {
  if (x.symbol != y.symbol) {
    return false;
  }
  if (x.isBare || y.isBare) {
    return true;
  }
  for (const auto &[lhs, rhs] : llvm::zip_equal(x.dimensions, y.dimensions)) {
    if (lhs.upper < rhs.lower || rhs.upper < lhs.lower) {
      return false;
    }
  }
  return true;
}
} // namespace

void OmpStructureChecker::CheckReductionStorageOverlap(
    llvm::ArrayRef<const parser::OmpClause *> reductionClauses) {
  std::vector<ReductionSelection> previous;
  for (const parser::OmpClause *clause : reductionClauses) {
    const parser::OmpObjectList &objects{*GetOmpObjectList(*clause)};
    for (const parser::OmpObject &object : objects.v) {
      std::optional<ReductionSelection> current{
          GetReductionSelection(context_.foldingContext(), object, *clause)};
      if (!current) {
        continue;
      }
      for (const ReductionSelection &earlier : previous) {
        if (earlier.isBare && current->isBare) {
          continue;
        }
        if (ReductionSelectionsOverlap(earlier, *current)) {
          context_
              .Say(current->source,
                  "%s list item selects storage already selected by another %s list item"_err_en_US,
                  parser::omp::GetUpperName(current->clause,
                      context_.langOptions().getOpenMPVersion()),
                  parser::omp::GetUpperName(earlier.clause,
                      context_.langOptions().getOpenMPVersion()))
              .Attach(earlier.source, "Previous selection is here"_en_US);
          break;
        }
      }
      previous.push_back(std::move(*current));
    }
  }
}

void OmpStructureChecker::CheckSharedBindingInOuterContext(
    const parser::OmpObjectList &redObjectList) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  //  TODO: Verify the assumption here that the immediately enclosing region is
  //  the parallel region to which the worksharing construct having reduction
  //  binds to.
  if (auto *enclosingContext{GetEnclosingDirContext()}) {
    for (auto it : enclosingContext->clauseInfo) {
      llvm::omp::Clause type = it.first;
      const auto *clause = it.second;
      if (llvm::omp::privateReductionSet.test(type)) {
        if (const auto *objList{GetOmpObjectList(*clause)}) {
          for (const auto &ompObject : objList->v) {
            if (const auto *name{parser::Unwrap<parser::Name>(ompObject)}) {
              if (const auto *symbol{name->symbol}) {
                for (const auto &redOmpObject : redObjectList.v) {
                  if (const auto *rname{
                          parser::Unwrap<parser::Name>(redOmpObject)}) {
                    if (const auto *rsymbol{rname->symbol}) {
                      if (rsymbol->name() == symbol->name()) {
                        context_.Say(GetContext().clauseSource,
                            "%s variable '%s' is %s in outer context must"
                            " be shared in the parallel regions to which any"
                            " of the worksharing regions arising from the "
                            "worksharing construct bind."_err_en_US,
                            parser::omp::GetUpperName(
                                llvm::omp::Clause::OMPC_reduction, version),
                            symbol->name(),
                            parser::omp::GetUpperName(type, version));
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::Shared &x) {
  CheckVarIsNotPartOfAnotherVar(GetContext().clauseSource, x.v, "SHARED",
      /*checkSubstrings=*/context_.langOptions().getOpenMPVersion() < 52);
  CheckCrayPointee(x.v, "SHARED");
}

void OmpStructureChecker::Enter(const parser::OmpClause::Private &x) {
  ++privateClauseDepth_;
  SymbolSourceMap symbols;
  GetSymbolsInObjectList(x.v, symbols);
  CheckVarIsNotPartOfAnotherVar(GetContext().clauseSource, x.v, "PRIVATE",
      /*checkSubstrings=*/context_.langOptions().getOpenMPVersion() < 52);
  CheckIntentInPointer(symbols, llvm::omp::Clause::OMPC_private);
  CheckCrayPointee(x.v, "PRIVATE");
}

void OmpStructureChecker::Leave(const parser::OmpClause::Private &) {
  --privateClauseDepth_;
}

void OmpStructureChecker::CheckTypeParamInquiry(const parser::CharBlock &source,
    const parser::OmpObject &object, llvm::omp::Directive dirId) {
  if (const Symbol *symbol{GetObjectSymbol(object)}) {
    if (IsTypeParamInquiry(*symbol)) {
      context_.Say(source,
          "A type parameter inquiry cannot appear on the %s directive"_err_en_US,
          GetUpperName(dirId, context_.langOptions().getOpenMPVersion()));
    }
  }
}

void OmpStructureChecker::CheckTypeParamInquiry(const parser::CharBlock &source,
    const parser::OmpObject &object, llvm::omp::Clause clauseId) {
  if (const Symbol *symbol{GetObjectSymbol(object)}) {
    if (IsTypeParamInquiry(*symbol)) {
      context_.Say(source,
          "A type parameter inquiry cannot appear on the %s clause"_err_en_US,
          GetUpperName(clauseId, context_.langOptions().getOpenMPVersion()));
    }
  }
}

void OmpStructureChecker::CheckVarIsNotPartOfAnotherVar(
    const parser::CharBlock &source, const parser::OmpObjectList &objList,
    llvm::StringRef clause, bool checkSubstrings) {
  for (const auto &ompObject : objList.v) {
    CheckVarIsNotPartOfAnotherVar(source, ompObject, clause, checkSubstrings);
  }
}

void OmpStructureChecker::CheckVarIsNotPartOfAnotherVar(
    const parser::CharBlock &source, const parser::OmpObject &object,
    llvm::StringRef clause, bool checkSubstrings) {
  auto isSubstring{IsSubstringAndValidate(object, &context_)};
  if (!isSubstring) {
    return; // Expression analysis has already diagnosed the invalid item.
  }
  if (!checkSubstrings && *isSubstring) {
    // Clause-specific substring checks are needed before OpenMP 5.2 only;
    // CheckArgumentObjectKind diagnoses them generically in newer versions.
    return;
  }
  if (const Symbol *symbol{GetObjectSymbol(object)}) {
    if (IsTypeParamInquiry(*symbol)) {
      return;
    }
    llvm::StringRef kind{};
    if (IsStructureComponent(*symbol)) {
      kind = "A structure component";
    } else if (*isSubstring) {
      kind = "A substring";
    } else if (IsArrayElement(object, &context_)) {
      kind = "An array element";
    }

    if (!kind.empty()) {
      if (clause.empty() &&
          llvm::omp::nonPartialVarSet.test(GetContext().directive)) {
        context_.Say(source, "%s cannot appear on the %s directive"_err_en_US,
            kind, ContextDirectiveAsFortran());
      } else {
        context_.Say(
            source, "%s cannot appear in a %s clause"_err_en_US, kind, clause);
      }
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::Firstprivate &x) {
  CheckVarIsNotPartOfAnotherVar(GetContext().clauseSource, x.v, "FIRSTPRIVATE",
      /*checkSubstrings=*/context_.langOptions().getOpenMPVersion() < 52);
  CheckCrayPointee(x.v, "FIRSTPRIVATE");

  SymbolSourceMap currSymbols;
  GetSymbolsInObjectList(x.v, currSymbols);
  CheckCopyingPolymorphicAllocatable(
      currSymbols, llvm::omp::Clause::OMPC_firstprivate);

  DirectivesClauseTriple dirClauseTriple;
  // Check firstprivate variables in worksharing constructs
  dirClauseTriple.emplace(llvm::omp::Directive::OMPD_do,
      std::make_pair(
          llvm::omp::Directive::OMPD_parallel, llvm::omp::privateReductionSet));
  dirClauseTriple.emplace(llvm::omp::Directive::OMPD_sections,
      std::make_pair(
          llvm::omp::Directive::OMPD_parallel, llvm::omp::privateReductionSet));
  dirClauseTriple.emplace(llvm::omp::Directive::OMPD_single,
      std::make_pair(
          llvm::omp::Directive::OMPD_parallel, llvm::omp::privateReductionSet));
  // Check firstprivate variables in distribute construct
  dirClauseTriple.emplace(llvm::omp::Directive::OMPD_distribute,
      std::make_pair(
          llvm::omp::Directive::OMPD_teams, llvm::omp::privateReductionSet));
  dirClauseTriple.emplace(llvm::omp::Directive::OMPD_distribute,
      std::make_pair(llvm::omp::Directive::OMPD_target_teams,
          llvm::omp::privateReductionSet));
  // Check firstprivate variables in task and taskloop constructs
  dirClauseTriple.emplace(llvm::omp::Directive::OMPD_task,
      std::make_pair(llvm::omp::Directive::OMPD_parallel,
          llvm::omp::Clauses{llvm::omp::Clause::OMPC_reduction}));
  dirClauseTriple.emplace(llvm::omp::Directive::OMPD_taskloop,
      std::make_pair(llvm::omp::Directive::OMPD_parallel,
          llvm::omp::Clauses{llvm::omp::Clause::OMPC_reduction}));

  CheckPrivateSymbolsInOuterCxt(
      currSymbols, dirClauseTriple, llvm::omp::Clause::OMPC_firstprivate);
}

void OmpStructureChecker::Enter(const parser::OmpClause::Align &x) {
  if (const auto &v{GetIntValue(x.v.v)}) {
    if (*v <= 0) {
      context_.Say(GetContext().clauseSource,
          "The alignment should be positive"_err_en_US);
    } else if (!llvm::isPowerOf2_64(*v)) {
      context_.Say(GetContext().clauseSource,
          "The alignment should be a power of 2"_err_en_US);
    }
  }
}

// Restrictions specific to each clause are implemented apart from the
// generalized restrictions.
void OmpStructureChecker::Enter(const parser::OmpClause::Aligned &x) {
  auto &modifiers{OmpGetModifiers(x.v)};
  if (auto *align{OmpGetUniqueModifier<parser::OmpAlignment>(modifiers)}) {
    const auto &v{GetIntValue(align->v)};
    if (!v || *v <= 0) {
      context_.Say(OmpGetModifierSource(modifiers, align),
          "The alignment value should be a constant positive integer"_err_en_US);
    } else if (((*v) & (*v - 1)) != 0) {
      context_.Warn(common::UsageWarning::OpenMPUsage,
          OmpGetModifierSource(modifiers, align),
          "Alignment is not a power of 2, Aligned clause will be ignored"_warn_en_US);
    }
  }
  // 2.8.1 TODO: list-item attribute check
}

void OmpStructureChecker::Enter(const parser::OmpClause::Defaultmap &x) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  using ImplicitBehavior = parser::OmpDefaultmapClause::ImplicitBehavior;
  auto behavior{std::get<ImplicitBehavior>(x.v.t)};
  if (version <= 45) {
    if (behavior != ImplicitBehavior::Tofrom) {
      context_.Say(GetContext().clauseSource,
          "%s is not allowed in %s, %s"_warn_en_US,
          parser::ToUpperCaseLetters(
              parser::OmpDefaultmapClause::EnumToString(behavior)),
          ThisVersion(version), TryVersion(llvm::omp::Version(50)));
    }
  }

  auto &modifiers{OmpGetModifiers(x.v)};
  auto *maybeCategory{
      OmpGetUniqueModifier<parser::OmpVariableCategory>(modifiers)};
  if (maybeCategory) {
    using VariableCategory = parser::OmpVariableCategory;
    VariableCategory::Value category{maybeCategory->v};
    llvm::omp::Version tryVersion;
    if (version <= 45 && category != VariableCategory::Value::Scalar) {
      tryVersion = llvm::omp::Version(50);
    }
    if (version < 52 && category == VariableCategory::Value::All) {
      tryVersion = llvm::omp::Version(52);
    }
    if (tryVersion) {
      context_.Say(GetContext().clauseSource,
          "%s is not allowed in %s, %s"_warn_en_US,
          parser::ToUpperCaseLetters(VariableCategory::EnumToString(category)),
          ThisVersion(version), TryVersion(tryVersion));
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::If &x) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  llvm::omp::Directive dir{GetContext().directive};

  auto isConstituent{[](llvm::omp::Directive dir, llvm::omp::Directive part) {
    using namespace llvm::omp;
    llvm::ArrayRef<Directive> dirLeafs{getLeafConstructsOrSelf(dir)};
    llvm::ArrayRef<Directive> partLeafs{getLeafConstructsOrSelf(part)};
    // Maybe it's sufficient to check if every leaf of `part` is also a leaf
    // of `dir`, but to be safe check if `partLeafs` is a sub-sequence of
    // `dirLeafs`.
    size_t dirSize{dirLeafs.size()}, partSize{partLeafs.size()};
    // Find the first leaf from `part` in `dir`.
    if (auto first = llvm::find(dirLeafs, partLeafs.front());
        first != dirLeafs.end()) {
      // A leaf can only appear once in a compound directive, so if `part`
      // is a subsequence of `dir`, it must start here.
      size_t firstPos{
          static_cast<size_t>(std::distance(dirLeafs.begin(), first))};
      llvm::ArrayRef<Directive> subSeq{
          first, std::min<size_t>(dirSize - firstPos, partSize)};
      return subSeq == partLeafs;
    }
    return false;
  }};

  // The directive-name to which the clause applies. [Note: The directive-
  // name-modifier is not necessarily a valid directive name, but that's how
  // it's currently modeled.]
  // This will be set only after other checks pass to avoid emitting irrelevant
  // diagnostics.
  llvm::omp::Directive appliesTo{llvm::omp::Directive::OMPD_unknown};

  auto &modifiers{OmpGetModifiers(x.v)};
  if (auto *dnm{
          OmpGetUniqueModifier<parser::OmpDirectiveNameModifier>(modifiers)}) {
    llvm::omp::Directive sub{dnm->v};
    std::string subName{parser::omp::GetUpperName(sub, version)};
    std::string dirName{parser::omp::GetUpperName(dir, version)};

    parser::CharBlock modifierSource{OmpGetModifierSource(modifiers, dnm)};
    auto desc{
        llvm::omp::getDescriptor(llvm::omp::Modifier::DirectiveNameModifier)};
    std::string modName{desc.getName().str()};

    if (!isConstituent(dir, sub)) {
      context_.Say(modifierSource,
          "%s is not a constituent of the %s directive"_err_en_US, subName,
          dirName);
    } else {
      static llvm::omp::Directives valid45{
          llvm::omp::Directive::OMPD_cancel, //
          llvm::omp::Directive::OMPD_parallel, //
          llvm::omp::Directive::OMPD_target, //
          llvm::omp::Directive::OMPD_target_data, //
          llvm::omp::Directive::OMPD_target_enter_data, //
          llvm::omp::Directive::OMPD_target_exit_data, //
          llvm::omp::Directive::OMPD_target_update, //
          llvm::omp::Directive::OMPD_task, //
          llvm::omp::Directive::OMPD_taskloop, //
      };
      static llvm::omp::Directives valid50{
          valid45 | llvm::omp::Directives{llvm::omp::Directive::OMPD_simd}};
      // 5.1 is the same as 5.0.
      static llvm::omp::Directives valid52{
          valid50 | llvm::omp::Directives{llvm::omp::Directive::OMPD_teams}};
      static llvm::omp::Directives valid60{valid52 |
          llvm::omp::Directives{llvm::omp::Directive::OMPD_taskgraph,
              /*TODO llvm::omp::Directive::OMPD_task_iteration*/}};

      static auto minVersion{[&](llvm::omp::Directive d) {
        if (valid45.test(d)) {
          return llvm::omp::Version(45);
        }
        if (valid50.test(d)) {
          return llvm::omp::Version(50);
        }
        if (valid52.test(d)) {
          return llvm::omp::Version(52);
        }
        if (valid60.test(d)) {
          return llvm::omp::Version(60);
        }
        return llvm::omp::Version{};
      }};
      static auto suggest{[&](llvm::omp::Version v) -> std::string {
        if (v) {
          return ", " + TryVersion(v);
        } else {
          return "";
        }
      }};

      if (version <= 45 && !valid45.test(sub)) {
        context_.Say(modifierSource,
            "%s is not allowed as '%s' in %s%s"_err_en_US, subName, modName,
            ThisVersion(version), suggest(minVersion(sub)));
      } else if (version <= 51 && !valid50.test(sub)) {
        context_.Say(modifierSource,
            "%s is not allowed as '%s' in %s%s"_err_en_US, subName, modName,
            ThisVersion(version), suggest(minVersion(sub)));
      } else if (version <= 52 && !valid52.test(sub)) {
        context_.Say(modifierSource,
            "%s is not allowed as '%s' in %s%s"_err_en_US, subName, modName,
            ThisVersion(version), suggest(minVersion(sub)));
      } else if (!valid60.test(sub)) {
        context_.Say(modifierSource,
            "%s is not allowed as '%s' in %s"_err_en_US, subName, modName,
            ThisVersion(version));
      } else {
        appliesTo = sub;
      }
    }
  } else {
    appliesTo = GetContext().directive;
  }

  if (appliesTo != llvm::omp::Directive::OMPD_unknown) {
    parser::CharBlock source{GetContext().clauseSource};
    for (auto leaf : llvm::omp::getLeafConstructsOrSelf(appliesTo)) {
      auto pair{ifLeafs_.try_emplace(leaf, source)};
      if (!pair.second) {
        std::string ifName{GetUpperName(llvm::omp::Clause::OMPC_if, version)};
        context_
            .Say(source,
                "At most one %s clause can apply to each directive constituent"_err_en_US,
                ifName)
            .Attach(pair.first->second,
                "Previous %s clause applying to the %s constituent"_en_US,
                ifName, GetUpperName(leaf, version));
        break;
      }
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::Detach &x) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  CheckTypeParamInquiry(
      GetContext().clauseSource, x.v.v, llvm::omp::Clause::OMPC_detach);
  // OpenMP 5.2: 12.5.2 Detach clause restrictions
  if (version >= 52) {
    CheckVarIsNotPartOfAnotherVar(GetContext().clauseSource, x.v.v, "DETACH");
  }

  if (const auto *name{parser::Unwrap<parser::Name>(x.v.v)}) {
    if (version >= 52 && IsPointer(*name->symbol)) {
      context_.Say(GetContext().clauseSource,
          "The event-handle: `%s` must not have the POINTER attribute"_err_en_US,
          name->ToString());
    }
    if (!name->symbol->GetType()->IsNumeric(TypeCategory::Integer)) {
      context_.Say(GetContext().clauseSource,
          "The event-handle: `%s` must be of type integer(kind=omp_event_handle_kind)"_err_en_US,
          name->ToString());
    }
  }
}

void OmpStructureChecker::CheckAllowedMapTypes(parser::OmpMapType::Value type,
    llvm::ArrayRef<parser::OmpMapType::Value> allowed) {
  if (llvm::is_contained(allowed, type)) {
    return;
  }

  llvm::SmallVector<std::string> names;
  llvm::transform(
      allowed, std::back_inserter(names), [](parser::OmpMapType::Value val) {
        return parser::ToUpperCaseLetters(
            parser::OmpMapType::EnumToString(val));
      });
  llvm::sort(names);
  context_.Say(GetContext().clauseSource,
      "Only the %s map types are permitted for MAP clauses on the %s directive"_err_en_US,
      llvm::join(names, ", "), ContextDirectiveAsFortran());
}

void OmpStructureChecker::CheckCloseModifierOnMapMembers() {
  std::set<const Symbol *> closeMappedParents;
  llvm::SmallVector<std::pair<const Symbol *, parser::CharBlock>>
      closeMappedMembers;

  for (auto [_, clause] : FindClauses(llvm::omp::Clause::OMPC_map)) {
    const auto &mapClause{std::get<parser::OmpClause::Map>(clause->u).v};

    if (!HasCloseMapModifier(mapClause)) {
      continue;
    }

    const parser::OmpObjectList &objects{
        std::get<parser::OmpObjectList>(mapClause.t)};
    for (const parser::OmpObject &object : objects.v) {
      const Symbol *base{GetBaseObjectSymbol(object)};
      if (!base) {
        continue;
      }

      if (ContainsStructureComponent(object)) {
        std::optional<parser::CharBlock> source{GetObjectSource(object)};
        closeMappedMembers.emplace_back(base, source.value_or(clause->source));
      } else {
        closeMappedParents.insert(base);
      }
    }
  }

  std::set<const Symbol *> warnedParents;
  for (const auto &[parent, source] : closeMappedMembers) {
    if (closeMappedParents.count(parent) == 0 &&
        warnedParents.insert(parent).second) {
      context_.Say(source,
          "OpenMP CLOSE map modifier ignored for structure component; map the base object with CLOSE to apply the modifier"_warn_en_US);
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::Map &x) {
  auto &modifiers{OmpGetModifiers(x.v)};
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  if (auto commas{std::get<bool>(x.v.t)}; !commas && version >= 52) {
    context_.Say(GetContext().clauseSource,
        "The specification of modifiers without comma separators for the "
        "'MAP' clause has been deprecated in OpenMP 5.2"_port_en_US);
  }
  const auto *iterator{OmpGetUniqueModifier<parser::OmpIterator>(modifiers)};
  if (iterator)
    CheckIteratorModifier(*iterator);

  using Directive = llvm::omp::Directive;
  Directive dir{GetContext().directive};
  llvm::ArrayRef<Directive> leafs{llvm::omp::getLeafConstructsOrSelf(dir)};
  parser::OmpMapType::Value mapType{parser::OmpMapType::Value::Storage};
  const parser::OmpObjectList &objects{DEREF(GetOmpObjectList(x))};

  if (auto *type{OmpGetUniqueModifier<parser::OmpMapType>(modifiers)}) {
    using Value = parser::OmpMapType::Value;
    mapType = type->v;

    static auto isValidForVersion{
        [](parser::OmpMapType::Value t, llvm::omp::Version version) {
          switch (t) {
          case parser::OmpMapType::Value::Delete:
            return version < 60;
          case parser::OmpMapType::Value::Alloc:
          case parser::OmpMapType::Value::Release:
            return version <= 60;
          case parser::OmpMapType::Value::Storage:
            return version >= 60;
          default:
            return true;
          }
        }};

    llvm::SmallVector<parser::OmpMapType::Value> mapEnteringTypes{[&]() {
      llvm::SmallVector<parser::OmpMapType::Value> result;
      for (size_t i{0}; i != parser::OmpMapType::Value_enumSize; ++i) {
        auto t{static_cast<parser::OmpMapType::Value>(i)};
        if (isValidForVersion(t, version) && IsMapEnteringType(t)) {
          result.push_back(t);
        }
      }
      return result;
    }()};
    llvm::SmallVector<parser::OmpMapType::Value> mapExitingTypes{[&]() {
      llvm::SmallVector<parser::OmpMapType::Value> result;
      for (size_t i{0}; i != parser::OmpMapType::Value_enumSize; ++i) {
        auto t{static_cast<parser::OmpMapType::Value>(i)};
        if (isValidForVersion(t, version) && IsMapExitingType(t)) {
          result.push_back(t);
        }
      }
      return result;
    }()};

    if (llvm::is_contained(leafs, Directive::OMPD_target) ||
        llvm::is_contained(leafs, Directive::OMPD_target_data)) {
      if (version >= 60) {
        // Map types listed in the decay table. [6.0:276]
        CheckAllowedMapTypes(type->v,
            {Value::Alloc, Value::Release, Value::Storage, Value::From,
                Value::To, Value::Tofrom});
      } else {
        CheckAllowedMapTypes(
            type->v, {Value::Alloc, Value::From, Value::To, Value::Tofrom});
      }
    } else if (llvm::is_contained(leafs, Directive::OMPD_target_enter_data)) {
      CheckAllowedMapTypes(type->v, mapEnteringTypes);
    } else if (llvm::is_contained(leafs, Directive::OMPD_target_exit_data)) {
      CheckAllowedMapTypes(type->v, mapExitingTypes);
    }
  }

  if (auto *attach{
          OmpGetUniqueModifier<parser::OmpAttachModifier>(modifiers)}) {
    bool mapEnteringConstructOrMapper{
        llvm::is_contained(leafs, Directive::OMPD_target) ||
        llvm::is_contained(leafs, Directive::OMPD_target_data) ||
        llvm::is_contained(leafs, Directive::OMPD_target_enter_data) ||
        llvm::is_contained(leafs, Directive::OMPD_declare_mapper)};

    if (!mapEnteringConstructOrMapper || !IsMapEnteringType(mapType)) {
      const auto &desc{
          llvm::omp::getDescriptor(llvm::omp::Modifier::AttachModifier)};
      context_.Say(OmpGetModifierSource(modifiers, attach),
          "The '%s' modifier can only appear on a map-entering construct or on a DECLARE_MAPPER directive"_err_en_US,
          desc.getName());
    }

    auto hasBasePointer{[&](const SomeExpr &item) {
      SymbolVector symbols{evaluate::GetSymbolVector(item)};
      return llvm::any_of(
          symbols, [](SymbolRef s) { return IsPointer(s.get()); });
    }};

    evaluate::ExpressionAnalyzer ea{context_};
    auto restore{ea.AllowWholeAssumedSizeArray(true)};
    for (auto &object : objects.v) {
      if (const parser::Designator *d{GetDesignatorFromObj(object)}) {
        if (auto &&expr{ea.Analyze(*d)}) {
          if (hasBasePointer(*expr)) {
            continue;
          }
        }
      }
      auto source{GetObjectSource(object)};
      context_.Say(source ? *source : GetContext().clauseSource,
          "A list-item that appears in a map clause with the ATTACH modifier must have a base-pointer"_err_en_US);
    }
  }

  auto &&typeMods{
      OmpGetRepeatableModifier<parser::OmpMapTypeModifier>(modifiers)};
  struct Less {
    using Iterator = decltype(typeMods.begin());
    bool operator()(Iterator a, Iterator b) const {
      const parser::OmpMapTypeModifier *pa = *a;
      const parser::OmpMapTypeModifier *pb = *b;
      return pa->v < pb->v;
    }
  };
  if (auto maybeIter{FindDuplicate<Less>(typeMods)}) {
    context_.Say(GetContext().clauseSource,
        "Duplicate map-type-modifier entry '%s' will be ignored"_warn_en_US,
        parser::ToUpperCaseLetters(
            parser::OmpMapTypeModifier::EnumToString((**maybeIter)->v)));
  }

  if (version < 60) {
    for (const parser::OmpObject &object : objects.v) {
      if (IsWholeAssumedSizeArray(object)) {
        auto maybeSource{GetObjectSource(object)};
        context_.Say(maybeSource.value_or(GetContext().clauseSource),
            "Whole assumed-size arrays are not allowed on MAP clause"_err_en_US);
      }
    }
  }

  // Warn if a variable with implicit or explicit SAVE attribute appears in a
  // map clause without the ALWAYS modifier. Under OpenMP's reference-
  // counted map semantics, the map operation for such a variable may be
  // skipped if it is already present on the device, unless ALWAYS is
  // specified.
  bool hasAlwaysModifier{
      OmpGetUniqueModifier<parser::OmpAlwaysModifier>(modifiers) != nullptr};
  if (!hasAlwaysModifier) {
    // The ALWAYS modifier may have been canonicalized into an
    // OmpMapTypeModifier with value Always (see canonicalize-omp.cpp).
    for (auto *typeMod :
        OmpGetRepeatableModifier<parser::OmpMapTypeModifier>(modifiers)) {
      if (typeMod->v == parser::OmpMapTypeModifier::Value::Always) {
        hasAlwaysModifier = true;
        break;
      }
    }
  }
  if (!hasAlwaysModifier) {
    // Track base symbols already warned about within this clause so that a
    // list item and one of its components (e.g. `map(x, x%y)`) yield only one
    // diagnostic per base variable.
    llvm::SmallPtrSet<const Symbol *, 4> warnedBases;
    for (const parser::OmpObject &object : objects.v) {
      const Symbol *baseSym{nullptr};
      if (const parser::Designator *d{GetDesignatorFromObj(object)}) {
        // For designators (including component references and subscripts),
        // use the leftmost name so that `x%y` is treated as `x`.
        baseSym = parser::GetFirstName(*d).symbol;
      } else {
        baseSym = GetObjectSymbol(object);
      }
      if (!baseSym) {
        continue;
      }
      const Symbol &ultimate{baseSym->GetUltimate()};
      // COMMON block members have static storage that persists across target
      // regions just like SAVEd variables, so the same reference-counted map
      // concern applies. However, the persistence only matters if the variable
      // is DECLARE TARGET'd (or belongs to a DECLARE TARGET'd COMMON block),
      // because that is what makes its device instance persist across regions.
      bool isSaved{IsSaved(ultimate)};
      const Symbol *commonBlock{semantics::FindCommonBlockContaining(ultimate)};
      bool inCommon{!isSaved && commonBlock != nullptr};
      if (!isSaved && !inCommon) {
        continue;
      }
      bool isDeclareTarget{ultimate.test(Symbol::Flag::OmpDeclareTarget) ||
          (commonBlock && commonBlock->test(Symbol::Flag::OmpDeclareTarget))};
      if (!isDeclareTarget || !warnedBases.insert(&ultimate).second) {
        continue;
      }
      auto maybeSource{GetObjectSource(object)};
      if (isSaved) {
        context_.Warn(common::UsageWarning::OpenMPMapSaveWithoutAlways,
            maybeSource.value_or(GetContext().clauseSource),
            "Variable '%s' has the SAVE attribute and appears in a MAP clause without the ALWAYS modifier; the map operation may be skipped when the variable is already present on the device"_warn_en_US,
            ultimate.name());
      } else {
        context_.Warn(common::UsageWarning::OpenMPMapSaveWithoutAlways,
            maybeSource.value_or(GetContext().clauseSource),
            "Variable '%s' is a member of a COMMON block and appears in a MAP clause without the ALWAYS modifier; the map operation may be skipped when the variable is already present on the device"_warn_en_US,
            ultimate.name());
      }
    }
  }

  // Track descriptor maps to warn about enter maps without matching exits in
  // this scope. Reference modifiers control descriptor mapping
  // explicitly. Iterator-dependent maps transfer only selected data, so they
  // neither introduce a descriptor map nor release one on exit.
  bool hasRefModifier{
      OmpGetUniqueModifier<parser::OmpRefModifier>(modifiers) != nullptr};
  if (!hasRefModifier &&
      (llvm::is_contained(leafs, Directive::OMPD_target_enter_data) ||
          llvm::is_contained(leafs, Directive::OMPD_target_exit_data))) {
    UnorderedSymbolSet iteratorSymbols;
    if (iterator) {
      for (const parser::OmpIteratorSpecifier &iterSpec : iterator->v) {
        const auto &typeDecl{std::get<parser::TypeDeclarationStmt>(iterSpec.t)};
        const auto &entities{
            std::get<std::list<parser::EntityDecl>>(typeDecl.t)};
        for (const parser::EntityDecl &entity : entities) {
          const auto &name{std::get<parser::ObjectName>(entity.t)};
          if (name.symbol)
            iteratorSymbols.insert(name.symbol->GetUltimate());
        }
      }
    }

    for (const parser::OmpObject &object : objects.v) {
      bool referencesIterator{false};
      if (const auto *designator{GetDesignatorFromObj(object)}) {
        OmpIteratorReferenceChecker checker{iteratorSymbols};
        parser::Walk(*designator, checker);
        referencesIterator = checker.found();
      }
      if (referencesIterator)
        continue;

      if (const Symbol *sym{GetObjectSymbol(object, /*ultimate=*/true)}) {
        if (HasTemporaryStackDescriptor(*sym)) {
          auto maybeSource{GetObjectSource(object)};
          parser::CharBlock source{
              maybeSource.value_or(GetContext().clauseSource)};
          if (sym->owner().IsDerivedType() && IsAllocatable(*sym)) {
            if (const auto *designator{GetDesignatorFromObj(object)}) {
              source = designator->source;
            }
          }
          if (llvm::is_contained(leafs, Directive::OMPD_target_enter_data)) {
            tempDescriptorEnterMaps_.emplace(sym, source);
          } else {
            tempDescriptorExitMaps_.insert(sym);
          }
        }
      }
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::Device &x) {
  const parser::OmpDeviceClause &deviceClause{x.v};
  const auto &device{std::get<parser::ScalarIntExpr>(deviceClause.t)};
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  // The predefined identifiers omp_initial_device (-1) and omp_invalid_device
  // (-2) were introduced in OpenMP 5.2. Under earlier versions the device
  // expression must be a non-negative integer.
  if (version >= 52) {
    if (const auto v{GetIntValue(device)}) {
      if (*v < -2) {
        context_.Say(GetContext().clauseSource,
            "The device expression of the DEVICE clause must be a non-negative integer expression, 'omp_initial_device' (-1), or 'omp_invalid_device' (-2)"_err_en_US);
      }
    }
  } else {
    RequiresPositiveParameter(
        llvm::omp::Clause::OMPC_device, device, "device expression");
  }
  llvm::omp::Directive dir{GetContext().directive};

  auto &modifiers{OmpGetModifiers(deviceClause)};

  if (auto *deviceMod{
          OmpGetUniqueModifier<parser::OmpDeviceModifier>(modifiers)}) {
    using Value = parser::OmpDeviceModifier::Value;
    if (dir != llvm::omp::OMPD_target && deviceMod->v == Value::Ancestor) {
      auto name{llvm::omp::getDescriptor(llvm::omp::Modifier::DeviceModifier)
              .getName()};
      context_.Say(OmpGetModifierSource(modifiers, deviceMod),
          "The ANCESTOR %s must not appear on the DEVICE clause on any directive other than the TARGET construct. Found on %s construct."_err_en_US,
          name, parser::omp::GetUpperName(dir, version));
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::Depend &x) {
  llvm::omp::Directive dir{GetContext().directive};
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  auto *doaDep{std::get_if<parser::OmpDoacross>(&x.v.u)};
  auto *taskDep{std::get_if<parser::OmpDependClause::TaskDep>(&x.v.u)};
  assert(((doaDep == nullptr) != (taskDep == nullptr)) &&
      "Unexpected alternative in update clause");

  if (doaDep) {
    CheckDoacross(*doaDep, llvm::omp::Clause::OMPC_depend);
  } else {
    using Modifier = parser::OmpDependClause::TaskDep::Modifier;
    auto &modifiers{std::get<std::optional<std::list<Modifier>>>(taskDep->t)};
    if (!modifiers) {
      context_.Say(GetContext().clauseSource,
          "A DEPEND clause on a TASK construct must have a valid task dependence type"_err_en_US);
      return;
    }
    CheckTaskDependenceType(taskDep->GetTaskDepType());
  }

  if (dir == llvm::omp::OMPD_depobj) {
    // [5.0:255:11], [5.1:288:3]
    // A depend clause on a depobj construct must not have source, sink [or
    // depobj](5.0) as dependence-type.
    if (version >= 50) {
      bool invalidDep{false};
      if (taskDep) {
        if (version == 50) {
          invalidDep = taskDep->GetTaskDepType() ==
              parser::OmpTaskDependenceType::Value::Depobj;
        }
      } else {
        invalidDep = true;
      }
      if (invalidDep) {
        context_.Say(GetContext().clauseSource,
            "A DEPEND clause on a DEPOBJ construct must not have %s as dependence type"_err_en_US,
            version == 50 ? "SINK, SOURCE or DEPOBJ" : "SINK or SOURCE");
      }
    }
  } else if (dir != llvm::omp::OMPD_ordered_standalone) {
    if (doaDep) {
      context_.Say(GetContext().clauseSource,
          "The SINK and SOURCE dependence types can only be used with the ORDERED directive, used here in the %s construct"_err_en_US,
          parser::omp::GetUpperName(dir, version));
    } else if (dir == llvm::omp::OMPD_taskwait &&
        taskDep->GetTaskDepType() ==
            parser::OmpTaskDependenceType::Value::Mutexinoutset) {
      // A depend clause on a taskwait construct must not have
      // mutexinoutset as dependence-type.
      context_.Say(GetContext().clauseSource,
          "A DEPEND clause on a TASKWAIT construct must not have MUTEXINOUTSET as dependence type"_err_en_US);
    }
  }
  if (taskDep) {
    auto &objList{*GetOmpObjectList(*taskDep)};
    if (dir == llvm::omp::OMPD_depobj) {
      // [5.0:255:13], [5.1:288:6], [5.2:322:26]
      // A depend clause on a depobj construct must only specify one locator.
      if (objList.v.size() != 1) {
        context_.Say(GetContext().clauseSource,
            "A DEPEND clause on a DEPOBJ construct must only specify "
            "one locator"_err_en_US);
      }
    }
    // [5.0:256:1-2], [5.1:288:19-20], [5.2:323:1-2]
    // With the DEPOBJ dependence type, array sections cannot be specified and
    // the list items must be depend objects (scalar integer variables of kind
    // omp_depend_kind, which is c_intptr_t). This does not apply on the DEPOBJ
    // construct itself, where the DEPOBJ dependence type is already disallowed.
    bool isDepobjType{dir != llvm::omp::OMPD_depobj &&
        taskDep->GetTaskDepType() ==
            parser::OmpTaskDependenceType::Value::Depobj};
    auto checkDepobjVar = [&](const parser::OmpObject &object) {
      if (IsCoindexedObject(object)) {
        // Earlier versions are diagnosed by CheckArgumentObjectKind.
        if (version >= 61) {
          context_.Say(*parser::omp::GetObjectSource(object),
              "A coindexed object is not allowed as a list item on %s clause"_err_en_US,
              parser::omp::GetUpperName(
                  llvm::omp::Clause::OMPC_depend, version));
        }
        return;
      }
      const parser::Designator *designator{GetDesignatorFromObj(object)};
      if (!designator) {
        context_.Say(GetContext().clauseSource,
            "A list item in a DEPEND clause with the DEPOBJ dependence type must be a depend object"_err_en_US);
        return;
      }
      evaluate::ExpressionAnalyzer ea{context_};
      auto restore{ea.AllowWholeAssumedSizeArray(true)};
      MaybeExpr expr{ea.Analyze(*designator)};
      if (!expr) {
        return;
      }
      // A depend object is a scalar integer of omp_depend_kind (c_intptr_t).
      // Rank() != 0 also catches whole arrays, not just array sections, so use
      // a single diagnostic describing the required depend-object type.
      std::optional<evaluate::DynamicType> type{expr->GetType()};
      int depobjKind{static_cast<int>(
          context_.targetCharacteristics().integerKindForPointer())};
      if (expr->Rank() != 0 || !type ||
          type->category() != evaluate::TypeCategory::Integer ||
          type->kind() != depobjKind) {
        context_.Say(GetContext().clauseSource,
            "A list item in a DEPEND clause with the DEPOBJ dependence type must be a depend object (a scalar integer variable of kind omp_depend_kind)"_err_en_US);
      }
    };
    for (const auto &object : objList.v) {
      if (const auto *name{GetCommonBlockFromObj(object)}) {
        context_.Say(GetContext().clauseSource,
            "Common block name ('%s') cannot appear in a DEPEND "
            "clause"_err_en_US,
            name->ToString());
      } else if (auto *dataRef{GetDataRefFromObj(object)}) {
        if (isDepobjType) {
          checkDepobjVar(object);
        } else {
          CheckDependList(*dataRef);
          CheckArraySectionStrides(*dataRef, llvm::omp::Clause::OMPC_depend);
          if (const auto *arr{GetArrayElementFromObj(object)}) {
            CheckArraySection(
                *arr, GetLastName(*dataRef), llvm::omp::Clause::OMPC_depend);
          }
        }
      }
      if (!isDepobjType) {
        AnalyzeSubstring(object);
      }
    }
    auto &modifiers{OmpGetModifiers(*taskDep)};
    if (auto *iter{OmpGetUniqueModifier<parser::OmpIterator>(modifiers)}) {
      CheckIteratorModifier(*iter);
      if (dir == llvm::omp::OMPD_depobj) {
        context_.Say(GetContext().clauseSource,
            "An iterator-modifier may specify multiple locators, a DEPEND clause on a DEPOBJ construct must only specify one locator"_warn_en_US);
      }
    }
  }
}

void OmpStructureChecker::CheckCopyingPolymorphicAllocatable(
    SymbolSourceMap &symbols, const llvm::omp::Clause clause) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  if (context_.ShouldWarn(common::UsageWarning::Portability)) {
    for (auto &[symbol, source] : symbols) {
      if (IsPolymorphicAllocatable(*symbol)) {
        context_.Warn(common::UsageWarning::Portability, source,
            "If a polymorphic variable with allocatable attribute '%s' is in %s clause, the behavior is unspecified"_port_en_US,
            symbol->name(), parser::omp::GetUpperName(clause, version));
      }
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::Copyprivate &x) {
  SymbolSourceMap symbols;
  GetSymbolsInObjectList(x.v, symbols);
  CheckIntentInPointer(symbols, llvm::omp::Clause::OMPC_copyprivate);
  CheckCopyingPolymorphicAllocatable(
      symbols, llvm::omp::Clause::OMPC_copyprivate);
}

void OmpStructureChecker::Enter(const parser::OmpClause::Lastprivate &x) {
  const auto &objectList{*GetOmpObjectList(x)};
  CheckVarIsNotPartOfAnotherVar(GetContext().clauseSource, objectList,
      "LASTPRIVATE",
      /*checkSubstrings=*/context_.langOptions().getOpenMPVersion() < 52);
  CheckCrayPointee(objectList, "LASTPRIVATE");

  DirectivesClauseTriple dirClauseTriple;
  SymbolSourceMap currSymbols;
  GetSymbolsInObjectList(objectList, currSymbols);
  CheckDefinableObjects(currSymbols, llvm::omp::Clause::OMPC_lastprivate);
  CheckIntentInPointer(currSymbols, llvm::omp::Clause::OMPC_lastprivate);
  CheckCopyingPolymorphicAllocatable(
      currSymbols, llvm::omp::Clause::OMPC_lastprivate);

  // Check lastprivate variables in worksharing constructs
  dirClauseTriple.emplace(llvm::omp::Directive::OMPD_do,
      std::make_pair(
          llvm::omp::Directive::OMPD_parallel, llvm::omp::privateReductionSet));
  dirClauseTriple.emplace(llvm::omp::Directive::OMPD_sections,
      std::make_pair(
          llvm::omp::Directive::OMPD_parallel, llvm::omp::privateReductionSet));

  CheckPrivateSymbolsInOuterCxt(
      currSymbols, dirClauseTriple, llvm::omp::Clause::OMPC_lastprivate);

  auto &modifiers{OmpGetModifiers(x.v)};
  using LastprivateModifier = parser::OmpLastprivateModifier;
  if (auto *modifier{OmpGetUniqueModifier<LastprivateModifier>(modifiers)}) {
    CheckLastprivateModifier(*modifier);
    if (modifier->v == LastprivateModifier::Value::Conditional) {
      // A conditional lastprivate list item must be a scalar variable of
      // intrinsic Numeric or Logical category.  Arrays are excluded by the
      // rank check; character, derived, and polymorphic entities by the
      // category check.
      auto checkConditionalItem{[&](const Symbol &symbol,
                                    const parser::CharBlock &source) {
        // Resolve host/use-association so the type and attribute checks see
        // the entity's real properties, not the local association symbol.
        const Symbol &ultimate{symbol.GetUltimate()};
        const DeclTypeSpec *type{ultimate.GetType()};
        bool isScalarIntrinsicNonChar{ultimate.Rank() == 0 && type &&
            (type->category() == DeclTypeSpec::Category::Numeric ||
                type->category() == DeclTypeSpec::Category::Logical)};
        if (!isScalarIntrinsicNonChar) {
          context_.Say(source,
              "A list item that appears in a LASTPRIVATE clause with the "
              "CONDITIONAL modifier must be a scalar variable with intrinsic "
              "type, as defined by the Fortran language, excluding character "
              "type, but '%s' is not"_err_en_US,
              symbol.name());
        } else if (IsAllocatableOrPointer(ultimate)) {
          // Standard-legal, but lowering does not yet preserve descriptors.
          // TODO: support POINTER/ALLOCATABLE conditional lastprivate.
          context_.Say(source,
              "A POINTER or ALLOCATABLE list item is not yet supported by "
              "Flang in a LASTPRIVATE clause with the CONDITIONAL modifier, "
              "'%s'"_err_en_US,
              symbol.name());
        }
      }};
      // Check whole variables (Designator -> DataRef -> Name) and
      // common blocks (a bare Name, rejected above as having no type).
      // Array elements, sections, components, and substrings are other
      // designator forms, left to the general OpenMP object diagnostics.
      for (const parser::OmpObject &object : objectList.v) {
        const parser::Name *name{std::get_if<parser::Name>(&object.u)};
        if (!name) {
          if (const auto *designator{
                  std::get_if<parser::Designator>(&object.u)}) {
            if (const auto *dataRef{
                    std::get_if<parser::DataRef>(&designator->u)}) {
              name = std::get_if<parser::Name>(&dataRef->u);
            }
          }
        }
        if (name && name->symbol) {
          checkConditionalItem(*name->symbol, name->source);
        }
      }
    }
  }
}

// Add any restrictions related to Modifiers/Directives with
// Lastprivate clause here:
void OmpStructureChecker::CheckLastprivateModifier(
    const parser::OmpLastprivateModifier &modifier) {
  using LastprivateModifier = parser::OmpLastprivateModifier;
  const DirectiveContext &dirCtx{GetContext()};
  if (modifier.v != LastprivateModifier::Value::Conditional) {
    return;
  }
  // The conditional lastprivate-modifier must not be specified on a taskloop
  // or distribute directive.  Checking leaf constructs also covers combined
  // and composite forms such as `teams distribute` or `taskloop simd`.
  llvm::ArrayRef<llvm::omp::Directive> leafs{
      llvm::omp::getLeafConstructsOrSelf(dirCtx.directive)};
  if (llvm::is_contained(leafs, llvm::omp::Directive::OMPD_taskloop)) {
    context_.Say(GetContext().clauseSource,
        "'CONDITIONAL' modifier on lastprivate clause with TASKLOOP "
        "directive is not allowed"_err_en_US);
  }
  if (llvm::is_contained(leafs, llvm::omp::Directive::OMPD_distribute)) {
    context_.Say(GetContext().clauseSource,
        "'CONDITIONAL' modifier on lastprivate clause with DISTRIBUTE "
        "directive is not allowed"_err_en_US);
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::Copyin &x) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  SymbolSourceMap currSymbols;
  GetSymbolsInObjectList(x.v, currSymbols);
  CheckCopyingPolymorphicAllocatable(
      currSymbols, llvm::omp::Clause::OMPC_copyin);

  // COPYIN is not allowed on TARGET, so if it is the only leaf,
  // a diagnostic has already been emitted.
  auto leafs{llvm::omp::getLeafConstructsOrSelf(dirStack_.back()->DirId())};
  if (leafs.size() > 1 && llvm::is_contained(leafs, llvm::omp::OMPD_target)) {
    context_.Say(GetContext().clauseSource,
        "%s clause is not allowed on a compound directive with %s as a constituent"_err_en_US,
        GetUpperName(llvm::omp::Clause::OMPC_copyin, version),
        GetUpperName(llvm::omp::Directive::OMPD_target, version));
  }
}

void OmpStructureChecker::CheckStructureComponent(
    const parser::OmpObject &object, llvm::omp::Clause clauseId) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  if (auto *desg{GetDesignatorFromObj(object)}) {
    if (auto *symbol{GetLastName(*desg).symbol}) {
      if (!IsTypeParamInquiry(*symbol) &&
          std::holds_alternative<parser::DataRef>(desg->u)) {
        evaluate::ExpressionAnalyzer ea{context_};
        auto restore{ea.AllowWholeAssumedSizeArray(true)};
        MaybeExpr expr{ea.Analyze(*desg)};
        if (expr && evaluate::HasStructureComponent(*expr)) {
          context_.Say(desg->source,
              "A variable that is part of another variable cannot appear on the %s clause"_err_en_US,
              parser::omp::GetUpperName(clauseId, version));
        }
      }
    }
  }
}

void OmpStructureChecker::CheckStructureComponent(
    const parser::OmpObjectList &objects, llvm::omp::Clause clauseId) {
  for (const parser::OmpObject &object : objects.v) {
    CheckStructureComponent(object, clauseId);
  }
}

void OmpStructureChecker::Enter(
    const parser::OmpClause::UpdateDependObjects &x) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  auto *taskType = std::get_if<parser::OmpTaskDependenceType>(&x.v.u);
  if (taskType) {
    CheckTaskDependenceType(taskType->v);
  }

  // [5.1:288:4-5]
  // An update clause on a depobj construct must not have source, sink or depobj
  // as dependence-type.
  // [5.2:322:3]
  // task-dependence-type must not be depobj.
  assert(GetContext().directive == llvm::omp::OMPD_depobj &&
      "Unexpected directive");

  if (version >= 51) {
    bool invalidDep{false};
    if (taskType) {
      invalidDep = taskType->v == parser::OmpTaskDependenceType::Value::Depobj;
    } else {
      invalidDep = true;
    }
    if (invalidDep) {
      context_.Say(GetContext().clauseSource,
          "An UPDATE clause on a DEPOBJ construct must not have SINK, SOURCE or DEPOBJ as dependence type"_err_en_US);
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::UseDevicePtr &x) {
  CheckStructureComponent(x.v, llvm::omp::Clause::OMPC_use_device_ptr);
  SymbolSourceMap currSymbols;
  GetSymbolsInObjectList(x.v, currSymbols);
  semantics::UnorderedSymbolSet listVars;
  for (auto [_, clause] : FindClauses(llvm::omp::Clause::OMPC_use_device_ptr)) {
    const auto &useDevicePtrClause{
        std::get<parser::OmpClause::UseDevicePtr>(clause->u)};
    const auto &useDevicePtrList{useDevicePtrClause.v};
    std::list<parser::Name> useDevicePtrNameList;
    for (const auto &ompObject : useDevicePtrList.v) {
      if (const auto *name{parser::Unwrap<parser::Name>(ompObject)}) {
        if (name->symbol) {
          if (!(IsBuiltinCPtr(*(name->symbol)))) {
            context_.Warn(common::UsageWarning::OpenMPUsage, clause->source,
                "Use of non-C_PTR type '%s' in USE_DEVICE_PTR is deprecated, use USE_DEVICE_ADDR instead"_warn_en_US,
                name->ToString());
          } else {
            useDevicePtrNameList.push_back(*name);
          }
        }
      }
    }
    CheckMultipleOccurrence(
        listVars, useDevicePtrNameList, clause->source, "USE_DEVICE_PTR");
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::UseDeviceAddr &x) {
  CheckStructureComponent(x.v, llvm::omp::Clause::OMPC_use_device_addr);
  SymbolSourceMap currSymbols;
  GetSymbolsInObjectList(x.v, currSymbols);
  semantics::UnorderedSymbolSet listVars;

  for (auto [_, clause] :
      FindClauses(llvm::omp::Clause::OMPC_use_device_addr)) {
    const auto &useDeviceAddrClause{
        std::get<parser::OmpClause::UseDeviceAddr>(clause->u)};
    const auto &useDeviceAddrList{useDeviceAddrClause.v};
    std::list<parser::Name> useDeviceAddrNameList;
    for (const auto &ompObject : useDeviceAddrList.v) {
      if (const auto *name{parser::Unwrap<parser::Name>(ompObject)}) {
        if (name->symbol) {
          useDeviceAddrNameList.push_back(*name);
        }
      }
    }
    CheckMultipleOccurrence(
        listVars, useDeviceAddrNameList, clause->source, "USE_DEVICE_ADDR");
  }
}

static constexpr std::string_view predefinedAllocatorNames[]{
    "omp_default_mem_alloc", "omp_large_cap_mem_alloc", "omp_const_mem_alloc",
    "omp_high_bw_mem_alloc", "omp_low_lat_mem_alloc", "omp_cgroup_mem_alloc",
    "omp_pteam_mem_alloc", "omp_thread_mem_alloc"};

// omp_null_allocator and omp_null_mem_space are not themselves predefined
// handles, but [6.0:315-316] gives each its own allowance.
static constexpr std::string_view nullAllocatorName[]{"omp_null_allocator"};

struct UsesAllocatorsMemSpaceName {
  std::string_view name;
  unsigned since;
};

static constexpr UsesAllocatorsMemSpaceName usesAllocatorsMemSpaceNames[]{
    {"omp_default_mem_space", 50},
    {"omp_large_cap_mem_space", 50},
    {"omp_const_mem_space", 50},
    {"omp_high_bw_mem_space", 50},
    {"omp_low_lat_mem_space", 50},
    {"omp_null_mem_space", 60},
};

static bool IsUsesAllocatorsMemSpaceName(
    const parser::Name &name, llvm::omp::Version version) {
  return llvm::any_of(usesAllocatorsMemSpaceNames, [&](const auto &candidate) {
    return version >= candidate.since && name.ToString() == candidate.name;
  });
}

// Whether the ultimate symbol is an entity of the intrinsic omp_lib module
// shipped with the compiler, as opposed to a same-named entity of a
// user-defined module.
static bool IsIntrinsicOmpLibEntity(const Symbol &ultimate) {
  const Scope &scope{ultimate.owner()};
  if (!scope.IsModule()) {
    return false;
  }
  const Symbol *module{scope.symbol()};
  return module && module->name() == "omp_lib" &&
      scope.parent().IsIntrinsicModules();
}

static bool IsIntrinsicOmpAlloctrait(
    const DerivedTypeSpec &derived, SemanticsContext &context) {
  const Scope *scope{context.GetBuiltinModule("omp_lib")};
  const Symbol *symbol{scope ? scope->FindSymbol(SourceName{"omp_alloctrait",
                                   std::strlen("omp_alloctrait")})
                             : nullptr};
  return symbol && IsIntrinsicOmpLibEntity(*symbol) &&
      &derived.typeSymbol() == &symbol->GetUltimate();
}

// Recognition of a predefined allocator differs by version.
//
// [5.2:182] asks whether the allocator *is* a predefined allocator, so it
// identifies the entity: a use-associated rename of the intrinsic omp_lib
// entity still denotes it, while an unrelated declaration -- even one with the
// same spelling, the same value, or in a user module named omp_lib -- does not.
//
// [6.0:315] instead asks whether the allocator is an identifier that *matches
// the name of* a predefined allocator, which is a property of the identifier
// written in the clause, not of the entity it resolves to. A local declaration
// of a predefined spelling therefore qualifies, while a rename to some other
// name does not, even when it denotes the intrinsic entity.
static bool IsPredefinedHandle(const parser::Name &name,
    llvm::ArrayRef<std::string_view> names, llvm::omp::Version version) {
  if (version >= 60) {
    return llvm::is_contained(names, name.ToString());
  }
  if (const Symbol *symbol{name.symbol}) {
    const Symbol &ultimate{symbol->GetUltimate()};
    return IsIntrinsicOmpLibEntity(ultimate) &&
        llvm::is_contained(names, ultimate.name().ToString());
  }
  return false;
}

static bool ClauseHasTargetEffect(llvm::omp::Directive directive,
    llvm::omp::Clause clause, llvm::omp::Version version,
    SemanticsContext &semaCtx) {
  llvm::ArrayRef<llvm::omp::Directive> leafs{
      llvm::omp::getLeafConstructsOrSelf(directive)};
  if (!llvm::is_contained(leafs, llvm::omp::Directive::OMPD_target)) {
    return false;
  }
  if (leafs.size() == 1) {
    return IsClauseAllowedOnDirective(
        clause, llvm::omp::Directive::OMPD_target, version, &semaCtx);
  }

  // Compound distribution can override direct TARGET clause permission.
  switch (clause) {
  case llvm::omp::Clause::OMPC_private:
  case llvm::omp::Clause::OMPC_shared:
    return false;
  case llvm::omp::Clause::OMPC_firstprivate:
  case llvm::omp::Clause::OMPC_lastprivate:
  case llvm::omp::Clause::OMPC_reduction:
  case llvm::omp::Clause::OMPC_linear:
    return true;
  default:
    break;
  }

  return (llvm::omp::isDataSharingAttributeClause(clause, version) ||
             clause == llvm::omp::Clause::OMPC_map) &&
      IsClauseAllowedOnDirective(
          clause, llvm::omp::Directive::OMPD_target, version, &semaCtx);
}

void OmpStructureChecker::CheckUsesAllocatorsSpec(
    const parser::OmpUsesAllocatorsClause::AllocatorSpec &spec) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  bool isLegacySyntax{std::get<bool>(spec.t)};

  auto &modifiers{OmpGetModifiers(spec)};
  const auto *memSpace{OmpGetUniqueModifier<parser::OmpMemSpace>(modifiers)};
  const auto *traits{OmpGetUniqueModifier<parser::OmpTraitsArray>(modifiers)};

  const parser::Expr &allocatorExpr{
      std::get<parser::ScalarIntExpr>(spec.t).thing.thing.value()};
  parser::CharBlock allocatorSource{allocatorExpr.source};
  const parser::Name *allocatorName{
      parser::Unwrap<parser::Name>(allocatorExpr)};

  // [5.2:182] The allocator expression must be a base language identifier.
  if (!allocatorName) {
    context_.Say(allocatorSource,
        "The allocator in a USES_ALLOCATORS clause must be a base language identifier"_err_en_US);
    return;
  }

  bool isPredefined{
      IsPredefinedHandle(*allocatorName, predefinedAllocatorNames, version)};
  // [6.0:315] The clause has no effect for an allocator argument value of
  // omp_null_allocator, and [6.0:316] exempts it from the variable rule. It
  // has no such allowance before 6.0.
  bool isNullAllocator{version >= 60 &&
      IsPredefinedHandle(*allocatorName, nullAllocatorName, version)};

  // [5.2:182] If allocator is a predefined allocator, no modifiers may be
  // specified. This also covers the pre-5.2 rule that predefined allocators
  // cannot have traits specified.
  if (isPredefined && (memSpace || traits)) {
    context_.Say(allocatorSource,
        "A predefined allocator '%s' in a USES_ALLOCATORS clause cannot have modifiers or traits specified"_err_en_US,
        allocatorName->ToString());
  }

  if (!isPredefined && !isNullAllocator) {
    // [5.2:182] If allocator is not a predefined allocator, it must be a
    // variable. Before 6.0 this also rejects omp_null_allocator, which is a
    // named constant and is not one of the predefined allocators.
    const Symbol *symbol{allocatorName->symbol};
    if (!symbol || !IsVariableName(*symbol)) {
      context_.Say(allocatorSource,
          "A non-predefined allocator '%s' in a USES_ALLOCATORS clause must be a variable"_err_en_US,
          allocatorName->ToString());
    }
    // [5.0:175], [5.1:203] Non-predefined allocators appearing in a
    // uses_allocators clause must have traits specified. The requirement was
    // removed in 5.2, where omitted traits mean an empty traits array.
    if (version < 52 && !traits) {
      context_.Say(allocatorSource,
          "A non-predefined allocator '%s' in a USES_ALLOCATORS clause must have traits specified in %s"_err_en_US,
          allocatorName->ToString(), ThisVersion(version));
    }
  }

  // [5.2:182] The allocator argument must not appear in other data-sharing
  // attribute clauses or data-mapping attribute clauses on the same construct.
  if (const Symbol *symbol{allocatorName->symbol}) {
    const Symbol &ultimate{symbol->GetUltimate()};
    const parser::OmpDirectiveSpecification &dirSpec{*dirStack_.back()};
    for (const parser::OmpClause &clause : dirSpec.Clauses().v) {
      llvm::omp::Clause id{clause.Id()};
      if (id == llvm::omp::Clause::OMPC_uses_allocators) {
        continue;
      }
      if (!llvm::omp::isDataSharingAttributeClause(id, version) &&
          id != llvm::omp::Clause::OMPC_map) {
        continue;
      }
      if (!ClauseHasTargetEffect(
              GetContext().directive, id, version, context_)) {
        continue;
      }
      const parser::OmpObjectList *objects{GetOmpObjectList(clause)};
      if (!objects) {
        continue;
      }
      for (const parser::OmpObject &object : objects->v) {
        if (const Symbol *other{GetObjectSymbol(object, /*ultimate=*/true)};
            other == &ultimate) {
          context_.Say(allocatorSource,
              "An allocator in a USES_ALLOCATORS clause cannot also appear in the %s clause on the same construct"_err_en_US,
              parser::omp::GetUpperName(id, version));
          break;
        }
      }
    }
  }

  if (memSpace) {
    // [5.2:182] The memspace-handle argument for the mem-space modifier must
    // be an identifier that matches one of the predefined memory space names.
    // [6.0:315] additionally gives omp_null_mem_space the meaning of
    // omp_default_mem_space, so it is accepted from 6.0 onwards.
    const parser::Expr &memSpaceExpr{memSpace->v.thing.thing.value()};
    parser::CharBlock memSpaceSource{OmpGetModifierSource(modifiers, memSpace)};
    const parser::Name *memSpaceName{
        parser::Unwrap<parser::Name>(memSpaceExpr)};
    bool ok{
        memSpaceName && IsUsesAllocatorsMemSpaceName(*memSpaceName, version)};
    if (!ok) {
      auto name{
          llvm::omp::getDescriptor(llvm::omp::Modifier::MemSpace).getName()};
      context_.Say(memSpaceSource,
          "The '%s' modifier must name a predefined memory space"_err_en_US,
          name);
    }
  }

  if (traits) {
    CheckUsesAllocatorsTraits(*traits,
        isLegacySyntax ? allocatorSource
                       : OmpGetModifierSource(modifiers, traits));
  }
}

void OmpStructureChecker::CheckUsesAllocatorsTraits(
    const parser::OmpTraitsArray &traits, parser::CharBlock source) {
  const parser::Expr &expr{traits.v.value()};
  parser::CharBlock traitsSource{source.empty() ? expr.source : source};
  const SomeExpr *value{GetExpr(context_, expr)};
  if (!value) {
    return;
  }

  const parser::Name *name{parser::Unwrap<parser::Name>(expr)};
  const Symbol *symbol{name ? name->symbol : nullptr};

  // [5.0:175], [5.1:203], and [5.2:182] require the traits array declaration
  // in the same scoping unit as the construct. [6.0:317] retains same-scope
  // only for C/C++; Fortran instead requires a rank-one named constant.
  if (!symbol) {
    context_.Say(traitsSource,
        "The traits array must be a named constant array"_err_en_US);
    return;
  }
  const Symbol &ultimate{symbol->GetUltimate()};
  if (context_.langOptions().getOpenMPVersion() < 60 &&
      &ultimate.owner() !=
          &GetScopingUnit(context_.FindScope(GetContext().directiveSource))) {
    context_.Say(traitsSource,
        "The traits array '%s' must be defined in the same scope as the construct"_err_en_US,
        name->ToString());
  }
  if (value->Rank() != 1) {
    context_.Say(traitsSource,
        "The traits array '%s' must be a rank-one array"_err_en_US,
        name->ToString());
  }
  if (!IsNamedConstant(ultimate) || !evaluate::IsConstantExpr(*value)) {
    context_.Say(traitsSource,
        "The traits array '%s' must be a constant array with constant values"_err_en_US,
        name->ToString());
  }
  const DeclTypeSpec *type{ultimate.GetType()};
  const DerivedTypeSpec *derived{type ? type->AsDerived() : nullptr};
  if (!derived || !IsIntrinsicOmpAlloctrait(*derived, context_)) {
    context_.Say(traitsSource,
        "The traits array '%s' must be of type OMP_ALLOCTRAIT"_err_en_US,
        name->ToString());
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::UsesAllocators &x) {
  // If the clause is not allowed, don't diagnose specific problems with it.
  if (!IsAllowedClause(llvm::omp::Clause::OMPC_uses_allocators)) {
    return;
  }

  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  const std::list<parser::OmpUsesAllocatorsClause::AllocatorSpec> &specs{x.v.v};

  // Classify by the syntax each specification was written in, which the parse
  // tree records.
  bool anyLegacyItem{false}, anyModifierItem{false};
  for (auto &spec : specs) {
    if (std::get<bool>(spec.t)) {
      anyLegacyItem = true;
    } else if (OmpGetModifiers(spec)) {
      anyModifierItem = true;
    }
  }
  // Only the deprecated grammar separates specifications with commas, so any
  // parseable list of them is that grammar. A comma list whose items use the
  // 5.2 modifier syntax is expressible in neither grammar; it is treated as an
  // approximation of the 6.0 multiple-specification form.
  bool isLegacyList{anyLegacyItem || (specs.size() > 1 && !anyModifierItem)};

  if (version >= 60 && isLegacyList) {
    // [6.0:B.2] "All features deprecated in versions 5.0, 5.1 and 5.2 were
    // removed", which includes the comma-separated list syntax deprecated by
    // [5.2:181].
    context_.Say(GetContext().clauseSource,
        "The comma-separated list syntax for the USES_ALLOCATORS clause was deprecated in OpenMP 5.2 and removed in OpenMP 6.0, use 'USES_ALLOCATORS([TRAITS(traits):] allocator)' instead"_err_en_US);
    return;
  }

  if (specs.size() > 1 && version >= 60) {
    // [6.0:315] permits more than one clause-argument-specification.
    context_.Say(GetContext().clauseSource,
        "Multiple allocator specifications in a USES_ALLOCATORS clause are not yet supported"_err_en_US);
    return;
  }

  if (specs.size() > 1 && anyModifierItem) {
    // [5.2:181] uses_allocators takes a single clause-argument-specification,
    // and only the deprecated list syntax may repeat it.
    context_.Say(GetContext().clauseSource,
        "The USES_ALLOCATORS clause accepts a single allocator specification in %s"_err_en_US,
        ThisVersion(version));
  } else if (version >= 52 && isLegacyList) {
    // [5.2:181] The comma-separated "allocator[(traits)]" list syntax has been
    // deprecated.
    context_.Say(GetContext().clauseSource,
        "The comma-separated list syntax for the USES_ALLOCATORS clause has been deprecated in OpenMP 5.2, use 'USES_ALLOCATORS([TRAITS(traits):] allocator)' instead"_port_en_US);
  }

  for (auto &spec : specs) {
    CheckUsesAllocatorsSpec(spec);
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::IsDevicePtr &x) {
  SymbolSourceMap currSymbols;
  GetSymbolsInObjectList(x.v, currSymbols);
  semantics::UnorderedSymbolSet listVars;
  for (auto [_, clause] : FindClauses(llvm::omp::Clause::OMPC_is_device_ptr)) {
    const auto &isDevicePtrClause{
        std::get<parser::OmpClause::IsDevicePtr>(clause->u)};
    const auto &isDevicePtrList{isDevicePtrClause.v};
    SymbolSourceMap currSymbols;
    GetSymbolsInObjectList(isDevicePtrList, currSymbols);
    for (auto &[symbol, source] : currSymbols) {
      if (!(IsBuiltinCPtr(*symbol))) {
        context_.Say(clause->source,
            "Variable '%s' in IS_DEVICE_PTR clause must be of type C_PTR"_err_en_US,
            source.ToString());
      } else if (!(IsDummy(*symbol))) {
        context_.Warn(common::UsageWarning::OpenMPUsage, clause->source,
            "Variable '%s' in IS_DEVICE_PTR clause must be a dummy argument. "
            "This semantic check is deprecated from OpenMP 5.2 and later."_warn_en_US,
            source.ToString());
      } else if (IsAllocatableOrPointer(*symbol) || IsValue(*symbol)) {
        context_.Warn(common::UsageWarning::OpenMPUsage, clause->source,
            "Variable '%s' in IS_DEVICE_PTR clause must be a dummy argument "
            "that does not have the ALLOCATABLE, POINTER or VALUE attribute. "
            "This semantic check is deprecated from OpenMP 5.2 and later."_warn_en_US,
            source.ToString());
      }
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::HasDeviceAddr &x) {
  SymbolSourceMap currSymbols;
  GetSymbolsInObjectList(x.v, currSymbols);
  semantics::UnorderedSymbolSet listVars;
  for (auto [_, clause] :
      FindClauses(llvm::omp::Clause::OMPC_has_device_addr)) {
    const auto &hasDeviceAddrClause{
        std::get<parser::OmpClause::HasDeviceAddr>(clause->u)};
    const auto &hasDeviceAddrList{hasDeviceAddrClause.v};
    std::list<parser::Name> hasDeviceAddrNameList;
    for (const auto &ompObject : hasDeviceAddrList.v) {
      if (const auto *name{parser::Unwrap<parser::Name>(ompObject)}) {
        if (name->symbol) {
          hasDeviceAddrNameList.push_back(*name);
        }
      }
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::From &x) {
  auto &modifiers{OmpGetModifiers(x.v)};
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  if (auto *iter{OmpGetUniqueModifier<parser::OmpIterator>(modifiers)}) {
    CheckIteratorModifier(*iter);
  }

  const auto &objList{*GetOmpObjectList(x)};
  // Ref: [4.5:109:19]
  // If a list item is an array section it must specify contiguous storage.
  if (version <= 45) {
    for (const parser::OmpObject &object : objList.v) {
      CheckIfContiguous(object);
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::To &x) {
  auto &modifiers{OmpGetModifiers(x.v)};
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  // The "to" clause is only allowed on "declare target" (pre-5.1), and
  // "target update". In the former case it can take an extended list item,
  // in the latter a variable (a locator).

  // The "declare target" construct (and the "to" clause on it) are already
  // handled (in the declare-target checkers), so just look at "to" in "target
  // update".
  if (GetContext().directive == llvm::omp::OMPD_declare_target) {
    return;
  }

  assert(GetContext().directive == llvm::omp::OMPD_target_update);
  if (auto *iter{OmpGetUniqueModifier<parser::OmpIterator>(modifiers)}) {
    CheckIteratorModifier(*iter);
  }

  const auto &objList{*GetOmpObjectList(x)};
  // Ref: [4.5:109:19]
  // If a list item is an array section it must specify contiguous storage.
  if (version <= 45) {
    for (const parser::OmpObject &object : objList.v) {
      CheckIfContiguous(object);
    }
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::OmpxBare &x) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  // The OMPX_BARE clause is allowed in both TARGET and TEAMS for the
  // purposes of construct decomposition. In source code it's only allowed
  // on TARGET TEAMS.
  if (GetContext().directive != llvm::omp::Directive::OMPD_target_teams) {
    context_.Say(GetContext().clauseSource,
        "%s clause is only allowed on combined TARGET TEAMS"_err_en_US,
        parser::omp::GetUpperName(llvm::omp::OMPC_ompx_bare, version));
  }
}

llvm::StringRef OmpStructureChecker::getClauseName(llvm::omp::Clause clause) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  return llvm::omp::getOpenMPClauseName(clause, version);
}

llvm::StringRef OmpStructureChecker::getDirectiveName(
    llvm::omp::Directive directive) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  return llvm::omp::getOpenMPDirectiveName(directive, version);
}

void OmpStructureChecker::CheckDependList(const parser::DataRef &d) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  common::visit(
      common::visitors{
          [&](const common::Indirection<parser::ArrayElement> &elem) {
            // Check if the base element is valid on Depend Clause
            CheckDependList(elem.value().Base());
          },
          [&](const common::Indirection<parser::StructureComponent> &comp) {
            CheckDependList(comp.value().Base());
          },
          [&](const common::Indirection<parser::CoindexedNamedObject> &) {
            // Earlier versions are diagnosed by CheckArgumentObjectKind.
            if (version >= 61) {
              context_.Say(GetContext().clauseSource,
                  "A coindexed object is not allowed as a list item on %s clause"_err_en_US,
                  parser::omp::GetUpperName(
                      llvm::omp::Clause::OMPC_depend, version));
            }
          },
          [&](const parser::Name &) {},
      },
      d.u);
}

// Check final array sections in REDUCTION, DEPEND, and AFFINITY clauses.
void OmpStructureChecker::CheckArraySection(
    const parser::ArrayElement &arrayElement, const parser::Name &name,
    const llvm::omp::Clause clause) {
  if (!name.symbol) {
    return;
  }
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  // Sometimes substring operations are incorrectly parsed as array accesses.
  // Detect this by looking for array accesses on character variables which are
  // not arrays.
  bool isSubstring{false};
  // Cannot analyze a base of an assumed-size array on its own. If we know
  // this is an array (assumed-size or not) we can ignore it, since we're
  // looking for strings.
  if (!IsAssumedSizeArray(*name.symbol)) {
    evaluate::ExpressionAnalyzer ea{context_};
    if (MaybeExpr expr = ea.Analyze(arrayElement.Base())) {
      // Use the final symbol's rank, as in CheckArraySectionStrides. A scalar
      // character component can have an array-valued parent, making the rank
      // of the base expression nonzero.
      if (name.symbol->Rank() == 0) {
        if (std::optional<evaluate::DynamicType> type = expr->GetType()) {
          if (type->category() == evaluate::TypeCategory::Character) {
            isSubstring = true;
            if (version >= 52 &&
                (clause == llvm::omp::Clause::OMPC_depend ||
                    clause == llvm::omp::Clause::OMPC_affinity)) {
              // Preserve the existing substring extensions in DEPEND and
              // AFFINITY, despite the OpenMP 5.2 list-item restriction.
              context_.Say(GetContext().clauseSource,
                  "The use of substrings in OpenMP argument lists has been disallowed since OpenMP 5.2."_port_en_US);
            }
          } else if (expr->Rank() == 0) {
            llvm_unreachable(
                "Array indexing on a variable that isn't an array");
          }
        }
      }
    }
  }
  // AFFINITY and DEPEND reject explicit strides in CheckArraySectionStrides.
  // TODO: Extend that check to REDUCTION and other applicable clauses.
  bool checkPositiveStride{isSubstring ||
      (clause != llvm::omp::Clause::OMPC_affinity &&
          clause != llvm::omp::Clause::OMPC_depend)};
  if (!arrayElement.Subscripts().empty()) {
    std::optional<evaluate::NamedEntity> base;
    for (const auto &[dimension, subscript] :
        llvm::enumerate(arrayElement.Subscripts())) {
      if (const auto *triplet{
              std::get_if<parser::SubscriptTriplet>(&subscript.u)}) {
        const auto &lower{std::get<0>(triplet->t)};
        const auto &upper{std::get<1>(triplet->t)};
        std::optional<int64_t> strideVal{std::nullopt};
        if (const auto &strideExpr = std::get<2>(triplet->t)) {
          if (isSubstring) {
            context_.Say(GetContext().clauseSource,
                "Cannot specify a step for a substring"_err_en_US);
            break;
          }
          // DEPEND and AFFINITY already diagnose explicit strides. Avoid
          // additional zero-size diagnostics for these invalid sections.
          if (!checkPositiveStride) {
            continue;
          }
          // OpenMP 6.0 Section 5.2.5: Array Sections
          // Restrictions: if a stride expression is specified it must be
          // positive. A stride of 0 doesn't make sense.
          strideVal = GetIntValue(strideExpr);
          if (lower && upper && strideVal && *strideVal < 1 &&
              checkPositiveStride) {
            context_.Say(GetContext().clauseSource,
                "'%s' in %s clause must have a positive stride"_err_en_US,
                name.ToString(), parser::omp::GetUpperName(clause, version));
            // Avoid additional zero-size diagnostics for an invalid stride.
            continue;
          }
        }
        std::optional<int64_t> lval{lower ? GetIntValue(lower) : std::nullopt};
        std::optional<int64_t> uval{upper ? GetIntValue(upper) : std::nullopt};
        if (!lower || !upper) {
          // Omitted section bounds use the declared bounds, which differ from
          // LBOUND/UBOUND inquiry results for a zero-extent dimension.
          if (!base) {
            if (const auto *baseName{
                    std::get_if<parser::Name>(&arrayElement.Base().u)}) {
              base = evaluate::NamedEntity{*baseName->symbol};
            } else if (MaybeExpr expr{
                           AnalyzeExpr(context_, arrayElement.Base())}) {
              base = evaluate::ExtractNamedEntity(*expr);
            }
          }
          if (base &&
              dimension < static_cast<decltype(dimension)>(base->Rank())) {
            if (!lower) {
              lval = evaluate::ToInt64(evaluate::GetRawLowerBound(
                  context_.foldingContext(), *base, dimension));
            }
            if (!upper) {
              if (auto bound{evaluate::GetRawUpperBound(
                      context_.foldingContext(), *base, dimension)}) {
                uval = evaluate::ToInt64(*bound);
              }
            }
          }
        }
        if (lval && uval) {
          if ((strideVal && *strideVal < 0) ? *uval > *lval : *uval < *lval) {
            context_.Say(GetContext().clauseSource,
                "'%s' in %s clause"
                " is a zero size array section"_err_en_US,
                name.ToString(), parser::omp::GetUpperName(clause, version));
            break;
          }
        }
        // Preserve the DEPEND check for an empty base when an omitted bound
        // cannot be resolved, including a different zero-extent dimension.
        if ((!lower || !upper) && clause == llvm::omp::Clause::OMPC_depend) {
          if (auto extents{
                  evaluate::AsConstantExtents(context_.foldingContext(),
                      evaluate::GetShape(
                          context_.foldingContext(), *name.symbol))}) {
            if (llvm::is_contained(*extents, 0)) {
              context_.Say(GetContext().clauseSource,
                  "'%s' in %s clause"
                  " is a zero size array section"_err_en_US,
                  name.ToString(), parser::omp::GetUpperName(clause, version));
              break;
            }
          }
        }
      } else if (std::get_if<parser::IntExpr>(&subscript.u)) {
        // base(n) is valid as an array index but not as a substring operation
        if (isSubstring) {
          context_.Say(GetContext().clauseSource,
              "Substrings must be in the form parent-string(lb:ub)"_err_en_US);
        }
      }
    }
  }
}

// OpenMP 5.2 3.2.5 forbids explicit strides unless the clause permits them.
// Check only the locator's base chain, not sections in subscript expressions.
void OmpStructureChecker::CheckArraySectionStrides(
    const parser::DataRef &dataRef, llvm::omp::Clause clause) {
  common::visit(
      common::visitors{
          [](const parser::Name &) {},
          [&](const common::Indirection<parser::StructureComponent> &x) {
            CheckArraySectionStrides(x.value().Base(), clause);
          },
          [&](const common::Indirection<parser::ArrayElement> &x) {
            const auto &arrayElement{x.value()};
            const auto &name{GetLastName(arrayElement.Base())};
            // Scalar character substrings can be parsed as ArrayElement.
            if (name.symbol && name.symbol->Rank() > 0 &&
                llvm::any_of(arrayElement.Subscripts(), [](const auto &s) {
                  const auto *triplet{
                      std::get_if<parser::SubscriptTriplet>(&s.u)};
                  return triplet && std::get<2>(triplet->t).has_value();
                })) {
              context_.Say(GetContext().clauseSource,
                  "'%s' in %s clause must not specify a stride"_err_en_US,
                  name.ToString(),
                  parser::omp::GetUpperName(
                      clause, context_.langOptions().getOpenMPVersion()));
            }
            CheckArraySectionStrides(arrayElement.Base(), clause);
          },
          [&](const common::Indirection<parser::CoindexedNamedObject> &x) {
            CheckArraySectionStrides(
                std::get<parser::DataRef>(x.value().t), clause);
          },
      },
      dataRef.u);
}

void OmpStructureChecker::CheckLastPartRefForArraySection(
    const parser::Designator &designator, llvm::omp::Clause clauseId) {
  if (!designator.EndsInBareName()) {
    return;
  }
  if (MaybeExpr expr{AnalyzeExpr(context_, designator)}) {
    if (evaluate::IsArraySection(*expr)) {
      context_.Say(designator.source,
          "If a list item is an array section, the last part-ref of the list item must have a section subscript list in %s clause"_err_en_US,
          parser::ToUpperCaseLetters(getClauseName(clauseId).str()));
    }
  }
}

void OmpStructureChecker::CheckIntentInPointer(
    SymbolSourceMap &symbols, llvm::omp::Clause clauseId) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  for (auto &[symbol, source] : symbols) {
    if (IsPointer(*symbol) && IsIntentIn(*symbol)) {
      context_.Say(source,
          "Pointer '%s' with the INTENT(IN) attribute may not appear in a %s clause"_err_en_US,
          symbol->name(), parser::omp::GetUpperName(clauseId, version));
    }
  }
}

void OmpStructureChecker::CheckProcedurePointer(
    SymbolSourceMap &symbols, llvm::omp::Clause clause) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  for (const auto &[symbol, source] : symbols) {
    if (IsProcedurePointer(*symbol)) {
      context_.Say(source,
          "Procedure pointer '%s' may not appear in a %s clause"_err_en_US,
          symbol->name(), parser::omp::GetUpperName(clause, version));
    }
  }
}

void OmpStructureChecker::CheckCrayPointee(
    const parser::OmpObjectList &objectList, llvm::StringRef clause,
    bool suggestToUseCrayPointer) {
  SymbolSourceMap symbols;
  GetSymbolsInObjectList(objectList, symbols);
  for (auto it{symbols.begin()}; it != symbols.end(); ++it) {
    const auto *symbol{it->first};
    const auto source{it->second};
    if (symbol->test(Symbol::Flag::CrayPointee)) {
      std::string suggestionMsg = "";
      if (suggestToUseCrayPointer)
        suggestionMsg = ", use Cray Pointer '" +
            semantics::GetCrayPointer(*symbol).name().ToString() + "' instead";
      context_.Say(source,
          "Cray Pointee '%s' may not appear in %s clause%s"_err_en_US,
          symbol->name(), clause, suggestionMsg);
    }
  }
}

void OmpStructureChecker::GetSymbolsInObjectList(
    const parser::OmpObjectList &objectList, SymbolSourceMap &symbols) {
  for (const auto &ompObject : objectList.v) {
    if (const auto *name{parser::Unwrap<parser::Name>(ompObject)}) {
      if (const auto *symbol{name->symbol}) {
        if (const auto *commonBlockDetails{
                symbol->detailsIf<CommonBlockDetails>()}) {
          for (const auto &object : commonBlockDetails->objects()) {
            symbols.emplace(&object->GetUltimate(), name->source);
          }
        } else {
          symbols.emplace(&symbol->GetUltimate(), name->source);
        }
      }
    }
  }
}

void OmpStructureChecker::CheckDefinableObjects(
    SymbolSourceMap &symbols, const llvm::omp::Clause clause) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  for (auto &[symbol, source] : symbols) {
    if (!IsVariableListItem(*symbol)) {
      continue;
    }
    if (auto msg{WhyNotDefinable(source, context_.FindScope(source),
            DefinabilityFlags{}, *symbol)}) {
      context_
          .Say(source,
              "Variable '%s' on the %s clause is not definable"_err_en_US,
              symbol->name(), parser::omp::GetUpperName(clause, version))
          .Attach(std::move(msg->set_severity(parser::Severity::Because)));
    }
  }
}

void OmpStructureChecker::CheckPrivateSymbolsInOuterCxt(
    SymbolSourceMap &currSymbols, DirectivesClauseTriple &dirClauseTriple,
    const llvm::omp::Clause currClause) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  SymbolSourceMap enclosingSymbols;
  auto range{dirClauseTriple.equal_range(GetContext().directive)};
  for (auto dirIter{range.first}; dirIter != range.second; ++dirIter) {
    auto enclosingDir{dirIter->second.first};
    auto enclosingClauseSet{dirIter->second.second};
    if (auto *enclosingContext{GetEnclosingContextWithDir(enclosingDir)}) {
      for (auto it{enclosingContext->clauseInfo.begin()};
          it != enclosingContext->clauseInfo.end(); ++it) {
        if (enclosingClauseSet.test(it->first)) {
          if (const auto *ompObjectList{GetOmpObjectList(*it->second)}) {
            GetSymbolsInObjectList(*ompObjectList, enclosingSymbols);
          }
        }
      }

      // Check if the symbols in current context are private in outer context
      for (auto &[symbol, source] : currSymbols) {
        if (enclosingSymbols.find(symbol) != enclosingSymbols.end()) {
          context_.Say(source,
              "%s variable '%s' is PRIVATE in outer context"_err_en_US,
              parser::omp::GetUpperName(currClause, version), symbol->name());
        }
      }
    }
  }
}

bool OmpStructureChecker::CheckTargetBlockOnlyTeams(
    const parser::Block &block) {
  bool nestedTeams{false};

  if (!block.empty()) {
    auto it{block.begin()};
    if (const auto *ompConstruct{
            parser::Unwrap<parser::OpenMPConstruct>(*it)}) {
      if (const auto *ompBlockConstruct{
              std::get_if<parser::OmpBlockConstruct>(&ompConstruct->u)}) {
        llvm::omp::Directive dirId{ompBlockConstruct->BeginDir().DirId()};
        if (dirId == llvm::omp::Directive::OMPD_teams) {
          nestedTeams = true;
        }
      } else if (const auto *ompLoopConstruct{
                     std::get_if<parser::OpenMPLoopConstruct>(
                         &ompConstruct->u)}) {
        llvm::omp::Directive dirId{ompLoopConstruct->BeginDir().DirId()};
        if (llvm::omp::topTeamsSet.test(dirId)) {
          nestedTeams = true;
        }
      }
    }

    if (nestedTeams && ++it == block.end()) {
      return true;
    }
  }

  return false;
}

void OmpStructureChecker::CheckWorkshareBlockStmts(
    const parser::Block &block, parser::CharBlock source) {
  OmpWorkshareBlockChecker ompWorkshareBlockChecker{context_, source};

  for (auto it{block.begin()}; it != block.end(); ++it) {
    if (parser::Unwrap<parser::AssignmentStmt>(*it) ||
        parser::Unwrap<parser::ForallStmt>(*it) ||
        parser::Unwrap<parser::ForallConstruct>(*it) ||
        parser::Unwrap<parser::WhereStmt>(*it) ||
        parser::Unwrap<parser::WhereConstruct>(*it)) {
      parser::Walk(*it, ompWorkshareBlockChecker);
    } else if (const auto *blockConstruct{
                   parser::Unwrap<parser::BlockConstruct>(*it)}) {
      // Fortran BLOCK construct is a transparent scoping wrapper.
      // Recursively check the statements inside it.
      const auto &nestedBlock{std::get<parser::Block>(blockConstruct->t)};
      CheckWorkshareBlockStmts(nestedBlock, source);
    } else if (const auto *ompConstruct{
                   parser::Unwrap<parser::OpenMPConstruct>(*it)}) {
      if (const auto *ompAtomicConstruct{
              std::get_if<parser::OpenMPAtomicConstruct>(&ompConstruct->u)}) {
        // Check if assignment statements in the enclosing OpenMP Atomic
        // construct are allowed in the Workshare construct
        parser::Walk(*ompAtomicConstruct, ompWorkshareBlockChecker);
      } else if (const auto *ompCriticalConstruct{
                     std::get_if<parser::OpenMPCriticalConstruct>(
                         &ompConstruct->u)}) {
        // All the restrictions on the Workshare construct apply to the
        // statements in the enclosing critical constructs
        const auto &criticalBlock{
            std::get<parser::Block>(ompCriticalConstruct->t)};
        CheckWorkshareBlockStmts(criticalBlock, source);
      } else {
        // Check if OpenMP constructs enclosed in the Workshare construct are
        // 'Parallel' constructs
        auto currentDir{llvm::omp::Directive::OMPD_unknown};
        if (const auto *ompBlockConstruct{
                std::get_if<parser::OmpBlockConstruct>(&ompConstruct->u)}) {
          currentDir = ompBlockConstruct->BeginDir().DirId();
        } else if (const auto *ompLoopConstruct{
                       std::get_if<parser::OpenMPLoopConstruct>(
                           &ompConstruct->u)}) {
          currentDir = ompLoopConstruct->BeginDir().DirId();
        } else if (const auto *ompSectionsConstruct{
                       std::get_if<parser::OpenMPSectionsConstruct>(
                           &ompConstruct->u)}) {
          currentDir = ompSectionsConstruct->BeginDir().DirId();
        }

        if (!llvm::omp::topParallelSet.test(currentDir)) {
          context_.Say(source,
              "OpenMP constructs enclosed in WORKSHARE construct may consist "
              "of ATOMIC, CRITICAL or PARALLEL constructs only"_err_en_US);
        }
      }
    } else {
      context_.Say(source,
          "The structured block in a WORKSHARE construct may consist of only "
          "SCALAR or ARRAY assignments, FORALL or WHERE statements, "
          "FORALL, WHERE, ATOMIC, CRITICAL or PARALLEL constructs"_err_en_US);
    }
  }
}

void OmpStructureChecker::CheckWorkdistributeBlockStmts(
    const parser::Block &block, parser::CharBlock source) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  llvm::omp::Version since(60);
  if (version < since) {
    context_.Say(source,
        "WORKDISTRIBUTE construct is not allowed in %s, %s"_err_en_US,
        ThisVersion(version), TryVersion(since));
  }

  OmpWorkdistributeBlockChecker ompWorkdistributeBlockChecker{context_, source};

  for (auto it{block.begin()}; it != block.end(); ++it) {
    if (parser::Unwrap<parser::AssignmentStmt>(*it)) {
      parser::Walk(*it, ompWorkdistributeBlockChecker);
    } else {
      context_.Say(source,
          "The structured block in a WORKDISTRIBUTE construct may consist of only SCALAR or ARRAY assignments"_err_en_US);
    }
  }
}

void OmpStructureChecker::CheckIfContiguous(const parser::OmpObject &object) {
  if (IsCoindexedObject(object)) {
    return; // The list item is invalid regardless of contiguity. Return early
            // to avoid a crash whilst determining contiguity.
  }
  if (!IsContiguous(context_, object).value_or(true)) { // known discontiguous
    const parser::Name *name{GetObjectName(object)};
    assert(name && "Expecting name component");
    context_.Say(name->source,
        "Reference to '%s' must be a contiguous object"_err_en_US,
        name->ToString());
  }
}

namespace {
struct NameHelper {
  template <typename T>
  static const parser::Name *Visit(const common::Indirection<T> &x) {
    return Visit(x.value());
  }
  static const parser::Name *Visit(const parser::Substring &x) {
    return Visit(std::get<parser::DataRef>(x.t));
  }
  static const parser::Name *Visit(const parser::ArrayElement &x) {
    return Visit(x.Base());
  }
  static const parser::Name *Visit(const parser::StructureComponent &x) {
    return &x.Component();
  }
  static const parser::Name *Visit(const parser::Designator &x) {
    return common::visit([](auto &&s) { return Visit(s); }, x.u);
  }
  static const parser::Name *Visit(const parser::DataRef &x) {
    return common::visit([](auto &&s) { return Visit(s); }, x.u);
  }
  static const parser::Name *Visit(const parser::OmpObject &x) {
    return common::visit([](auto &&s) { return Visit(s); }, x.u);
  }
  template <typename T> static const parser::Name *Visit(T &&) {
    return nullptr;
  }
  static const parser::Name *Visit(const parser::Name &x) { return &x; }
};
} // namespace

const parser::Name *OmpStructureChecker::GetObjectName(
    const parser::OmpObject &object) {
  return NameHelper::Visit(object);
}

void OmpStructureChecker::Enter(
    const parser::OmpClause::AtomicDefaultMemOrder &x) {
  CheckAllowedRequiresClause(llvm::omp::Clause::OMPC_atomic_default_mem_order);
}

void OmpStructureChecker::Enter(const parser::OmpClause::DeviceSafesync &x) {
  CheckAllowedRequiresClause(llvm::omp::Clause::OMPC_device_safesync);
}

void OmpStructureChecker::Enter(
    const parser::OmpClause::NoParallelism &clause) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  llvm::omp::Version v60{60};
  if (clause.v && version < v60) {
    context_.Say(GetContext().clauseSource,
        "An argument to %s is an %s feature, %s"_warn_en_US,
        parser::omp::GetUpperName(
            llvm::omp::Clause::OMPC_no_parallelism, version),
        ThisVersion(v60), TryVersion(v60));
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::DynamicAllocators &x) {
  CheckAllowedRequiresClause(llvm::omp::Clause::OMPC_dynamic_allocators);
}

void OmpStructureChecker::Enter(const parser::OmpClause::NoOpenmp &clause) {
  if (clause.v &&
      GetContext().directive == llvm::omp::Directive::OMPD_assumes) {
    context_.Say(GetContext().clauseSource,
        "NO_OPENMP clause with an argument on ASSUMES directive"_todo_en_US);
    return;
  }
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  llvm::omp::Version since{60};
  if (clause.v && version < since) {
    context_.Say(GetContext().clauseSource,
        "An argument to %s is an %s feature, %s"_warn_en_US,
        parser::omp::GetUpperName(llvm::omp::Clause::OMPC_no_openmp, version),
        ThisVersion(since), TryVersion(since));
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::ReverseOffload &x) {
  CheckAllowedRequiresClause(llvm::omp::Clause::OMPC_reverse_offload);
  if (IsAllowedClause(llvm::omp::Clause::OMPC_reverse_offload)) {
    llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
    context_.Say(GetContext().clauseSource,
        "%s clause is not supported and will be ignored"_warn_en_US,
        GetUpperName(llvm::omp::Clause::OMPC_reverse_offload, version));
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::UnifiedAddress &x) {
  CheckAllowedRequiresClause(llvm::omp::Clause::OMPC_unified_address);
}

void OmpStructureChecker::Enter(
    const parser::OmpClause::UnifiedSharedMemory &x) {
  CheckAllowedRequiresClause(llvm::omp::Clause::OMPC_unified_shared_memory);
}

void OmpStructureChecker::Enter(const parser::OmpClause::SelfMaps &x) {
  CheckAllowedRequiresClause(llvm::omp::Clause::OMPC_self_maps);
}

void OmpStructureChecker::CheckDimsModifier(parser::CharBlock source,
    size_t numValues, const parser::OmpDimsModifier &x) {
  auto &desc{llvm::omp::getDescriptor(llvm::omp::Modifier::DimsModifier)};
  std::string name{desc.getName().str()};

  if (auto dimsVal{GetIntValue(x.v)}) {
    if (*dimsVal > 0) {
      if (static_cast<size_t>(*dimsVal) < numValues) {
        context_.Say(source,
            "The %s specifies %d dimensions but %zu values were provided"_err_en_US,
            name, *dimsVal, numValues);
      }
    } else {
      context_.Say(
          source, "The argument to the %s should be positive"_err_en_US, name);
    }
  }
  // The non-constant expression case is diagnosed elsewhere.
}

void OmpStructureChecker::Enter(const parser::OmpClause::NumTeams &x) {
  constexpr auto clauseId{llvm::omp::Clause::OMPC_num_teams};
  auto &values{std::get<std::list<parser::ScalarIntExpr>>(x.v.t)};

  auto &modifiers{OmpGetModifiers(x.v)};
  if (auto *dims{OmpGetUniqueModifier<parser::OmpDimsModifier>(modifiers)}) {
    CheckDimsModifier(
        OmpGetModifierSource(modifiers, dims), values.size(), *dims);
  }

  for (auto &val : values) {
    RequiresPositiveParameter(clauseId, val);
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::NumThreads &x) {
  constexpr auto clauseId{llvm::omp::Clause::OMPC_num_threads};
  auto &values{std::get<std::list<parser::ScalarIntExpr>>(x.v.t)};

  auto &modifiers{OmpGetModifiers(x.v)};
  if (auto *dims{OmpGetUniqueModifier<parser::OmpDimsModifier>(modifiers)}) {
    CheckDimsModifier(
        OmpGetModifierSource(modifiers, dims), values.size(), *dims);
  }

  for (auto &val : values) {
    RequiresPositiveParameter(clauseId, val);
  }
}

void OmpStructureChecker::Enter(const parser::OmpClause::ThreadLimit &x) {
  constexpr auto clauseId{llvm::omp::Clause::OMPC_thread_limit};
  auto &values{std::get<std::list<parser::ScalarIntExpr>>(x.v.t)};

  auto &modifiers{OmpGetModifiers(x.v)};
  if (auto *dims{OmpGetUniqueModifier<parser::OmpDimsModifier>(modifiers)}) {
    CheckDimsModifier(
        OmpGetModifierSource(modifiers, dims), values.size(), *dims);
  }

  for (auto &val : values) {
    RequiresPositiveParameter(clauseId, val);
  }
}

void OmpStructureChecker::Enter(const parser::OpenMPInteropConstruct &x) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  bool isDependClauseOccurred{false};
  bool hasInitClause{false};
  int targetCount{0}, targetSyncCount{0};
  std::set<std::string> interopVarNames;
  // An interop-var must be a scalar variable of integer type. Reject
  // non-scalar designators (whole arrays, array sections) and non-integer
  // designators; array elements and scalar derived-type components are valid.
  auto checkInteropVar = [&](const parser::OmpObject &object,
                             parser::CharBlock source, bool requireDefinable) {
    // Type-parameter inquiries (e.g. x%kind) are diagnosed separately by
    // CheckTypeParamInquiry, so don't also flag them here.
    if (const Symbol *sym{GetObjectSymbol(object)};
        sym && IsTypeParamInquiry(*sym)) {
      return;
    }
    const parser::Designator *designator{GetDesignatorFromObj(object)};
    if (!designator) {
      // A non-designator OmpObject -- a function reference, a reserved locator
      // such as omp_all_memory, or a common-block name -- is not a variable and
      // cannot be an interop-var. Reject it here; otherwise it silently
      // bypasses validation.
      context_.Say(source,
          "The interop variable in an INTEROP construct must be a variable"_err_en_US);
      return;
    }
    // Analyze the designator only to inspect its rank and type. Permit a
    // whole assumed-size array so the analyzer does not add its own "may not
    // appear here" error on top of the interop-specific diagnostic below,
    // keeping a single clean message for any non-scalar interop-var. This
    // mirrors other OMP-object checks here.
    evaluate::ExpressionAnalyzer ea{context_};
    auto restore{ea.AllowWholeAssumedSizeArray(true)};
    MaybeExpr expr{ea.Analyze(*designator)};
    if (!expr) {
      return;
    }
    if (expr->Rank() != 0) {
      context_.Say(source,
          "The interop variable in an INTEROP construct must be a scalar variable"_err_en_US);
      return;
    }
    // The interop-var must be a scalar integer of omp_interop_kind
    // (c_intptr_t): the runtime uses its storage as a pointer-sized handle.
    std::optional<evaluate::DynamicType> type{expr->GetType()};
    int interopKind{static_cast<int>(
        context_.targetCharacteristics().integerKindForPointer())};
    if (!type || type->category() != evaluate::TypeCategory::Integer ||
        type->kind() != interopKind) {
      context_.Say(source,
          "The interop variable in an INTEROP construct must be a scalar integer variable of kind omp_interop_kind"_err_en_US);
      return;
    }
    // An interop-var must be a variable (never a constant). For init and
    // destroy the runtime stores the handle through the interop-var, so it
    // must additionally be definable (not an INTENT(IN) dummy, PROTECTED,
    // etc.). A use clause only reads the handle, so a non-definable variable
    // (e.g. an INTENT(IN) dummy holding an initialized handle) is acceptable.
    if (requireDefinable) {
      if (auto msg{WhyNotDefinable(source, context_.FindScope(source),
              DefinabilityFlags{}, *expr)}) {
        context_
            .Say(source,
                "The interop variable in an INTEROP construct must be a definable variable"_err_en_US)
            .Attach(std::move(msg->set_severity(parser::Severity::Because)));
      }
    } else if (!evaluate::IsVariable(*expr)) {
      context_.Say(source,
          "The interop variable in an INTEROP construct must be a variable"_err_en_US);
    }
    // Each interop-var may appear in at most one action-clause. Compare the
    // full designator in canonical form so distinct array elements or
    // structure components (e.g. arr(1) vs arr(2)) are allowed, while a
    // repeated designator is flagged as a duplicate.
    if (!interopVarNames.insert(expr->AsFortran()).second) {
      context_.Say(source,
          "Each interop-var may be specified for at most one action-clause of each INTEROP construct."_err_en_US);
    }
  };
  const auto &clauseList{std::get<std::optional<parser::OmpClauseList>>(x.v.t)};
  for (const auto &clause : clauseList->v) {
    common::visit(
        common::visitors{
            [&](const parser::OmpClause::Init &initClause) {
              hasInitClause = true;
              auto &modifiers{OmpGetModifiers(initClause.v)};
              auto &&interopTypeModifier{
                  OmpGetRepeatableModifier<parser::OmpInteropType>(modifiers)};
              for (const auto &it : interopTypeModifier) {
                if (it->v == parser::OmpInteropType::Value::Targetsync) {
                  ++targetSyncCount;
                } else {
                  ++targetCount;
                }
              }
              if (auto *depInfo{
                      OmpGetUniqueModifier<parser::OmpDepinfoModifier>(
                          modifiers)}) {
                auto &desc{llvm::omp::getDescriptor(
                    llvm::omp::Modifier::DepinfoModifier)};
                context_.Say(OmpGetModifierSource(modifiers, depInfo),
                    "The '%s' is not allowed on INTEROP construct"_err_en_US,
                    desc.getName());
              }
              // A prefer_type foreign-runtime-identifier must be a
              // constant expression of integer OpenMP type or a base
              // language string literal. This is enforced for the flat form
              // (prefer_type(fr-id, ...)); the OpenMP 6.0
              // brace form (prefer_type({fr(...), attr(...)}, ...)) is not
              // yet supported in lowering and is diagnosed there, so its
              // operands are not validated here.
              if (auto *preferType{
                      OmpGetUniqueModifier<parser::OmpPreferType>(modifiers)}) {
                for (const auto &prefSpec : preferType->v) {
                  const auto *fri{
                      std::get_if<parser::OmpPreferenceSpecification::
                              ForeignRuntimeIdentifier>(&prefSpec.u)};
                  if (!fri) {
                    continue;
                  }
                  if (const auto *expr{GetExpr(context_, fri->value())}) {
                    std::optional<evaluate::DynamicType> type{expr->GetType()};
                    bool isIntOrChar{type &&
                        (type->category() == evaluate::TypeCategory::Integer ||
                            type->category() ==
                                evaluate::TypeCategory::Character)};
                    if (!evaluate::IsConstantExpr(*expr) || !isIntOrChar) {
                      context_.Say(fri->value().source,
                          "The foreign-runtime-identifier in a `prefer_type` modifier must be a constant expression of integer OpenMP type or a base language string literal"_err_en_US);
                    }
                  }
                }
                // The brace form is new in OpenMP 6.0.
                auto isBraced =
                    [](const parser::OmpPreferenceSpecification &prefSpec) {
                      return std::holds_alternative<
                          std::list<parser::OmpPreferenceSelector>>(prefSpec.u);
                    };
                llvm::omp::Version v60{60};
                if (version < v60 && llvm::any_of(preferType->v, isBraced)) {
                  auto &desc =
                      llvm::omp::getDescriptor(llvm::omp::Modifier::PreferType);
                  context_.Warn(common::UsageWarning::OpenMPFuture,
                      OmpGetModifierSource(modifiers, preferType),
                      "A preference-selector in the '%s' modifier is an %s feature, %s"_warn_en_US,
                      desc.getName(), ThisVersion(v60), TryVersion(v60));
                }
              }
              const auto *interopVar{parser::Unwrap<parser::OmpObject>(
                  std::get<parser::OmpObject>(initClause.v.t))};
              CheckTypeParamInquiry(
                  clause.source, *interopVar, llvm::omp::Clause::OMPC_init);
              if (interopVar) {
                checkInteropVar(*interopVar, clause.source,
                    /*requireDefinable=*/true);
              }
            },
            [&](const parser::OmpClause::Depend &dependClause) {
              isDependClauseOccurred = true;
            },
            [&](const parser::OmpClause::Destroy &destroyClause) {
              if (!destroyClause.v) {
                context_.Say(GetContext().directiveSource,
                    "The DESTROY clause on an INTEROP construct must specify an interop variable"_err_en_US);
                return;
              }
              const auto *interopVar{
                  parser::Unwrap<parser::OmpObject>(destroyClause.v)};
              if (interopVar) {
                checkInteropVar(*interopVar, clause.source,
                    /*requireDefinable=*/true);
              }
            },
            [&](const parser::OmpClause::Use &useClause) {
              const auto *interopVar{
                  parser::Unwrap<parser::OmpObject>(useClause.v)};
              CheckTypeParamInquiry(
                  clause.source, *interopVar, llvm::omp::Clause::OMPC_use);
              if (interopVar) {
                checkInteropVar(*interopVar, clause.source,
                    /*requireDefinable=*/false);
              }
            },
            [&](const auto &) {},
        },
        clause.u);
  }
  if (targetCount > 1 || targetSyncCount > 1) {
    context_.Say(GetContext().directiveSource,
        "Each interop-type may be specified at most once."_err_en_US);
  }
  // Only enforce the depend/targetsync constraint when an init clause is
  // present on this directive. For use/destroy-only directives, the interop
  // object's type was established at its init site, which may be in a
  // different statement — we cannot verify it statically here.
  if (isDependClauseOccurred && hasInitClause && !targetSyncCount) {
    context_.Say(GetContext().directiveSource,
        "A DEPEND clause can only appear on the directive if the interop-type includes TARGETSYNC"_err_en_US);
  }
}

void OmpStructureChecker::CheckAllowedRequiresClause(llvm::omp::Clause clause) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  if (clause != llvm::omp::Clause::OMPC_atomic_default_mem_order) {
    // Check that it does not appear after a device construct
    if (deviceConstructFound_) {
      context_.Say(GetContext().clauseSource,
          "REQUIRES directive with '%s' clause found lexically after device construct"_err_en_US,
          parser::omp::GetUpperName(clause, version));
    }
  }
}

void OmpStructureChecker::Enter(const parser::OpenMPMisplacedEndDirective &x) {
  context_.Say(x.DirName().source, "Misplaced OpenMP end-directive"_err_en_US);
  PushContextAndClauseSets(
      x.DirName().source, llvm::omp::Directive::OMPD_unknown);
}

void OmpStructureChecker::Leave(const parser::OpenMPMisplacedEndDirective &x) {
  assert(GetContext().directive == llvm::omp::Directive::OMPD_unknown &&
      "Context mismatch");
  dirContext_.pop_back();
}

void OmpStructureChecker::Enter(const parser::OpenMPInvalidDirective &x) {
  if (x.isExtensionSentinel) {
    // A directive following an implementation-defined extension sentinel
    // (!$omx / !$ompx, OpenMP 5.2 section 3.1) that is not recognized is
    // ignored with a warning, so that programs using vendor extensions remain
    // portable to implementations that do not support them.  Use Say() rather
    // than Warn() here because the latter resolves the enclosing scope of the
    // source location, which may not exist for a directive that appears before
    // the first statement of an otherwise empty program unit.
    if (context_.ShouldWarn(common::UsageWarning::IgnoredDirective)) {
      context_
          .Say(x.source,
              "Unrecognized OpenMP extension directive was ignored"_warn_en_US)
          .set_usageWarning(common::UsageWarning::IgnoredDirective);
    }
  } else {
    context_.Say(x.source, "Invalid OpenMP directive"_err_en_US);
  }
  PushContextAndClauseSets(x.source, llvm::omp::Directive::OMPD_unknown);
}

void OmpStructureChecker::Leave(const parser::OpenMPInvalidDirective &x) {
  assert(GetContext().directive == llvm::omp::Directive::OMPD_unknown &&
      "Context mismatch");
  dirContext_.pop_back();
}

void OmpStructureChecker::Enter(const parser::OmpClause::OmpxDynCgroupMem &x) {
  RequiresPositiveParameter(llvm::omp::Clause::OMPC_ompx_dyn_cgroup_mem, x.v);
}

void OmpStructureChecker::Enter(const parser::OmpClause::Priority &x) {
  RequiresPositiveParameter(llvm::omp::Clause::OMPC_priority, x.v);
}

void OmpStructureChecker::Enter(const parser::OmpClause::Affinity &x) {
  auto &modifiers{OmpGetModifiers(x.v)};
  if (auto *iter{OmpGetUniqueModifier<parser::OmpIterator>(modifiers)})
    CheckIteratorModifier(*iter);

  const auto &objects{std::get<parser::OmpObjectList>(x.v.t)};
  for (const parser::OmpObject &object : objects.v) {
    if (const parser::Designator *designator{GetDesignatorFromObj(object)}) {
      if (const auto *dataRef{GetDataRefFromObj(object)}) {
        if (const auto *arrayElement{GetArrayElementFromObj(object)}) {
          CheckArraySection(*arrayElement, GetLastName(*dataRef),
              llvm::omp::Clause::OMPC_affinity);
        }
        CheckArraySectionStrides(*dataRef, llvm::omp::Clause::OMPC_affinity);
      }

      // CheckArraySection handles ArrayElement cases,
      // but true substrings (e.g. a(2)(2:4)) are parser::Substring and bypass
      // CheckArraySection.
      if (std::holds_alternative<parser::Substring>(designator->u)) {
        context_.Say(designator->source,
            "Substrings are not allowed on AFFINITY clause"_err_en_US);
      }

      // OpenMP 5.2 5.2.5 Array section: if a list item is an array section, the
      // last part-ref of the list item must have a section subscript list.
      CheckLastPartRefForArraySection(
          *designator, llvm::omp::Clause::OMPC_affinity);
      if (!std::holds_alternative<parser::Substring>(designator->u)) {
        AnalyzeSubstring(object);
      }
    }
  }
}

} // namespace Fortran::semantics
