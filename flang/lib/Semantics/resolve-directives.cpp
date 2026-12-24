//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "resolve-directives.h"

#include "check-acc-structure.h"
#include "check-omp-structure.h"
#include "resolve-names-utils.h"
#include "flang/Common/idioms.h"
#include "flang/Evaluate/designator-path.h"
#include "flang/Evaluate/fold.h"
#include "flang/Evaluate/tools.h"
#include "flang/Evaluate/type.h"
#include "flang/Parser/openmp-utils.h"
#include "flang/Parser/parse-tree-visitor.h"
#include "flang/Parser/parse-tree.h"
#include "flang/Parser/tools.h"
#include "flang/Semantics/expression.h"
#include "flang/Semantics/openmp-dsa.h"
#include "flang/Semantics/openmp-modifiers.h"
#include "flang/Semantics/openmp-utils.h"
#include "flang/Semantics/symbol.h"
#include "flang/Semantics/tools.h"
#include "flang/Support/Flags.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Frontend/OpenMP/OMP.h.inc"
#include "llvm/Support/Debug.h"
#include <list>
#include <map>
#include <optional>
#include <string>
#include <utility>

namespace Fortran::semantics {

using evaluate::DesignatorPath;
using evaluate::DesignatorRelation;
using evaluate::NamedEntity;

template <typename T> class DirectiveAttributeVisitor {
public:
  explicit DirectiveAttributeVisitor(SemanticsContext &context)
      : context_{context} {}

  template <typename A> bool Pre(const A &) { return true; }
  template <typename A> void Post(const A &) {}

protected:
  struct DirContext {
    DirContext(const parser::CharBlock &source, T d, Scope &s)
        : directiveSource{source}, directive{d}, scope{s} {}
    parser::CharBlock directiveSource;
    T directive;
    Scope &scope;
    Symbol::Flag defaultDSA{Symbol::Flag::AccShared}; // TODOACC
    std::map<const Symbol *, Symbol::Flag> objectWithDSA;
    std::map<const Symbol *, Symbol::Flags> commonBlockClauseFlags;
    std::map<parser::OmpVariableCategory::Value,
        parser::OmpDefaultmapClause::ImplicitBehavior>
        defaultMap;

    std::optional<Symbol::Flag> FindSymbolWithDSA(const Symbol &symbol) {
      if (auto it{objectWithDSA.find(&symbol)}; it != objectWithDSA.end()) {
        return it->second;
      }
      return std::nullopt;
    }

    bool withinConstruct{false};
    std::int64_t associatedLoopLevel{0};
  };

  DirContext &GetContext() {
    CHECK(!dirContext_.empty());
    return dirContext_.back();
  }
  void PushContext(const parser::CharBlock &source, T dir, Scope &scope) {
    if constexpr (std::is_same_v<T, llvm::acc::Directive>) {
      dirContext_.emplace_back(source, dir, scope);
      if (std::size_t size{dirContext_.size()}; size > 1) {
        std::size_t lastIndex{size - 1};
        dirContext_[lastIndex].defaultDSA =
            dirContext_[lastIndex - 1].defaultDSA;
      }
    } else {
      dirContext_.emplace_back(source, dir, scope);
    }
  }
  void PushContext(const parser::CharBlock &source, T dir) {
    PushContext(source, dir, context_.FindScope(source));
  }
  void PopContext() { dirContext_.pop_back(); }
  void SetContextDirectiveSource(parser::CharBlock &dir) {
    GetContext().directiveSource = dir;
  }
  Scope &currScope() { return GetContext().scope; }
  void AddContextDefaultmapBehaviour(parser::OmpVariableCategory::Value VarCat,
      parser::OmpDefaultmapClause::ImplicitBehavior ImpBehav) {
    GetContext().defaultMap[VarCat] = ImpBehav;
  }
  void SetContextDefaultDSA(Symbol::Flag flag) {
    GetContext().defaultDSA = flag;
  }
  void AddToContextObjectWithDSA(
      const Symbol &symbol, Symbol::Flag flag, DirContext &context) {
    context.objectWithDSA.emplace(&symbol, flag);
  }
  void AddToContextObjectWithDSA(const Symbol &symbol, Symbol::Flag flag) {
    AddToContextObjectWithDSA(symbol, flag, GetContext());
  }
  bool IsObjectWithDSA(const Symbol &symbol) {
    return GetContext().FindSymbolWithDSA(symbol).has_value();
  }

  bool WithinConstruct() {
    return !dirContext_.empty() && GetContext().withinConstruct;
  }

  void SetContextAssociatedLoopLevel(std::int64_t level) {
    GetContext().associatedLoopLevel = level;
  }
  Symbol &MakeAssocSymbol(
      const SourceName &name, const Symbol &prev, Scope &scope) {
    const auto pair{scope.try_emplace(name, Attrs{}, HostAssocDetails{prev})};
    return *pair.first->second;
  }
  Symbol &MakeAssocSymbol(const SourceName &name, const Symbol &prev) {
    return MakeAssocSymbol(name, prev, currScope());
  }
  void AddDataSharingAttributeObject(SymbolRef object) {
    dataSharingAttributeObjects_.insert(object);
  }
  void ClearDataSharingAttributeObjects() {
    dataSharingAttributeObjects_.clear();
  }
  bool HasDataSharingAttributeObject(const Symbol &);

  /// Extract the iv and bounds of a DO loop:
  /// 1. The loop index/induction variable
  /// 2. The lower bound
  /// 3. The upper bound
  /// 4. The step/increment (or nullptr if not present)
  ///
  /// Each returned tuple value can be nullptr if not present. Diagnoses an
  /// error if the the DO loop is a DO WHILE or DO CONCURRENT loop.
  std::tuple<const parser::Name *, const parser::ScalarExpr *,
      const parser::ScalarExpr *, const parser::ScalarExpr *>
  GetLoopBounds(const parser::DoConstruct &);

  /// Extract the loop index/induction variable from a DO loop. Diagnoses an
  /// error if the the DO loop is a DO WHILE or DO CONCURRENT loop and returns
  /// nullptr.
  const parser::Name *GetLoopIndex(const parser::DoConstruct &);

  const parser::DoConstruct *GetDoConstructIf(
      const parser::ExecutionPartConstruct &);
  Symbol *DeclareNewAccessEntity(const Symbol &, Symbol::Flag, Scope &);
  Symbol *DeclareNewAccessEntity(
      const SourceName &, const Symbol &, Symbol::Flag, Scope &);
  Symbol *DeclareAccessEntity(const parser::Name &, Symbol::Flag, Scope &);
  Symbol *DeclareAccessEntity(Symbol &, Symbol::Flag, Scope &);

  UnorderedSymbolSet dataSharingAttributeObjects_; // on one directive
  SemanticsContext &context_;
  std::vector<DirContext> dirContext_; // used as a stack
};

class AccAttributeVisitor {
private:
  // An object that appears in an OpenACC clause, or is implied by one. The
  // occurrence is null for an implicit entry, which has no source object.
  struct AccDataSharingEntry {
    DesignatorPath path;
    Symbol::Flag flag;
    const parser::AccObject *occurrence{nullptr};
  };

  struct AccDirContext {
    AccDirContext(
        const parser::CharBlock &source, llvm::acc::Directive d, Scope &s)
        : directiveSource{source}, directive{d}, scope{s} {}
    parser::CharBlock directiveSource;
    llvm::acc::Directive directive;
    Scope &scope;
    Symbol::Flag defaultDSA{Symbol::Flag::AccShared};
    // Candidates for conflict analysis.
    std::vector<AccDataSharingEntry> clauseObjects;
    // Objects that are visible to body references and DEFAULT(NONE).
    std::vector<AccDataSharingEntry> objectsWithDSA;
    bool clauseObjectsFinalized{false};
    bool withinConstruct{false};
    std::int64_t associatedLoopLevel{0};
  };

  AccDirContext &GetContext() {
    CHECK(!dirContext_.empty());
    return dirContext_.back();
  }
  const AccDirContext &GetContext() const {
    CHECK(!dirContext_.empty());
    return dirContext_.back();
  }
  Scope &currScope() { return GetContext().scope; }
  bool WithinConstruct() const {
    return !dirContext_.empty() && GetContext().withinConstruct;
  }
  void SetContextDefaultDSA(Symbol::Flag flag) {
    GetContext().defaultDSA = flag;
  }
  void SetContextAssociatedLoopLevel(std::int64_t level) {
    GetContext().associatedLoopLevel = level;
  }
  std::tuple<const parser::Name *, const parser::ScalarExpr *,
      const parser::ScalarExpr *, const parser::ScalarExpr *>
  GetLoopBounds(const parser::DoConstruct &);
  static const parser::DoConstruct *GetDoConstructIf(
      const parser::ExecutionPartConstruct &);

public:
  explicit AccAttributeVisitor(SemanticsContext &context, Scope *topScope)
      : context_{context}, topScope_(topScope) {}

  template <typename A> void Walk(const A &x) { parser::Walk(x, *this); }
  template <typename A> bool Pre(const A &) { return true; }
  template <typename A> void Post(const A &) {}

  bool Pre(const parser::OpenACCBlockConstruct &);
  void Post(const parser::OpenACCBlockConstruct &) { PopAccContext(); }
  bool Pre(const parser::OpenACCCombinedConstruct &);
  void Post(const parser::OpenACCCombinedConstruct &) { PopAccContext(); }
  void Post(const parser::AccBeginCombinedDirective &) {
    FinishAccDirectiveHeader();
  }

  bool Pre(const parser::OpenACCDeclarativeConstruct &);
  void Post(const parser::OpenACCDeclarativeConstruct &) { PopAccContext(); }

  bool Pre(const parser::OpenACCRoutineConstruct &);
  bool Pre(const parser::AccBindClause &);
  void Post(const parser::OpenACCStandaloneDeclarativeConstruct &);

  void Post(const parser::AccBeginBlockDirective &) {
    FinishAccDirectiveHeader();
  }

  bool Pre(const parser::OpenACCLoopConstruct &);
  void Post(const parser::OpenACCLoopConstruct &) { PopAccContext(); }
  void Post(const parser::AccBeginLoopDirective &) {
    FinishAccDirectiveHeader();
  }

  // TODO: We should probably also privatize ConcurrentBounds.
  template <typename A>
  bool Pre(const parser::LoopBounds<parser::ScalarName, A> &x) {
    if (!dirContext_.empty() && GetContext().withinConstruct) {
      if (auto *symbol{DeclareOrMarkOtherAccessEntity(
              x.Name().thing, Symbol::Flag::AccPrivate)}) {
        CheckImplicitClauseConsistencyInCurrentConstruct(x.Name().thing,
            Symbol::Flag::AccPrivate, MakeBaseDesignatorPath(*symbol));
      }
    }
    return true;
  }

  bool Pre(const parser::OpenACCStandaloneConstruct &);
  void Post(const parser::OpenACCStandaloneConstruct &) {
    FinishAccDirectiveHeader();
    PopAccContext();
  }

  bool Pre(const parser::OpenACCWaitConstruct &);
  void Post(const parser::OpenACCWaitConstruct &) { PopAccContext(); }
  bool Pre(const parser::OpenACCAtomicConstruct &);
  void Post(const parser::OpenACCAtomicConstruct &) { PopAccContext(); }

  bool Pre(const parser::OpenACCCacheConstruct &);
  void Post(const parser::OpenACCCacheConstruct &) { PopAccContext(); }

  void Post(const parser::AccDefaultClause &);

  bool Pre(const parser::AccClause::Attach &);
  bool Pre(const parser::AccClause::Detach &);

  bool Pre(const parser::AccClause::Copy &x) {
    ResolveAccObjectList(x.v, Symbol::Flag::AccCopy);
    return false;
  }

  bool Pre(const parser::AccClause::Create &x) {
    const auto &objectList{std::get<parser::AccObjectList>(x.v.t)};
    ResolveAccObjectList(objectList, Symbol::Flag::AccCreate);
    return false;
  }

  bool Pre(const parser::AccClause::Copyin &x) {
    const auto &objectList{std::get<parser::AccObjectList>(x.v.t)};
    const auto &modifier{
        std::get<std::optional<parser::AccDataModifier>>(x.v.t)};
    if (modifier &&
        (*modifier).v == parser::AccDataModifier::Modifier::ReadOnly) {
      ResolveAccObjectList(objectList, Symbol::Flag::AccCopyInReadOnly);
    } else {
      ResolveAccObjectList(objectList, Symbol::Flag::AccCopyIn);
    }
    return false;
  }

  bool Pre(const parser::AccClause::Copyout &x) {
    const auto &objectList{std::get<parser::AccObjectList>(x.v.t)};
    ResolveAccObjectList(objectList, Symbol::Flag::AccCopyOut);
    return false;
  }

  bool Pre(const parser::AccClause::Delete &x) {
    ResolveAccObjectList(x.v, Symbol::Flag::AccDelete);
    return false;
  }

  bool Pre(const parser::AccClause::NoCreate &x) {
    ResolveAccObjectList(x.v, Symbol::Flag::AccNoCreate);
    return false;
  }

  bool Pre(const parser::AccClause::Present &x) {
    ResolveAccObjectList(x.v, Symbol::Flag::AccPresent);
    return false;
  }
  bool Pre(const parser::AccClause::Private &x) {
    ResolveAccObjectList(x.v, Symbol::Flag::AccPrivate);
    return false;
  }
  bool Pre(const parser::AccClause::Firstprivate &x) {
    ResolveAccObjectList(x.v, Symbol::Flag::AccFirstPrivate);
    return false;
  }

  bool Pre(const parser::AccClause::Device &x) {
    ResolveAccObjectList(x.v, Symbol::Flag::AccDevice);
    return false;
  }

  bool Pre(const parser::AccClause::DeviceResident &x) {
    ResolveAccObjectList(x.v, Symbol::Flag::AccDeviceResident);
    return false;
  }

  bool Pre(const parser::AccClause::Deviceptr &x) {
    ResolveAccObjectList(x.v, Symbol::Flag::AccDevicePtr);
    return false;
  }

  bool Pre(const parser::AccClause::Link &x) {
    ResolveAccObjectList(x.v, Symbol::Flag::AccLink);
    return false;
  }

  bool Pre(const parser::AccClause::Host &x) {
    ResolveAccObjectList(x.v, Symbol::Flag::AccHost);
    return false;
  }

  bool Pre(const parser::AccClause::Self &x) {
    const std::optional<parser::AccSelfClause> &accSelfClause = x.v;
    if (accSelfClause &&
        std::holds_alternative<parser::AccObjectList>((*accSelfClause).u)) {
      const auto &accObjectList =
          std::get<parser::AccObjectList>((*accSelfClause).u);
      ResolveAccObjectList(accObjectList, Symbol::Flag::AccSelf);
    }
    return false;
  }

  bool Pre(const parser::AccClause::Reduction &x) {
    const auto &objectList{std::get<parser::AccObjectList>(x.v.t)};
    ResolveAccObjectList(objectList, Symbol::Flag::AccReduction);
    return false;
  }

  bool Pre(const parser::AccClause::UseDevice &x) {
    ResolveAccObjectList(x.v, Symbol::Flag::AccUseDevice);
    // use_device is only valid on host_data directive
    assert(GetContext().directive == llvm::acc::Directive::ACCD_host_data &&
        "use_device clause is only valid on host_data directive");
    // Check for duplicate use_device variables
    for (const auto &accObject : x.v.v) {
      if (const auto *designator{
              std::get_if<parser::Designator>(&accObject.u)}) {
        if (const auto *name{parser::GetDesignatorNameIfDataRef(*designator)}) {
          if (name->symbol) {
            AddUseDeviceObject(*name->symbol, *name);
          }
        }
      }
    }
    return false;
  }

  bool Pre(const parser::Expr &);
  void Post(const parser::Expr &);
  bool Pre(const parser::Variable &);
  void Post(const parser::Variable &);
  bool Pre(const parser::ArrayElement &);
  void Post(const parser::ArrayElement &);
  void Post(const parser::Name &);

private:
  void PushAccContext(const parser::CharBlock &, llvm::acc::Directive, Scope &);
  void PushAccContext(const parser::CharBlock &, llvm::acc::Directive);
  void PopAccContext();
  void FinishAccDirectiveHeader();
  void FinalizeAccClauseObjects();
  static DesignatorPath MakeBaseDesignatorPath(const Symbol &);
  bool IsObjectWithVisibleDSA(const DesignatorPath &) const;
  void AdjustAccSymbolReference(const parser::Name &);
  void enterExpressionLikeContext() { ++expressionLikeDepthCount_; }
  void exitExpressionLikeContext() { --expressionLikeDepthCount_; }
  bool inExpressionLikeContext() const {
    return expressionLikeDepthCount_ != 0;
  }
  void CheckAccDefaultNoneReference(const parser::Name &, DesignatorPath);
  template <typename A> void CheckAccDefaultNoneReferenceIn(const A &);

  std::int64_t GetAssociatedLoopLevelFromClauses(const parser::AccClauseList &);
  bool HasForceCollapseModifier(const parser::AccClauseList &);

  Symbol::Flags dataSharingAttributeFlags{Symbol::Flag::AccShared,
      Symbol::Flag::AccPrivate, Symbol::Flag::AccFirstPrivate,
      Symbol::Flag::AccReduction};

  Symbol::Flags accFlagsRequireMark{Symbol::Flag::AccCreate,
      Symbol::Flag::AccCopyIn, Symbol::Flag::AccCopyInReadOnly,
      Symbol::Flag::AccCopy, Symbol::Flag::AccCopyOut,
      Symbol::Flag::AccDevicePtr, Symbol::Flag::AccDeviceResident,
      Symbol::Flag::AccLink, Symbol::Flag::AccPresent};

  void CheckAssociatedLoop(const parser::DoConstruct &, bool forceCollapsed);
  void ResolveAccObjectList(const parser::AccObjectList &, Symbol::Flag);
  void ResolveAccObject(const parser::AccObject &, Symbol::Flag);
  // Called by ResolveAccObject() for a non-bare designator. Returns true only
  // when a resolved unsupported designator was diagnosed; the caller must then
  // stop processing that object.
  bool DiagnoseUnsupportedAccClauseDesignator(const parser::Designator &);
  Symbol *ResolveName(const parser::Name &);
  Symbol *ResolveFctName(const parser::Name &);
  Symbol *ResolveAccCommonBlockName(const parser::Name *);
  Symbol *DeclareOrMarkOtherAccessEntity(const parser::Name &, Symbol::Flag);
  Symbol *DeclareOrMarkOtherAccessEntity(Symbol &, Symbol::Flag);
  void RecordAccClauseObject(
      Symbol::Flag, DesignatorPath, const parser::AccObject *);
  void RecordAccVisibleObject(
      Symbol::Flag, DesignatorPath, const parser::AccObject *);
  void DiagnoseAccDataSharingConflict(parser::CharBlock source,
      const AccDataSharingEntry &previous, Symbol::Flag, DesignatorRelation);
  void CheckImplicitClauseConsistencyInCurrentConstruct(
      const parser::Name &, Symbol::Flag, DesignatorPath);
  void AllowOnlyArrayAndSubArray(const parser::AccObjectList &objectList);
  void DoNotAllowAssumedSizedArray(const parser::AccObjectList &objectList);
  void AllowOnlyVariable(const parser::AccObject &object);
  void EnsureAllocatableOrPointer(
      const llvm::acc::Clause clause, const parser::AccObjectList &objectList);
  void AddRoutineInfoToSymbol(
      Symbol &, const parser::OpenACCRoutineConstruct &);

  // Track use_device variables and check for duplicates.
  // Emits an error if the object was already added.
  void AddUseDeviceObject(const Symbol &, const parser::Name &);
  void ClearUseDeviceObjects() { useDeviceObjects_.clear(); }
  UnorderedSymbolSet useDeviceObjects_;

  SemanticsContext &context_;
  std::vector<AccDirContext> dirContext_; // used as a stack
  // Expr, Variable, and ArrayElement visitor nodes have path-aware post
  // handlers. A Name outside those expression-like contexts is a whole-object
  // reference that needs DEFAULT(NONE) checking directly (e.g. ALLOCATE,
  // DEALLOCATE, NULLIFY, or the pointer in a pointer assignment).
  int expressionLikeDepthCount_{0};
  Scope *topScope_;
};

// Data-sharing and Data-mapping attributes for data-refs in OpenMP construct
class OmpAttributeVisitor : DirectiveAttributeVisitor<llvm::omp::Directive> {
public:
  explicit OmpAttributeVisitor(SemanticsContext &context)
      : DirectiveAttributeVisitor(context) {}

  static bool HasStaticStorageDuration(const Symbol &symbol);

  static const Symbol &GetStorageOwner(const Symbol &symbol);

  // Recognize symbols that are not created as a part of the OpenMP data-
  // sharing processing, and that are declared inside of the construct.
  // Such symbols are predetermined private if they have automatic storage
  // duration, or shared if they have static storage duration. They need
  // no special marking, because there is nothing to be done for them.
  // They are already themselves private or shared.
  static bool IsLocalInsideScope(const Symbol &symbol, const Scope &scope);

  template <typename A> void Walk(const A &x) { parser::Walk(x, *this); }
  // Normally the catch-all Pre/Post functions are templates taking
  // "const T &". For a class D derived from B, and an explicit overload
  // of Pre(const B &), a call to Pre(D) will select the template instead
  // of the base clase overload.
  // Don't use the inherited Pre/Post functions. Instead, create a last-
  // resort catch-all overload that is worse than any derived-to-base
  // conversion. This will, for example,invoke Pre(const OmpBlockConstruct &)
  // for directives derived from it.
  struct Anything {
    // User-defined conversion constructor will be worse than all more
    // "natural" conversions.
    template <typename T> Anything(const T &) {}
  };
  bool Pre(Anything) { return true; }
  void Post(Anything) {}

  bool Pre(const parser::SpecificationPart &);
  void Post(const parser::SpecificationPart &) { partStack_.pop_back(); }

  bool Pre(const parser::ExecutionPart &);
  void Post(const parser::ExecutionPart &) { partStack_.pop_back(); }

  bool Pre(const parser::StmtFunctionStmt &x);

  bool Pre(const parser::UseStmt &x);

  bool Pre(const parser::OmpStylizedDeclaration &x);
  bool Pre(const parser::OmpMetadirectiveDirective &x);
  void Post(const parser::OmpMetadirectiveDirective &) { PopContext(); }

  bool Pre(const parser::OmpBlockConstruct &);
  void Post(const parser::OmpBlockConstruct &);

  void Post(const parser::OmpBeginDirective &x);

  bool Pre(const parser::OmpGroupprivateDirective &);
  void Post(const parser::OmpGroupprivateDirective &) { PopContext(); }

  bool Pre(const parser::OpenMPStandaloneConstruct &x);

  void Post(const parser::OpenMPStandaloneConstruct &x);

  bool Pre(const parser::OpenMPSimpleStandaloneConstruct &);
  void Post(const parser::OpenMPSimpleStandaloneConstruct &) { PopContext(); }

  bool Pre(const parser::OpenMPLoopConstruct &);
  void Post(const parser::OpenMPLoopConstruct &) { PopContext(); }
  bool Pre(const parser::OpenMPMisplacedEndDirective &x) { return false; }
  bool Pre(const parser::OpenMPInvalidDirective &x) { return false; }

  bool Pre(const parser::DoConstruct &);
  bool Pre(const parser::InputImpliedDo &);
  bool Pre(const parser::OutputImpliedDo &);

  bool Pre(const parser::OpenMPSectionsConstruct &);
  void Post(const parser::OpenMPSectionsConstruct &) { PopContext(); }

  bool Pre(const parser::OmpSectionDirective &);
  void Post(const parser::OmpSectionDirective &) { PopContext(); }

  bool Pre(const parser::OpenMPCriticalConstruct &critical);
  void Post(const parser::OpenMPCriticalConstruct &) { PopContext(); }

  bool Pre(const parser::OmpDeclareSimdDirective &x);
  void Post(const parser::OmpDeclareSimdDirective &) { PopContext(); }

  bool Pre(const parser::OpenMPDepobjConstruct &x);
  void Post(const parser::OpenMPDepobjConstruct &) { PopContext(); }

  bool Pre(const parser::OpenMPFlushConstruct &x);
  void Post(const parser::OpenMPFlushConstruct &) { PopContext(); }

  bool Pre(const parser::OmpRequiresDirective &x);
  void Post(const parser::OmpRequiresDirective &) { PopContext(); }

  bool Pre(const parser::OmpDeclareTargetDirective &);
  void Post(const parser::OmpDeclareTargetDirective &) { PopContext(); }

  bool Pre(const parser::OmpDeclareMapperDirective &);
  void Post(const parser::OmpDeclareMapperDirective &) { PopContext(); }

  bool Pre(const parser::OmpDeclareReductionDirective &);
  void Post(const parser::OmpDeclareReductionDirective &) { PopContext(); }

  bool Pre(const parser::OmpThreadprivateDirective &);
  void Post(const parser::OmpThreadprivateDirective &) { PopContext(); }

  bool Pre(const parser::OmpAllocateDirective &);

  bool Pre(const parser::OmpAssumeDirective &);
  void Post(const parser::OmpAssumeDirective &) { PopContext(); }

  bool Pre(const parser::OpenMPAtomicConstruct &);
  void Post(const parser::OpenMPAtomicConstruct &) { PopContext(); }

  bool Pre(const parser::OpenMPDispatchConstruct &);
  void Post(const parser::OpenMPDispatchConstruct &) { PopContext(); }

  bool Pre(const parser::OpenMPAllocatorsConstruct &);
  void Post(const parser::OpenMPAllocatorsConstruct &);

  bool Pre(const parser::OmpUtilityDirective &x);
  void Post(const parser::OmpUtilityDirective &) { PopContext(); }

  bool Pre(const parser::OmpDeclareVariantDirective &x);
  void Post(const parser::OmpDeclareVariantDirective &) { PopContext(); };

  bool Pre(const parser::OmpAlignedClause &x);
  bool Pre(const parser::OmpAllocateClause &x);
  bool Pre(const parser::OmpClause::Copyin &x);
  bool Pre(const parser::OmpClause::Copyprivate &x);
  void Post(const parser::OmpClause::Defaultmap &);
  bool Pre(const parser::OmpClause::Exclusive &x);
  bool Pre(const parser::OmpClause::Firstprivate &x);
  bool Pre(const parser::OmpClause::HasDeviceAddr &x);
  bool Pre(const parser::OmpClause::Inclusive &x);
  bool Pre(const parser::OmpClause::IsDevicePtr &x);
  bool Pre(const parser::OmpClause::Lastprivate &x);
  bool Pre(const parser::OmpClause::Nontemporal &x);
  bool Pre(const parser::OmpClause::Private &x);
  bool Pre(const parser::OmpClause::Reduction &x);
  bool Pre(const parser::OmpClause::Shared &x);
  bool Pre(const parser::OmpClause::Uniform &x);
  bool Pre(const parser::OmpClause::UseDeviceAddr &x);
  bool Pre(const parser::OmpClause::UseDevicePtr &x);
  bool Pre(const parser::OmpInReductionClause &x);
  bool Pre(const parser::OmpLinearClause &x);
  void Post(const parser::OmpDefaultClause &);
  void Post(const parser::OmpFromClause &x);
  void Post(const parser::OmpIteration &x);
  void Post(const parser::OmpMapClause &x);
  void Post(const parser::OmpToClause &x);
  bool Pre(const parser::OmpTaskReductionClause &x);
  void ResolveOmpReductionIdentifier(const parser::OmpReductionIdentifier &opr);

  void Post(const parser::Name &);

  void ResolveOmpObjectsForMapClause(
      Symbol::Flag mapFlag, const parser::OmpObjectList &objList);

private:
  Symbol::Flags dataSharingAttributeFlags{GetDataSharingAttributeFlags()};

  Symbol::Flags dataMappingAttributeFlags{Symbol::Flag::OmpMapTo,
      Symbol::Flag::OmpMapFrom, Symbol::Flag::OmpMapToFrom,
      Symbol::Flag::OmpMapStorage, Symbol::Flag::OmpMapDelete,
      Symbol::Flag::OmpIsDevicePtr, Symbol::Flag::OmpHasDeviceAddr};

  Symbol::Flags privateDataSharingAttributeFlags{Symbol::Flag::OmpPrivate,
      Symbol::Flag::OmpFirstPrivate, Symbol::Flag::OmpLastPrivate,
      Symbol::Flag::OmpLinear};

  Symbol::Flags ompFlagsRequireNewSymbol{Symbol::Flag::OmpPrivate,
      Symbol::Flag::OmpLinear, Symbol::Flag::OmpFirstPrivate,
      Symbol::Flag::OmpLastPrivate, Symbol::Flag::OmpShared,
      Symbol::Flag::OmpReduction, Symbol::Flag::OmpCriticalLock,
      Symbol::Flag::OmpCopyIn, Symbol::Flag::OmpUseDevicePtr,
      Symbol::Flag::OmpUseDeviceAddr, Symbol::Flag::OmpIsDevicePtr,
      Symbol::Flag::OmpHasDeviceAddr, Symbol::Flag::OmpUniform};

  Symbol::Flags dataCopyingAttributeFlags{
      Symbol::Flag::OmpCopyIn, Symbol::Flag::OmpCopyPrivate};

  UnorderedSymbolSet stmtFunctionExprSymbols_;

  enum class PartKind : int {
    // There are also other "parts", such as internal-subprogram-part, etc,
    // but we're keeping track of these two for now.
    SpecificationPart,
    ExecutionPart,
  };
  std::vector<PartKind> partStack_;

  // Predetermined DSA rules
  void PrivatizeAssociatedLoopIndex(const parser::OpenMPLoopConstruct &);
  void ResolveSeqLoopIndexInParallelOrTaskConstruct(const parser::Name &);

  bool IsNestedInDirective(llvm::omp::Directive directive);
  void ResolveOmpObjectList(const parser::OmpObjectList &, Symbol::Flag);
  void ResolveOmpDesignator(
      const parser::Designator &designator, Symbol::Flag ompFlag);
  void ResolveOmpCommonBlock(const parser::Name &name, Symbol::Flag ompFlag);
  void ResolveOmpObject(const parser::OmpObject &, Symbol::Flag);
  Symbol *ResolveOmp(const parser::Name &, Symbol::Flag, Scope &);
  Symbol *ResolveOmp(Symbol &, Symbol::Flag, Scope &);
  Symbol *ResolveOmpCommonBlockName(const parser::Name *);
  void ResolveOmpNameList(const std::list<parser::Name> &, Symbol::Flag);
  void ResolveOmpName(const parser::Name &, Symbol::Flag);
  void PropagateOmpFlagToEquivalenceSet(const Symbol &, Symbol::Flag);
  Symbol *ResolveName(const parser::Name *);
  Symbol *DeclareOrMarkOtherAccessEntity(const parser::Name &, Symbol::Flag);
  Symbol *DeclareOrMarkOtherAccessEntity(Symbol &, Symbol::Flag);
  void CheckMultipleAppearances(
      const parser::Name &, const Symbol &, Symbol::Flag);

  void CheckDataCopyingClause(
      const parser::Name &, const Symbol &, Symbol::Flag);
  void CheckObjectIsPrivatizable(
      const parser::Name &, const Symbol &, Symbol::Flag);

  void AddOmpRequiresToScope(Scope &, const llvm::omp::Clauses &,
      const std::optional<common::OmpMemoryOrderType> &);

  void CreateImplicitSymbols(const parser::Name &, const Symbol *symbol);

  void AddToContextObjectWithExplicitDSA(Symbol &symbol, Symbol::Flag flag);
};

void ResolveAccParts(SemanticsContext &context, const parser::ProgramUnit &node,
    Scope *topScope) {
  // A CUDA Fortran compilation that was not given an OpenACC target still has
  // to resolve the directives recovered from module files, because they can
  // describe the device-side call target of a procedure through
  // `acc routine bind(...)`. The sentinel is not recognized in the main source
  // in that case, so no user directive can reach this point.
  if (context.IsEnabled(common::LanguageFeature::OpenACC) ||
      context.IsEnabled(common::LanguageFeature::CUDA)) {
    AccAttributeVisitor{context, topScope}.Walk(node);
  }
}

void ResolveOmpParts(
    SemanticsContext &context, const parser::ProgramUnit &node) {
  if (context.IsEnabled(common::LanguageFeature::OpenMP)) {
    OmpAttributeVisitor{context}.Walk(node);
    if (!context.AnyFatalError()) {
      // The data-sharing attribute of the loop iteration variable for a
      // sequential loop (2.15.1.1) can only be determined when visiting
      // the corresponding DoConstruct, a second walk is to adjust the
      // symbols for all the data-refs of that loop iteration variable
      // prior to the DoConstruct.
      OmpAttributeVisitor{context}.Walk(node);
    }
  }
}

template <typename T>
bool DirectiveAttributeVisitor<T>::HasDataSharingAttributeObject(
    const Symbol &object) {
  auto it{dataSharingAttributeObjects_.find(object)};
  return it != dataSharingAttributeObjects_.end();
}

template <typename T>
std::tuple<const parser::Name *, const parser::ScalarExpr *,
    const parser::ScalarExpr *, const parser::ScalarExpr *>
DirectiveAttributeVisitor<T>::GetLoopBounds(const parser::DoConstruct &x) {
  using Bounds = parser::LoopControl::Bounds;
  if (x.GetLoopControl()) {
    if (const Bounds *b{std::get_if<Bounds>(&x.GetLoopControl()->u)}) {
      const auto &step = b->Step();
      return {&b->Name().thing, &b->Lower(), &b->Upper(),
          step.has_value() ? &step.value() : nullptr};
    }
  } else {
    context_
        .Say(std::get<parser::Statement<parser::NonLabelDoStmt>>(x.t).source,
            "Loop control is not present in the DO LOOP"_err_en_US)
        .Attach(GetContext().directiveSource,
            "associated with the enclosing LOOP construct"_en_US);
  }
  return {nullptr, nullptr, nullptr, nullptr};
}

template <typename T>
const parser::Name *DirectiveAttributeVisitor<T>::GetLoopIndex(
    const parser::DoConstruct &x) {
  return std::get<const parser::Name *>(GetLoopBounds(x));
}

template <typename T>
const parser::DoConstruct *DirectiveAttributeVisitor<T>::GetDoConstructIf(
    const parser::ExecutionPartConstruct &x) {
  return parser::Unwrap<parser::DoConstruct>(x);
}

template <typename T>
Symbol *DirectiveAttributeVisitor<T>::DeclareNewAccessEntity(
    const SourceName &name, const Symbol &object, Symbol::Flag flag,
    Scope &scope) {
  auto &symbol{MakeAssocSymbol(name, object, scope)};
  symbol.set(flag);
  if (flag == Symbol::Flag::OmpCopyIn) {
    // The symbol in copyin clause must be threadprivate entity.
    symbol.set(Symbol::Flag::OmpThreadprivate);
  }
  return &symbol;
}

template <typename T>
Symbol *DirectiveAttributeVisitor<T>::DeclareNewAccessEntity(
    const Symbol &object, Symbol::Flag flag, Scope &scope) {
  return DeclareNewAccessEntity(object.name(), object, flag, scope);
}

template <typename T>
Symbol *DirectiveAttributeVisitor<T>::DeclareAccessEntity(
    const parser::Name &name, Symbol::Flag flag, Scope &scope) {
  if (!name.symbol) {
    return nullptr; // not resolved by Name Resolution step, do nothing
  }
  name.symbol = DeclareAccessEntity(*name.symbol, flag, scope);
  return name.symbol;
}

template <typename T>
Symbol *DirectiveAttributeVisitor<T>::DeclareAccessEntity(
    Symbol &object, Symbol::Flag flag, Scope &scope) {
  if (object.owner() != currScope()) {
    return DeclareNewAccessEntity(object, flag, scope);
  } else {
    object.set(flag);
    return &object;
  }
}

std::tuple<const parser::Name *, const parser::ScalarExpr *,
    const parser::ScalarExpr *, const parser::ScalarExpr *>
AccAttributeVisitor::GetLoopBounds(const parser::DoConstruct &x) {
  using Bounds = parser::LoopControl::Bounds;
  if (x.GetLoopControl()) {
    if (const Bounds *b{std::get_if<Bounds>(&x.GetLoopControl()->u)}) {
      const auto &step = b->Step();
      return {&b->Name().thing, &b->Lower(), &b->Upper(),
          step.has_value() ? &step.value() : nullptr};
    }
  } else {
    context_
        .Say(std::get<parser::Statement<parser::NonLabelDoStmt>>(x.t).source,
            "Loop control is not present in the DO LOOP"_err_en_US)
        .Attach(GetContext().directiveSource,
            "associated with the enclosing LOOP construct"_en_US);
  }
  return {nullptr, nullptr, nullptr, nullptr};
}

const parser::DoConstruct *AccAttributeVisitor::GetDoConstructIf(
    const parser::ExecutionPartConstruct &x) {
  return parser::Unwrap<parser::DoConstruct>(x);
}

bool AccAttributeVisitor::Pre(const parser::OpenACCBlockConstruct &x) {
  const auto &beginBlockDir{std::get<parser::AccBeginBlockDirective>(x.t)};
  const auto &blockDir{std::get<parser::AccBlockDirective>(beginBlockDir.t)};
  switch (blockDir.v) {
  case llvm::acc::Directive::ACCD_data:
  case llvm::acc::Directive::ACCD_host_data:
  case llvm::acc::Directive::ACCD_kernels:
  case llvm::acc::Directive::ACCD_parallel:
  case llvm::acc::Directive::ACCD_serial:
    PushAccContext(blockDir.source, blockDir.v);
    break;
  default:
    break;
  }
  ClearUseDeviceObjects();
  return true;
}

bool AccAttributeVisitor::Pre(const parser::OpenACCDeclarativeConstruct &x) {
  if (const auto *declConstruct{
          std::get_if<parser::OpenACCStandaloneDeclarativeConstruct>(&x.u)}) {
    const auto &declDir{
        std::get<parser::AccDeclarativeDirective>(declConstruct->t)};
    PushAccContext(declDir.source, llvm::acc::Directive::ACCD_declare);
  }
  return true;
}

static const parser::AccObjectList &GetAccObjectList(
    const parser::AccClause &clause) {
  if (const auto *copyClause =
          std::get_if<Fortran::parser::AccClause::Copy>(&clause.u)) {
    return copyClause->v;
  } else if (const auto *createClause =
                 std::get_if<Fortran::parser::AccClause::Create>(&clause.u)) {
    const Fortran::parser::AccObjectListWithModifier &listWithModifier =
        createClause->v;
    const Fortran::parser::AccObjectList &accObjectList =
        std::get<Fortran::parser::AccObjectList>(listWithModifier.t);
    return accObjectList;
  } else if (const auto *copyinClause =
                 std::get_if<Fortran::parser::AccClause::Copyin>(&clause.u)) {
    const Fortran::parser::AccObjectListWithModifier &listWithModifier =
        copyinClause->v;
    const Fortran::parser::AccObjectList &accObjectList =
        std::get<Fortran::parser::AccObjectList>(listWithModifier.t);
    return accObjectList;
  } else if (const auto *copyoutClause =
                 std::get_if<Fortran::parser::AccClause::Copyout>(&clause.u)) {
    const Fortran::parser::AccObjectListWithModifier &listWithModifier =
        copyoutClause->v;
    const Fortran::parser::AccObjectList &accObjectList =
        std::get<Fortran::parser::AccObjectList>(listWithModifier.t);
    return accObjectList;
  } else if (const auto *presentClause =
                 std::get_if<Fortran::parser::AccClause::Present>(&clause.u)) {
    return presentClause->v;
  } else if (const auto *deviceptrClause =
                 std::get_if<Fortran::parser::AccClause::Deviceptr>(
                     &clause.u)) {
    return deviceptrClause->v;
  } else if (const auto *deviceResidentClause =
                 std::get_if<Fortran::parser::AccClause::DeviceResident>(
                     &clause.u)) {
    return deviceResidentClause->v;
  } else if (const auto *linkClause =
                 std::get_if<Fortran::parser::AccClause::Link>(&clause.u)) {
    return linkClause->v;
  } else {
    llvm_unreachable("Clause without object list!");
  }
}

void AccAttributeVisitor::Post(
    const parser::OpenACCStandaloneDeclarativeConstruct &x) {
  FinishAccDirectiveHeader();
  const auto &clauseList = std::get<parser::AccClauseList>(x.t);
  for (const auto &clause : clauseList.v) {
    // Restriction - line 2414
    // We assume the restriction is present because clauses that require
    // moving data would require the size of the data to be present, but
    // the deviceptr and present clauses do not require moving data and
    // thus we permit them.
    if (!std::holds_alternative<parser::AccClause::Deviceptr>(clause.u) &&
        !std::holds_alternative<parser::AccClause::Present>(clause.u)) {
      DoNotAllowAssumedSizedArray(GetAccObjectList(clause));
    }
  }
}

bool AccAttributeVisitor::Pre(const parser::OpenACCLoopConstruct &x) {
  const auto &beginDir{std::get<parser::AccBeginLoopDirective>(x.t)};
  const auto &loopDir{std::get<parser::AccLoopDirective>(beginDir.t)};
  const auto &clauseList{std::get<parser::AccClauseList>(beginDir.t)};
  if (loopDir.v == llvm::acc::Directive::ACCD_loop) {
    PushAccContext(loopDir.source, loopDir.v);
  }
  SetContextAssociatedLoopLevel(GetAssociatedLoopLevelFromClauses(clauseList));
  const auto &outer{std::get<std::optional<parser::DoConstruct>>(x.t)};
  CheckAssociatedLoop(*outer, HasForceCollapseModifier(clauseList));
  return true;
}

bool AccAttributeVisitor::Pre(const parser::OpenACCStandaloneConstruct &x) {
  const auto &standaloneDir{std::get<parser::AccStandaloneDirective>(x.t)};
  switch (standaloneDir.v) {
  case llvm::acc::Directive::ACCD_enter_data:
  case llvm::acc::Directive::ACCD_exit_data:
  case llvm::acc::Directive::ACCD_init:
  case llvm::acc::Directive::ACCD_set:
  case llvm::acc::Directive::ACCD_shutdown:
  case llvm::acc::Directive::ACCD_update:
    PushAccContext(standaloneDir.source, standaloneDir.v);
    break;
  default:
    break;
  }
  return true;
}

Symbol *AccAttributeVisitor::ResolveName(const parser::Name &name) {
  return name.symbol;
}

Symbol *AccAttributeVisitor::ResolveFctName(const parser::Name &name) {
  Symbol *prev{currScope().FindSymbol(name.source)};
  if (prev && prev->IsFuncResult()) {
    prev = currScope().parent().FindSymbol(name.source);
  }
  if (!prev) {
    prev = &*context_.globalScope()
                 .try_emplace(name.source, ProcEntityDetails{})
                 .first->second;
  }
  CHECK(!name.symbol || name.symbol == prev);
  name.symbol = prev;
  return prev;
}

template <typename T>
common::IfNoLvalue<T, T> FoldExpr(
    evaluate::FoldingContext &foldingContext, T &&expr) {
  return evaluate::Fold(foldingContext, std::move(expr));
}

template <typename T>
MaybeExpr EvaluateExpr(
    Fortran::semantics::SemanticsContext &semanticsContext, const T &expr) {
  return FoldExpr(
      semanticsContext.foldingContext(), AnalyzeExpr(semanticsContext, expr));
}

void AccAttributeVisitor::AddRoutineInfoToSymbol(
    Symbol &symbol, const parser::OpenACCRoutineConstruct &x) {
  if (!symbol.has<SubprogramDetails>() && !symbol.has<ProcEntityDetails>())
    return;
  Fortran::semantics::OpenACCRoutineInfo info;
  std::vector<OpenACCRoutineDeviceTypeInfo *> currentDevices;
  currentDevices.push_back(&info);
  const auto &clauses{std::get<Fortran::parser::AccClauseList>(x.t)};
  for (const Fortran::parser::AccClause &clause : clauses.v) {
    if (const auto *dTypeClause{
            std::get_if<Fortran::parser::AccClause::DeviceType>(&clause.u)}) {
      currentDevices.clear();
      for (const auto &deviceTypeExpr : dTypeClause->v.v) {
        currentDevices.push_back(&info.add_deviceTypeInfo(deviceTypeExpr.v));
      }
    } else if (std::get_if<Fortran::parser::AccClause::Nohost>(&clause.u)) {
      info.set_isNohost();
    } else if (std::get_if<Fortran::parser::AccClause::Seq>(&clause.u)) {
      for (auto &device : currentDevices) {
        device->set_isSeq();
      }
    } else if (std::get_if<Fortran::parser::AccClause::Vector>(&clause.u)) {
      for (auto &device : currentDevices) {
        device->set_isVector();
      }
    } else if (std::get_if<Fortran::parser::AccClause::Worker>(&clause.u)) {
      for (auto &device : currentDevices) {
        device->set_isWorker();
      }
    } else if (const auto *gangClause{
                   std::get_if<Fortran::parser::AccClause::Gang>(&clause.u)}) {
      for (auto &device : currentDevices) {
        device->set_isGang();
      }
      if (gangClause->v) {
        const Fortran::parser::AccGangArgList &x = *gangClause->v;
        int numArgs{0};
        for (const Fortran::parser::AccGangArg &gangArg : x.v) {
          CHECK(numArgs <= 1 && "expecting 0 or 1 gang dim args");
          if (const auto *dim{
                  std::get_if<Fortran::parser::AccGangArg::Dim>(&gangArg.u)}) {
            if (const auto v{EvaluateInt64(context_, dim->v)}) {
              for (auto &device : currentDevices) {
                device->set_gangDim(*v);
              }
            }
          }
          numArgs++;
        }
      }
    } else if (const auto *bindClause{
                   std::get_if<Fortran::parser::AccClause::Bind>(&clause.u)}) {
      if (const auto *name{
              std::get_if<Fortran::parser::Name>(&bindClause->v.u)}) {
        if (Symbol * sym{ResolveFctName(*name)}) {
          Symbol &ultimate{sym->GetUltimate()};
          for (auto &device : currentDevices) {
            device->set_bindName(SymbolRef{ultimate});
          }
        } else {
          context_.Say((*name).source,
              "No function or subroutine declared for '%s'"_err_en_US,
              (*name).source);
        }
      } else if (const auto charExpr{
                     std::get_if<Fortran::parser::ScalarDefaultCharExpr>(
                         &bindClause->v.u)}) {
        auto *charConst{
            Fortran::parser::Unwrap<Fortran::parser::CharLiteralConstant>(
                *charExpr)};
        std::string str{std::get<std::string>(charConst->t)};
        for (auto &device : currentDevices) {
          device->set_bindName(std::string(str));
        }
      }
    }
  }
  if (symbol.has<SubprogramDetails>())
    symbol.get<SubprogramDetails>().add_openACCRoutineInfo(info);
  else
    symbol.get<ProcEntityDetails>().add_openACCRoutineInfo(info);
}

bool AccAttributeVisitor::Pre(const parser::OpenACCRoutineConstruct &x) {
  const auto &verbatim{std::get<parser::Verbatim>(x.t)};
  if (topScope_) {
    PushAccContext(
        verbatim.source, llvm::acc::Directive::ACCD_routine, *topScope_);
  } else {
    PushAccContext(verbatim.source, llvm::acc::Directive::ACCD_routine);
  }
  const auto &names{std::get<std::list<parser::Name>>(x.t)};
  if (!names.empty()) {
    if (names.size() > 1) {
      if (context_.IsEnabled(
              common::LanguageFeature::OpenACCMultipleNamesInRoutine)) {
        context_.Warn(common::LanguageFeature::OpenACCMultipleNamesInRoutine,
            verbatim.source,
            "OpenACC ROUTINE directive permits only a single name; multiple names accepted as an extension"_warn_en_US);
        if (llvm::any_of(std::get<parser::AccClauseList>(x.t).v,
                [](const parser::AccClause &c) {
                  return std::holds_alternative<parser::AccClause::Bind>(c.u);
                })) {
          context_.Say(verbatim.source,
              "A BIND clause may only be specified when the ROUTINE directive refers to a single subroutine"_err_en_US);
        }
      } else {
        context_.Say(verbatim.source,
            "OpenACC ROUTINE directive does not permit multiple names"_err_en_US);
      }
    }
    for (const auto &name : names) {
      if (Symbol * sym{ResolveFctName(name)}) {
        Symbol *target{&sym->GetUltimate()};
        // OpenACC ties the named argument of a ROUTINE directive to a
        // subroutine or function. A pure generic interface name is not a
        // valid target. However, a generic may share its name with a specific
        // procedure (common with interface bodies); in that case the name
        // denotes the specific, not the generic.
        if (auto *generic{target->detailsIf<GenericDetails>()}) {
          if (Symbol * specific{generic->specific()}) {
            target = &specific->GetUltimate();
          } else {
            context_.Say(name.source,
                "A generic interface name may not appear in an ACC ROUTINE clause: %s"_err_en_US,
                name.source);
            continue;
          }
        }
        AddRoutineInfoToSymbol(*target, x);
      } else {
        context_.Say(name.source,
            "No function or subroutine declared for '%s'"_err_en_US,
            name.source);
      }
    }
  } else {
    if (currScope().symbol()) {
      AddRoutineInfoToSymbol(*currScope().symbol(), x);
    }
  }
  return true;
}

bool AccAttributeVisitor::Pre(const parser::AccBindClause &x) {
  if (const auto *name{std::get_if<parser::Name>(&x.u)}) {
    if (!ResolveFctName(*name)) {
      context_.Say(name->source,
          "No function or subroutine declared for '%s'"_err_en_US,
          name->source);
    }
  }
  return true;
}

bool AccAttributeVisitor::Pre(const parser::OpenACCCombinedConstruct &x) {
  const auto &beginBlockDir{std::get<parser::AccBeginCombinedDirective>(x.t)};
  const auto &combinedDir{
      std::get<parser::AccCombinedDirective>(beginBlockDir.t)};
  switch (combinedDir.v) {
  case llvm::acc::Directive::ACCD_kernels_loop:
  case llvm::acc::Directive::ACCD_parallel_loop:
  case llvm::acc::Directive::ACCD_serial_loop:
    PushAccContext(x.source, combinedDir.v);
    break;
  default:
    break;
  }
  const auto &clauseList{std::get<parser::AccClauseList>(beginBlockDir.t)};
  SetContextAssociatedLoopLevel(GetAssociatedLoopLevelFromClauses(clauseList));
  const auto &outer{std::get<std::optional<parser::DoConstruct>>(x.t)};
  CheckAssociatedLoop(*outer, HasForceCollapseModifier(clauseList));
  return true;
}

static bool IsLastNameArray(const parser::Designator &designator) {
  const auto &name{GetLastName(designator)};
  const evaluate::DataRef dataRef{*(name.symbol)};
  return common::visit( //
      common::visitors{
          [](const evaluate::SymbolRef &ref) {
            return ref->Rank() > 0 ||
                ref->GetType()->category() == DeclTypeSpec::Numeric;
          },
          [](const evaluate::ArrayRef &aref) {
            return aref.base().IsSymbol() ||
                aref.base().GetComponent().base().Rank() == 0;
          },
          [](const auto &) { return false; },
      },
      dataRef.u);
}

void AccAttributeVisitor::AllowOnlyArrayAndSubArray(
    const parser::AccObjectList &objectList) {
  for (const auto &accObject : objectList.v) {
    common::visit(
        common::visitors{
            [&](const parser::Designator &designator) {
              if (!IsLastNameArray(designator)) {
                context_.Say(designator.source,
                    "Only array element or subarray are allowed in %s directive"_err_en_US,
                    parser::ToUpperCaseLetters(
                        llvm::acc::getOpenACCDirectiveName(
                            GetContext().directive)
                            .str()));
              }
            },
            [&](const auto &name) {
              context_.Say(name.source,
                  "Only array element or subarray are allowed in %s directive"_err_en_US,
                  parser::ToUpperCaseLetters(
                      llvm::acc::getOpenACCDirectiveName(GetContext().directive)
                          .str()));
            },
        },
        accObject.u);
  }
}

void AccAttributeVisitor::DoNotAllowAssumedSizedArray(
    const parser::AccObjectList &objectList) {
  for (const auto &accObject : objectList.v) {
    common::visit(
        common::visitors{
            [&](const parser::Designator &designator) {
              const auto &name{GetLastName(designator)};
              if (name.symbol && semantics::IsAssumedSizeArray(*name.symbol)) {
                context_.Say(designator.source,
                    "Assumed-size dummy arrays may not appear on the %s "
                    "directive"_err_en_US,
                    parser::ToUpperCaseLetters(
                        llvm::acc::getOpenACCDirectiveName(
                            GetContext().directive)
                            .str()));
              }
            },
            [&](const auto &name) {

            },
        },
        accObject.u);
  }
}

void AccAttributeVisitor::AllowOnlyVariable(const parser::AccObject &object) {
  common::visit(
      common::visitors{
          [&](const parser::Designator &designator) {
            const auto &name{GetLastName(designator)};
            if (name.symbol && !semantics::IsVariableName(*name.symbol) &&
                !semantics::IsNamedConstant(*name.symbol)) {
              context_.Say(designator.source,
                  "Only variables are allowed in data clauses on the %s "
                  "directive"_err_en_US,
                  parser::ToUpperCaseLetters(
                      llvm::acc::getOpenACCDirectiveName(GetContext().directive)
                          .str()));
            }
          },
          [&](const auto &name) {},
      },
      object.u);
}

bool AccAttributeVisitor::Pre(const parser::OpenACCWaitConstruct &x) {
  const auto &verbatim{std::get<parser::Verbatim>(x.t)};
  PushAccContext(verbatim.source, llvm::acc::Directive::ACCD_wait);
  return true;
}

bool AccAttributeVisitor::Pre(const parser::OpenACCAtomicConstruct &x) {
  const auto &verbatimSource = common::visit(
      common::visitors{
          [&](const parser::AccAtomicUpdate &atomic) {
            const auto &optVerbatim =
                std::get<std::optional<parser::Verbatim>>(atomic.t);
            return optVerbatim ? optVerbatim->source : x.source;
          },
          [&](const auto &atomic) {
            return std::get<parser::Verbatim>(atomic.t).source;
          },
      },
      x.u);
  PushAccContext(verbatimSource, llvm::acc::Directive::ACCD_atomic);
  return true;
}

bool AccAttributeVisitor::Pre(const parser::OpenACCCacheConstruct &x) {
  const auto &verbatim{std::get<parser::Verbatim>(x.t)};
  PushAccContext(verbatim.source, llvm::acc::Directive::ACCD_cache);
  const auto &objectListWithModifier =
      std::get<parser::AccObjectListWithModifier>(x.t);
  const auto &objectList =
      std::get<Fortran::parser::AccObjectList>(objectListWithModifier.t);

  // 2.10 Cache directive restriction: A var in a cache directive must be a
  // single array element or a simple subarray.
  AllowOnlyArrayAndSubArray(objectList);

  return true;
}

bool AccAttributeVisitor::HasForceCollapseModifier(
    const parser::AccClauseList &x) {
  for (const auto &clause : x.v) {
    if (const auto *collapseClause{
            std::get_if<parser::AccClause::Collapse>(&clause.u)}) {
      const parser::AccCollapseArg &arg = collapseClause->v;
      return std::get<bool>(arg.t);
    }
  }
  return false;
}

std::int64_t AccAttributeVisitor::GetAssociatedLoopLevelFromClauses(
    const parser::AccClauseList &x) {
  std::int64_t collapseLevel{0};
  for (const auto &clause : x.v) {
    if (const auto *collapseClause{
            std::get_if<parser::AccClause::Collapse>(&clause.u)}) {
      const parser::AccCollapseArg &arg = collapseClause->v;
      const auto &collapseValue{std::get<parser::ScalarIntConstantExpr>(arg.t)};
      if (const auto v{EvaluateInt64(context_, collapseValue)}) {
        collapseLevel = *v;
      }
    }
  }

  if (collapseLevel) {
    return collapseLevel;
  }
  return 1; // default is outermost loop
}

void AccAttributeVisitor::CheckAssociatedLoop(
    const parser::DoConstruct &outerDoConstruct, bool forceCollapsed) {
  std::int64_t level{GetContext().associatedLoopLevel};
  if (level <= 0) { // collapse value was negative or 0
    return;
  }

  // Non-standard extension; warn for collapse(N>1) on a DO CONCURRENT.
  if (outerDoConstruct.IsDoConcurrent() && level > 1) {
    context_.Warn(common::UsageWarning::Portability,
        GetContext().directiveSource,
        "COLLAPSE on DO CONCURRENT is non-standard"_warn_en_US);
  }

  const auto getNextDoConstruct =
      [this, forceCollapsed](const parser::Block &block,
          std::int64_t &level) -> const parser::DoConstruct * {
    for (const auto &entry : block) {
      if (const auto *doConstruct = GetDoConstructIf(entry)) {
        return doConstruct;
      } else if (parser::Unwrap<parser::CompilerDirective>(entry)) {
        // It is allowed to have a compiler directive associated with the loop.
        continue;
      } else if (const auto &accLoop{
                     parser::Unwrap<parser::OpenACCLoopConstruct>(entry)}) {
        if (level == 0)
          break;
        const auto &beginDir{
            std::get<parser::AccBeginLoopDirective>(accLoop->t)};
        context_.Say(beginDir.source,
            "LOOP directive not expected in COLLAPSE loop nest"_err_en_US);
        level = 0;
      } else {
        if (!forceCollapsed) {
          break;
        }
      }
    }
    return nullptr;
  };

  // A loop to be collapsed must be the last statement of its enclosing body.
  // Only compiler directives and CONTINUE may follow it.
  const auto hasCodeAfter = [this](const parser::Block &block,
                                const parser::DoConstruct &doConstruct) {
    bool seen{false};
    for (const auto &entry : block) {
      if (seen) {
        if (!parser::Unwrap<parser::CompilerDirective>(entry) &&
            !parser::Unwrap<parser::ContinueStmt>(entry)) {
          return true;
        }
      } else if (GetDoConstructIf(entry) == &doConstruct) {
        seen = true;
      }
    }
    return false;
  };

  auto checkExprHasSymbols = [&](llvm::SmallVector<Symbol *> &ivs,
                                 semantics::UnorderedSymbolSet &symbols) {
    for (auto iv : ivs) {
      if (symbols.count(*iv) != 0) {
        context_.Say(GetContext().directiveSource,
            "Trip count must be computable and invariant"_err_en_US);
      }
    }
  };

  Symbol::Flag flag = Symbol::Flag::AccPrivate;
  llvm::SmallVector<Symbol *> ivs;

  // A REAL lower bound, upper bound, or step is a Fortran extension. An
  // explicit OpenACC loop requires integer controls; diagnosing it here
  // avoids lowering, which aborts while building the default step.
  auto checkRealAccLoopBound = [&](const parser::Expr *expr) {
    if (!expr)
      return;
    if (auto analyzed{semantics::AnalyzeExpr(context_, *expr)}; analyzed &&
        semantics::ExprHasTypeCategory(*analyzed, common::TypeCategory::Real)) {
      context_.Say(expr->source,
          "OpenACC loop bound expression must have INTEGER type"_err_en_US);
    }
  };

  // Iterate the index variables of one DoConstruct, calling fn(name, lower,
  // upper, step) for each: once for a regular do loop, once per control
  // variable for a do concurrent loop.  Null pointers signal a loop without
  // valid bounds (e.g. do while); the level must still be consumed. A DO
  // CONCURRENT step is an integer expression, so it is not passed here.
  auto forEachIndex = [this](const parser::DoConstruct &loop, auto &&fn) {
    if (loop.IsDoConcurrent()) {
      const auto &loopControl{*loop.GetLoopControl()};
      const auto &concurrent{
          std::get<parser::LoopControl::Concurrent>(loopControl.u)};
      const auto &header{std::get<parser::ConcurrentHeader>(concurrent.t)};
      for (const auto &control :
          std::get<std::list<parser::ConcurrentControl>>(header.t)) {
        fn(&std::get<parser::Name>(control.t),
            &parser::UnwrapRef<parser::Expr>(std::get<1>(control.t)),
            &parser::UnwrapRef<parser::Expr>(std::get<2>(control.t)),
            /*step=*/nullptr);
      }
    } else {
      auto bounds{GetLoopBounds(loop)};
      const parser::ScalarExpr *lower{std::get<1>(bounds)};
      const parser::ScalarExpr *upper{std::get<2>(bounds)};
      const parser::ScalarExpr *step{std::get<3>(bounds)};
      fn(std::get<0>(bounds),
          lower ? &parser::UnwrapRef<parser::Expr>(*lower) : nullptr,
          upper ? &parser::UnwrapRef<parser::Expr>(*upper) : nullptr,
          step ? &parser::UnwrapRef<parser::Expr>(*step) : nullptr);
    }
  };

  for (const parser::DoConstruct *loop{&outerDoConstruct}; loop && level > 0;) {
    forEachIndex(*loop,
        [&](const parser::Name *ivName, const parser::Expr *lower,
            const parser::Expr *upper, const parser::Expr *step) {
          if (level <= 0)
            return;
          for (const parser::Expr *bound : {lower, upper, step})
            checkRealAccLoopBound(bound);
          if (ivName && lower && upper) {
            if (auto *symbol{DeclareOrMarkOtherAccessEntity(*ivName, flag)}) {
              if (auto lowerExpr{semantics::AnalyzeExpr(context_, *lower)}) {
                semantics::UnorderedSymbolSet lowerSyms =
                    evaluate::CollectSymbols(*lowerExpr);
                checkExprHasSymbols(ivs, lowerSyms);
              }
              if (auto upperExpr{semantics::AnalyzeExpr(context_, *upper)}) {
                semantics::UnorderedSymbolSet upperSyms =
                    evaluate::CollectSymbols(*upperExpr);
                checkExprHasSymbols(ivs, upperSyms);
              }
              ivs.push_back(symbol);
            }
          }
          --level;
        });

    const auto &block{std::get<parser::Block>(loop->t)};
    loop = getNextDoConstruct(block, level);
    if (loop && level > 0 && !forceCollapsed && hasCodeAfter(block, *loop)) {
      break;
    }
  }

  if (level != 0) {
    context_.Say(GetContext().directiveSource,
        "Not enough %s for COLLAPSE(%jd) clause, found %jd, expected %jd more"_err_en_US,
        forceCollapsed ? "nested loops" : "perfectly nested loops",
        GetContext().associatedLoopLevel,
        GetContext().associatedLoopLevel - level, level);
  }
}

void AccAttributeVisitor::EnsureAllocatableOrPointer(
    const llvm::acc::Clause clause, const parser::AccObjectList &objectList) {
  for (const auto &accObject : objectList.v) {
    common::visit(
        common::visitors{
            [&](const parser::Designator &designator) {
              const auto &lastName{GetLastName(designator)};
              if (!lastName.symbol) {
                // Name resolution failed for this designator and has already
                // emitted an error; there is nothing left to check.
                return;
              }
              if (!IsAllocatableOrObjectPointer(lastName.symbol)) {
                auto &msg{context_.Say(designator.source,
                    "Argument `%s` on the %s clause must be a variable or "
                    "array with the POINTER or ALLOCATABLE attribute"_err_en_US,
                    lastName.symbol->name(),
                    parser::ToUpperCaseLetters(
                        llvm::acc::getOpenACCClauseName(clause).str()))};
                // An ASSOCIATE or SELECT TYPE associate name does not have the
                // POINTER or ALLOCATABLE attribute of its selector
                // (F2023 11.1.3.3); a SELECT RANK associate name does
                // (F2023 11.1.10.3) and is accepted above. Explain the error
                // only when association is its cause, that is, when this
                // check would accept the selector itself.
                const Symbol &ultimate{lastName.symbol->GetUltimate()};
                if (const auto *assoc{
                        ultimate.detailsIf<AssocEntityDetails>()}) {
                  std::optional<evaluate::DataRef> selector{
                      evaluate::ExtractDataRef(assoc->expr())};
                  if (selector &&
                      IsAllocatableOrObjectPointer(
                          &selector->GetLastSymbol())) {
                    // Without an associate-name, the associate entity takes
                    // the selector's name and declaration location, so point
                    // at the clause instead. This compares source positions
                    // on purpose: CharBlock is a StringRef, so `==` would
                    // compare the text, and `associate (p => p)` would then
                    // be taken as unnamed.
                    const Symbol *whole{
                        evaluate::UnwrapWholeSymbolDataRef(*selector)};
                    bool unnamed{whole &&
                        whole->name().begin() == ultimate.name().begin()};
                    msg.Attach(unnamed ? designator.source : ultimate.name(),
                        "`%s` is an associate name and does not have the "
                        "POINTER or ALLOCATABLE attribute of its selector"_because_en_US,
                        ultimate.name());
                  }
                }
              }
            },
            [&](const auto &name) {
              context_.Say(name.source,
                  "Argument on the %s clause must be a variable or "
                  "array with the POINTER or ALLOCATABLE attribute"_err_en_US,
                  parser::ToUpperCaseLetters(
                      llvm::acc::getOpenACCClauseName(clause).str()));
            },
        },
        accObject.u);
  }
}

bool AccAttributeVisitor::Pre(const parser::AccClause::Attach &x) {
  // Restriction - line 1708-1709
  EnsureAllocatableOrPointer(llvm::acc::Clause::ACCC_attach, x.v);
  return true;
}

bool AccAttributeVisitor::Pre(const parser::AccClause::Detach &x) {
  // Restriction - line 1715-1717
  EnsureAllocatableOrPointer(llvm::acc::Clause::ACCC_detach, x.v);
  return true;
}

void AccAttributeVisitor::Post(const parser::AccDefaultClause &x) {
  if (!dirContext_.empty()) {
    switch (x.v) {
    case llvm::acc::DefaultValue::ACC_Default_present:
      SetContextDefaultDSA(Symbol::Flag::AccPresent);
      break;
    case llvm::acc::DefaultValue::ACC_Default_none:
      SetContextDefaultDSA(Symbol::Flag::AccNone);
      break;
    }
  }
}

void AccAttributeVisitor::PushAccContext(
    const parser::CharBlock &source, llvm::acc::Directive dir, Scope &scope) {
  dirContext_.emplace_back(source, dir, scope);
  if (dirContext_.size() > 1) {
    GetContext().defaultDSA = dirContext_[dirContext_.size() - 2].defaultDSA;
  }
}

void AccAttributeVisitor::PushAccContext(
    const parser::CharBlock &source, llvm::acc::Directive dir) {
  PushAccContext(source, dir, context_.FindScope(source));
}

void AccAttributeVisitor::PopAccContext() {
  CHECK(!dirContext_.empty());
  FinalizeAccClauseObjects();
  dirContext_.pop_back();
}

// Complete explicit-clause analysis before body references and implicit loop
// attributes are checked against it.
void AccAttributeVisitor::FinishAccDirectiveHeader() {
  FinalizeAccClauseObjects();
  GetContext().withinConstruct = true;
}

DesignatorPath AccAttributeVisitor::MakeBaseDesignatorPath(
    const Symbol &symbol) {
  DesignatorPath path;
  path.SetBase(NamedEntity{symbol.GetUltimate()});
  return path;
}

bool AccAttributeVisitor::IsObjectWithVisibleDSA(
    const DesignatorPath &reference) const {
  for (std::size_t i{dirContext_.size()}; i != 0; --i) {
    for (const AccDataSharingEntry &entry : dirContext_[i - 1].objectsWithDSA) {
      if (entry.path.MayContain(reference)) {
        return true;
      }
    }
  }
  return false;
}

// Returns true iff symbol qualifies for the pre-OpenACC-3.2 DEFAULT(NONE)
// scalar extension: an intrinsic numeric or logical non-array, non-pointer,
// non-allocatable variable.  Characters, derived types, allocatables, and
// pointers are excluded because their data-sharing semantics under
// DEFAULT(NONE) differ materially from plain scalar copy.
static bool IsAccScalar(const Symbol &symbol) {
  if (IsAllocatable(symbol) || IsPointer(symbol))
    return false;
  const auto *type{symbol.GetType()};
  if (!type)
    return false;
  auto cat{type->category()};
  if (cat != Fortran::semantics::DeclTypeSpec::Category::Numeric &&
      cat != Fortran::semantics::DeclTypeSpec::Category::Logical)
    return false;
  const auto *det{symbol.detailsIf<ObjectEntityDetails>()};
  return det && !det->IsArray();
}

void AccAttributeVisitor::AdjustAccSymbolReference(const parser::Name &name) {
  if (!name.symbol || !WithinConstruct()) {
    return;
  }
  const Symbol &symbol{name.symbol->GetUltimate()};
  if (symbol.owner().IsDerivedType() || symbol.has<ProcEntityDetails>() ||
      symbol.has<SubprogramDetails>() || symbol.has<AssocEntityDetails>() ||
      symbol.has<MiscDetails>()) {
    return;
  }
  if (Symbol *found{currScope().FindSymbol(name.source)};
      found && &symbol != found) {
    // Don't "adjust" a name that resolution already bound to a construct
    // entity declared within this region: a DO CONCURRENT or FORALL
    // index-name (Forall scope) or an entity declared in a nested BLOCK
    // construct (BlockConstruct scope). currScope() here does not descend
    // into those construct scopes, so FindSymbol instead resolves to a
    // like-named variable in an enclosing scope. Rebinding to it would
    // make the construct entity alias the enclosing variable and, e.g.,
    // trip the DO-variable redefinition check when that enclosing
    // variable is an active DO index.
    if (DoesScopeContain(&currScope(), symbol)) {
      return;
    }
    // Adjust the symbol within the region.
    // TODO: why didn't name resolution set the right name originally?
    name.symbol = found;
  }
}

void AccAttributeVisitor::CheckAccDefaultNoneReference(
    const parser::Name &name, DesignatorPath designator) {
  if (name.symbol && WithinConstruct()) {
    const Symbol &symbol{name.symbol->GetUltimate()};
    if (!symbol.owner().IsDerivedType() && !symbol.has<ProcEntityDetails>() &&
        !symbol.has<SubprogramDetails>() &&
        !IsObjectWithVisibleDSA(designator) &&
        !symbol.has<AssocEntityDetails>() && !symbol.has<MiscDetails>()) {
      if (Symbol * found{currScope().FindSymbol(name.source)}) {
        if (&symbol != found) {
          AdjustAccSymbolReference(name);
        } else if (GetContext().defaultDSA == Symbol::Flag::AccNone) {
          // 2.5.14. Pre-OpenACC-3.2 behavior: implicit scalars warn instead of
          // error unless strict mode is enabled.
          if (IsAccScalar(symbol) &&
              !context_.IsEnabled(
                  common::LanguageFeature::OpenAccDefaultNoneScalarsStrict)) {
            context_.Warn(
                common::LanguageFeature::OpenAccDefaultNoneScalarsStrict,
                name.source,
                "OpenACC DEFAULT(NONE) ignored for scalar '%s' (%s)"_warn_en_US,
                symbol.name(),
                context_.openAccDefaultNoneScalarsStrictDisableOption());
          } else {
            context_.Say(name.source,
                "The DEFAULT(NONE) clause requires that '%s' must be listed in a data-mapping clause"_err_en_US,
                symbol.name());
          }
        }
      } else {
        // TODO: assertion here?  or clear name.symbol?
      }
    }
  }
}

bool AccAttributeVisitor::Pre(const parser::Expr &) {
  enterExpressionLikeContext();
  return true;
}

template <typename A>
void AccAttributeVisitor::CheckAccDefaultNoneReferenceIn(const A &x) {
  // A reference whose structural path cannot be built (a substring, a
  // coindexed object, an unanalyzable subscript) is still a reference to its
  // base object, so check that rather than skipping the reference.
  if (const auto *designator{
          std::get_if<common::Indirection<parser::Designator>>(&x.u)}) {
    const parser::Name &name{parser::GetFirstName(designator->value())};
    std::optional<DesignatorPath> designatorPath{
        GetDesignatorPath(context_, designator->value())};
    if (!designatorPath && name.symbol) {
      designatorPath = MakeBaseDesignatorPath(*name.symbol);
    }
    if (designatorPath) {
      CheckAccDefaultNoneReference(name, std::move(*designatorPath));
    }
  } else if (const auto *functionReference{
                 std::get_if<common::Indirection<parser::FunctionReference>>(
                     &x.u)}) {
    const parser::Name &name{parser::GetFirstName(functionReference->value())};
    if (WithinConstruct() && GetContext().defaultDSA == Symbol::Flag::AccNone &&
        name.symbol && name.symbol->has<ObjectEntityDetails>()) {
      std::optional<DesignatorPath> designatorPath{
          GetDesignatorPath(context_, functionReference->value())};
      CheckAccDefaultNoneReference(name,
          designatorPath ? std::move(*designatorPath)
                         : MakeBaseDesignatorPath(*name.symbol));
    }
  }
}

void AccAttributeVisitor::Post(const parser::Expr &expr) {
  exitExpressionLikeContext();
  CheckAccDefaultNoneReferenceIn(expr);
}

bool AccAttributeVisitor::Pre(const parser::Variable &) {
  enterExpressionLikeContext();
  return true;
}

void AccAttributeVisitor::Post(const parser::Variable &variable) {
  exitExpressionLikeContext();
  CheckAccDefaultNoneReferenceIn(variable);
}

bool AccAttributeVisitor::Pre(const parser::ArrayElement &) {
  enterExpressionLikeContext();
  return true;
}

void AccAttributeVisitor::Post(const parser::ArrayElement &arrayElement) {
  exitExpressionLikeContext();
  const parser::Name &name{parser::GetFirstName(arrayElement.Base())};
  std::optional<DesignatorPath> path{GetDesignatorPath(context_, arrayElement)};
  if (!path && name.symbol) {
    path = MakeBaseDesignatorPath(*name.symbol);
  }
  if (path) {
    CheckAccDefaultNoneReference(name, std::move(*path));
  }
}

void AccAttributeVisitor::Post(const parser::Name &name) {
  AdjustAccSymbolReference(name);
  // A Name reached outside any Expr, Variable, or ArrayElement is a
  // whole-object reference that no path-aware handler covers -- for instance
  // the object of an ALLOCATE, DEALLOCATE, or NULLIFY, or the pointer of a
  // pointer assignment. Its resolved name is an exact base-only path.
  if (!inExpressionLikeContext()) {
    if (name.symbol) {
      CheckAccDefaultNoneReference(name, MakeBaseDesignatorPath(*name.symbol));
    }
  }
}

Symbol *AccAttributeVisitor::ResolveAccCommonBlockName(
    const parser::Name *name) {
  if (name) {
    if (Symbol *
        cb{GetContext().scope.FindCommonBlockInVisibleScopes(name->source)}) {
      name->symbol = cb;
      return cb;
    }
  }
  return nullptr;
}

void AccAttributeVisitor::AddUseDeviceObject(
    const Symbol &object, const parser::Name &name) {
  if (!useDeviceObjects_.insert(object).second) {
    context_.Say(name.source,
        "'%s' appears in more than one USE_DEVICE clause on the same HOST_DATA directive"_err_en_US,
        name.ToString());
  }
}

void AccAttributeVisitor::ResolveAccObjectList(
    const parser::AccObjectList &accObjectList, Symbol::Flag accFlag) {
  for (const auto &accObject : accObjectList.v) {
    AllowOnlyVariable(accObject);
    ResolveAccObject(accObject, accFlag);
  }
}

static bool ContainsStructureComponent(const parser::DataRef &dataRef) {
  return common::visit(
      common::visitors{
          [](const parser::Name &) { return false; },
          [](const common::Indirection<parser::StructureComponent> &) {
            return true;
          },
          [](const common::Indirection<parser::ArrayElement> &arrayElement) {
            return ContainsStructureComponent(arrayElement.value().Base());
          },
          [](const common::Indirection<parser::CoindexedNamedObject>
                  &coindexed) {
            return ContainsStructureComponent(
                std::get<parser::DataRef>(coindexed.value().t));
          },
      },
      dataRef.u);
}

static bool ContainsStructureComponent(const parser::Designator &designator) {
  return common::visit(common::visitors{
                           [](const parser::DataRef &dataRef) {
                             return ContainsStructureComponent(dataRef);
                           },
                           [](const parser::Substring &substring) {
                             return ContainsStructureComponent(
                                 std::get<parser::DataRef>(substring.t));
                           },
                       },
      designator.u);
}

static bool IsOpenACCDeviceMappingFlag(Symbol::Flag flag) {
  switch (flag) {
  case Symbol::Flag::AccCopy:
  case Symbol::Flag::AccCopyIn:
  case Symbol::Flag::AccCopyInReadOnly:
  case Symbol::Flag::AccCopyOut:
  case Symbol::Flag::AccCreate:
  case Symbol::Flag::AccPresent:
  case Symbol::Flag::AccDevicePtr:
    return true;
  default:
    return false;
  }
}

bool AccAttributeVisitor::DiagnoseUnsupportedAccClauseDesignator(
    const parser::Designator &designator) {
  // Do not diagnose a syntactically unsupported object until it has been
  // semantically resolved; otherwise an unresolved name or component should
  // receive its ordinary Fortran diagnostic instead.
  if (!AnalyzeExpr(context_, designator)) {
    return false;
  }
  if (std::holds_alternative<parser::Substring>(designator.u)) {
    context_.Say(designator.source,
        "Substrings are not allowed on OpenACC directives or clauses"_err_en_US);
    return true;
  }
  if (const auto *dataRef{std::get_if<parser::DataRef>(&designator.u)};
      dataRef &&
      std::holds_alternative<common::Indirection<parser::CoindexedNamedObject>>(
          dataRef->u)) {
    context_.Say(designator.source,
        "Coindexed objects are not allowed on OpenACC directives or clauses"_err_en_US);
    return true;
  }
  return false;
}

void AccAttributeVisitor::ResolveAccObject(
    const parser::AccObject &accObject, Symbol::Flag accFlag) {
  common::visit(
      common::visitors{
          [&](const parser::Designator &designator) {
            // Form an exact structural path for a non-bare designator. If it
            // cannot be represented, diagnose a resolved unsupported
            // designator; an unresolved or otherwise invalid designator is not
            // registered.
            const bool isBareName{
                parser::GetDesignatorNameIfDataRef(designator) != nullptr};
            DesignatorPath designatorPath;
            bool canCheckMultipleAppearances{isBareName};
            if (!isBareName) {
              if (std::optional<DesignatorPath> path{
                      GetDesignatorPath(context_, designator)}) {
                designatorPath = std::move(*path);
                canCheckMultipleAppearances = true;
              }
              if (DiagnoseUnsupportedAccClauseDesignator(designator)) {
                return;
              }
            }
            if (ContainsStructureComponent(designator)) {
              // Register only the complete component path and do not mark the
              // base entity: a component clause does not cover every reference
              // to its base, and ACC_DECLARE flags apply to whole entities.
              if (canCheckMultipleAppearances) {
                const parser::Name &baseName{parser::GetFirstName(designator)};
                if (baseName.symbol && !designatorPath.empty()) {
                  RecordAccClauseObject(
                      accFlag, std::move(designatorPath), &accObject);
                }
              }
              return;
            }
            // GetFirstName extracts the base symbol from both bare data
            // references and array sections, unifying DSA registration so
            // that DEFAULT(NONE) checking does not spuriously flag variables
            // that are explicitly listed in a data clause as array sections.
            // TODO: Multiple array sections of the same array with different
            // data mapping attributes is not currently supported.
            const parser::Name &baseName{parser::GetFirstName(designator)};
            if (auto *symbol{
                    DeclareOrMarkOtherAccessEntity(baseName, accFlag)}) {
              if (isBareName) {
                designatorPath = MakeBaseDesignatorPath(*symbol);
              }
              if (GetContext().directive == llvm::acc::Directive::ACCD_data &&
                  IsOpenACCDeviceMappingFlag(accFlag)) {
                currScope().AddOpenACCMappedSymbol(*symbol);
                context_.NoteOpenACCDataMapping();
              }
              if (canCheckMultipleAppearances && !designatorPath.empty()) {
                RecordAccClauseObject(
                    accFlag, std::move(designatorPath), &accObject);
              }
            }
          },
          [&](const parser::Name &name) { // common block
            if (auto *symbol{ResolveAccCommonBlockName(&name)}) {
              RecordAccClauseObject(
                  accFlag, MakeBaseDesignatorPath(*symbol), &accObject);
              // Members of a named COMMON listed in a data clause are not
              // recorded as device-mapped. Lowering does not create an
              // alternate device binding for them, so CUDA generic resolution
              // must not select a DEVICE specific. A member listed as a
              // designator is handled in the branch above.
              for (auto &object : symbol->get<CommonBlockDetails>().objects()) {
                if (auto *resolvedObject{
                        DeclareOrMarkOtherAccessEntity(*object, accFlag)}) {
                  RecordAccVisibleObject(accFlag,
                      MakeBaseDesignatorPath(*resolvedObject), &accObject);
                }
              }
            } else {
              context_.Say(name.source,
                  "Could not find COMMON block '%s' used in OpenACC directive"_err_en_US,
                  name.ToString());
            }
          },
      },
      accObject.u);
}

Symbol *AccAttributeVisitor::DeclareOrMarkOtherAccessEntity(
    const parser::Name &name, Symbol::Flag accFlag) {
  if (name.symbol) {
    return DeclareOrMarkOtherAccessEntity(*name.symbol, accFlag);
  } else {
    return nullptr;
  }
}

Symbol *AccAttributeVisitor::DeclareOrMarkOtherAccessEntity(
    Symbol &object, Symbol::Flag accFlag) {
  if (accFlagsRequireMark.test(accFlag)) {
    if (GetContext().directive == llvm::acc::ACCD_declare) {
      object.set(Symbol::Flag::AccDeclare);
      object.set(accFlag);
      if (IsAllocatableOrObjectPointer(&object))
        object.set(Symbol::Flag::AccDeclareAction);
    }
  }
  return &object;
}

// DesignatorPath::Compare describes the relation between the selected parts of
// objects, not whether OpenACC permits them in data-sharing clauses. For
// example, a(1:5) and a(6:10) are Disjoint, but both select parts of the same
// data-sharing entity and must still be checked for the multiple-appearance
// restriction. Ignore array selectors here while retaining the base and
// component symbols: sections of a%x identify the same entity, whereas a%x and
// a%y do not. Keep this OpenACC policy separate from Compare. Making Compare
// report overlap for disjoint sections would lose its structural meaning for
// other callers and would conflate overlap diagnostics with the different-part
// diagnostic here. Finalization also needs the actual equality and containment
// relations to prune redundant same-kind objects before checking the surviving
// objects for conflicts.
static bool HaveSameAccDataSharingEntity(
    const DesignatorPath &x, const DesignatorPath &y) {
  if (x.base().has_value() != y.base().has_value() ||
      (x.base() && !(*x.base() == *y.base()))) {
    return false;
  }
  auto xIter{x.parts().begin()};
  auto yIter{y.parts().begin()};
  while (true) {
    while (xIter != x.parts().end() && !xIter->symbol) {
      ++xIter;
    }
    while (yIter != y.parts().end() && !yIter->symbol) {
      ++yIter;
    }
    if (xIter == x.parts().end() || yIter == y.parts().end()) {
      return xIter == x.parts().end() && yIter == y.parts().end();
    }
    if (xIter->symbol != yIter->symbol) {
      return false;
    }
    ++xIter;
    ++yIter;
  }
}

// Register coverage for body-reference checks without adding a clause-conflict
// candidate. For example, a COMMON clause makes each member visible, but the
// whole-block path represents the clause in conflict analysis.
void AccAttributeVisitor::RecordAccVisibleObject(Symbol::Flag accFlag,
    DesignatorPath designator, const parser::AccObject *occurrence) {
  if (designator.empty()) {
    return;
  }
  GetContext().objectsWithDSA.push_back(
      AccDataSharingEntry{std::move(designator), accFlag, occurrence});
}

// Collect candidates without comparing them yet: a later containing object can
// make earlier sections redundant and change which conflicts need diagnosing.
void AccAttributeVisitor::RecordAccClauseObject(Symbol::Flag accFlag,
    DesignatorPath designator, const parser::AccObject *occurrence) {
  if (designator.empty()) {
    return;
  }
  GetContext().clauseObjects.push_back(
      AccDataSharingEntry{designator, accFlag, occurrence});
  RecordAccVisibleObject(accFlag, std::move(designator), occurrence);
}

// Diagnose an object that conflicts with an earlier object of the same
// directive. Objects of the same kind that are equal, or contained in one
// another, are not conflicts and are not reported here.
void AccAttributeVisitor::DiagnoseAccDataSharingConflict(
    parser::CharBlock source, const AccDataSharingEntry &previous,
    Symbol::Flag flag, DesignatorRelation relation) {
  auto emitError{[&](const parser::MessageFixedText &text) {
    auto &message{context_.Say(source, text, source.ToString())};
    if (previous.occurrence) {
      message.Attach(parser::FindSourceLocation(*previous.occurrence),
          "previous data-sharing object appears here"_en_US);
    }
  }};
  if (previous.flag != flag || flag == Symbol::Flag::AccReduction) {
    emitError(
        "'%s' appears in more than one data-sharing clause on the same OpenACC directive"_err_en_US);
  } else if (relation == DesignatorRelation::Overlaps) {
    emitError(
        "'%s' overlaps another object in the same kind of data-sharing clause on the same OpenACC directive"_err_en_US);
  } else if (relation == DesignatorRelation::Disjoint) {
    // Disjoint also stands for parts that cannot be compared, so do not claim
    // that the two parts are separate. Lowering binds the region to a single
    // operand per object, so it cannot yet represent more than one part.
    emitError(
        "multiple parts of the same object in the same kind of data-sharing clause on an OpenACC directive, as in '%s'"_todo_en_US);
  }
}

// Analyze the complete header in two phases: prune redundant same-kind objects,
// then diagnose conflicts among survivors. Mark removed source occurrences so
// lowering also ignores them. The guard permits both header completion and
// context teardown to call this without repeating diagnostics.
//
// Both phases compare every pair of clause objects, and a comparison can
// compare whole subscript expressions, so the cost is quadratic in the number
// of objects on one directive. That is negligible for ordinary clause lists,
// but a list of thousands of objects (for example private(...) naming several
// thousand scalars) is noticeably slow. Comparing only objects that share a
// base symbol or COMMON block would remove most of that cost.
void AccAttributeVisitor::FinalizeAccClauseObjects() {
  AccDirContext &context{GetContext()};
  if (context.clauseObjectsFinalized) {
    return;
  }
  context.clauseObjectsFinalized = true;

  std::vector<AccDataSharingEntry> &clauseObjects{context.clauseObjects};
  const std::size_t count{clauseObjects.size()};
  std::vector<std::optional<DesignatorRelation>> redundant(count);

  // First find objects made redundant by an equal or containing object with
  // the same data-sharing attribute. This pass sees the complete directive,
  // so a later whole-object occurrence can subsume earlier unknown sections
  // before those sections are compared with one another.
  //
  // A contained object is dropped from lowering together with its own operand.
  // For a POINTER member of a COMMON block listed beside the whole block, that
  // means the member is copied with the block's bytes, as a copy of the pointer
  // association, instead of through a separate operand for the pointer.
  for (std::size_t i{0}; i < count; ++i) {
    const AccDataSharingEntry &entry{clauseObjects[i]};
    if (!entry.occurrence || !dataSharingAttributeFlags.test(entry.flag) ||
        entry.flag == Symbol::Flag::AccReduction) {
      continue;
    }
    for (std::size_t j{0}; j < count; ++j) {
      if (i == j || entry.flag != clauseObjects[j].flag) {
        continue;
      }
      DesignatorRelation relation{entry.path.Compare(clauseObjects[j].path)};
      if (relation == DesignatorRelation::ContainedBy) {
        redundant[i] = relation;
        break;
      }
      if (relation == DesignatorRelation::Equal && j < i) {
        redundant[i] = relation;
      }
    }
  }

  std::vector<AccDataSharingEntry> survivors;
  for (std::size_t i{0}; i < count; ++i) {
    if (!redundant[i]) {
      survivors.push_back(std::move(clauseObjects[i]));
      continue;
    }
    const AccDataSharingEntry &entry{clauseObjects[i]};
    const parser::CharBlock source{
        parser::FindSourceLocation(DEREF(entry.occurrence))};
    if (*redundant[i] == DesignatorRelation::Equal) {
      context_.Warn(common::UsageWarning::OpenAccUsage, source,
          "'%s' appears more than once in the same kind of data-sharing clause on an OpenACC directive; duplicate ignored"_warn_en_US,
          source.ToString());
    } else {
      context_.Warn(common::UsageWarning::OpenAccUsage, source,
          "'%s' is contained in another object in the same kind of data-sharing clause on an OpenACC directive; contained object ignored"_warn_en_US,
          source.ToString());
    }
    context_.MarkAccObjectDuplicate(entry.occurrence);
  }
  clauseObjects = std::move(survivors);
  llvm::erase_if(context.objectsWithDSA, [&](const AccDataSharingEntry &entry) {
    return entry.occurrence && context_.IsAccObjectDuplicate(entry.occurrence);
  });

  // Diagnose only the maximal surviving paths. Any pair that was rendered
  // harmless by a containing occurrence has already been removed above.
  for (std::size_t i{0}; i < clauseObjects.size(); ++i) {
    const AccDataSharingEntry &entry{clauseObjects[i]};
    if (!dataSharingAttributeFlags.test(entry.flag)) {
      continue;
    }
    for (std::size_t j{0}; j < i; ++j) {
      const AccDataSharingEntry &previous{clauseObjects[j]};
      if (!dataSharingAttributeFlags.test(previous.flag)) {
        continue;
      }
      DesignatorRelation relation{previous.path.Compare(entry.path)};
      if (relation == DesignatorRelation::Disjoint &&
          !HaveSameAccDataSharingEntity(previous.path, entry.path)) {
        continue;
      }

      // TODO: Record the reduction operator in AccDataSharingEntry so
      // compatible reductions can use ordinary same-kind duplicate handling.
      // Also handle private/reduction interactions on loop constructs.
      DiagnoseAccDataSharingConflict(
          parser::FindSourceLocation(DEREF(entry.occurrence)), previous,
          entry.flag, relation);
      break;
    }
  }
}

// Check implicit attributes against finalized clauses. New implicit entries
// have no source occurrence: they participate in consistency and visibility
// checks, but cannot be marked as removable clause objects.
void AccAttributeVisitor::CheckImplicitClauseConsistencyInCurrentConstruct(
    const parser::Name &name, Symbol::Flag accFlag, DesignatorPath designator) {
  if (designator.empty()) {
    return;
  }
  CHECK(GetContext().clauseObjectsFinalized);
  for (const AccDataSharingEntry &entry : GetContext().clauseObjects) {
    DesignatorRelation relation{entry.path.Compare(designator)};
    if (relation == DesignatorRelation::Disjoint &&
        !HaveSameAccDataSharingEntity(entry.path, designator)) {
      continue;
    }
    if (!(dataSharingAttributeFlags.test(entry.flag) &&
            dataSharingAttributeFlags.test(accFlag))) {
      continue;
    }
    DiagnoseAccDataSharingConflict(name.source, entry, accFlag, relation);
    return;
  }
  GetContext().clauseObjects.push_back(
      AccDataSharingEntry{designator, accFlag, nullptr});
  RecordAccVisibleObject(accFlag, std::move(designator), nullptr);
}

#ifndef NDEBUG

#define DEBUG_TYPE "omp"

static llvm::raw_ostream &operator<<(
    llvm::raw_ostream &os, const Symbol::Flags &flags);

namespace dbg {
static void DumpAssocSymbols(llvm::raw_ostream &os, const Symbol &sym);
static std::string ScopeSourcePos(const Fortran::semantics::Scope &scope);
} // namespace dbg

#endif

static const parser::Name &GetIoImpliedDoIndex(
    const parser::IoImpliedDoControl &control) {
  return parser::UnwrapRef<parser::Name>(control.Name());
}

static bool IsTargetCaptureImplicitlyFirstprivatizeable(const Symbol &symbol,
    const Symbol::Flags &dsa, const Symbol::Flags &dataSharingAttributeFlags,
    const Symbol::Flags &dataMappingAttributeFlags,
    std::map<parser::OmpVariableCategory::Value,
        parser::OmpDefaultmapClause::ImplicitBehavior>
        defaultMap) {
  // If a Defaultmap clause is present for the current target scope, and it has
  // specified behaviour other than Firstprivate for scalars then we exit early,
  // as it overrides the implicit Firstprivatization of scalars OpenMP rule.
  if (!defaultMap.empty()) {
    if (llvm::is_contained(
            defaultMap, parser::OmpVariableCategory::Value::All) &&
        defaultMap[parser::OmpVariableCategory::Value::All] !=
            parser::OmpDefaultmapClause::ImplicitBehavior::Firstprivate) {
      return false;
    }

    if (llvm::is_contained(
            defaultMap, parser::OmpVariableCategory::Value::Scalar) &&
        defaultMap[parser::OmpVariableCategory::Value::Scalar] !=
            parser::OmpDefaultmapClause::ImplicitBehavior::Firstprivate) {
      return false;
    }
  }

  auto checkSymbol = [&](const Symbol &checkSym) {
    // if we're associated with any other flags we skip implicit privitization
    // for now. If we're an allocatable, pointer or declare target, we're not
    // implicitly firstprivitizeable under OpenMP restrictions.
    // TODO: Relax restriction as we progress privitization and further
    // investigate the flags we can intermix with.
    if (!(dsa & (dataSharingAttributeFlags | dataMappingAttributeFlags))
            .none() ||
        !checkSym.flags().none() || IsAssumedShape(checkSym) ||
        semantics::IsAllocatableOrPointer(checkSym)) {
      return false;
    }

    // It is default firstprivatizeable as far as the OpenMP specification is
    // concerned if it is a non-array scalar type that has been implicitly
    // captured in a target region
    const auto *type{checkSym.GetType()};
    if ((!checkSym.GetShape() || checkSym.GetShape()->empty()) &&
        (type->category() ==
                Fortran::semantics::DeclTypeSpec::Category::Numeric ||
            type->category() ==
                Fortran::semantics::DeclTypeSpec::Category::Logical ||
            type->category() ==
                Fortran::semantics::DeclTypeSpec::Category::Character)) {
      return true;
    }
    return false;
  };

  return common::visit(
      common::visitors{
          [&](const UseDetails &x) -> bool { return checkSymbol(x.symbol()); },
          [&](const HostAssocDetails &x) -> bool {
            return checkSymbol(x.symbol());
          },
          [&](const auto &) -> bool { return checkSymbol(symbol); },
      },
      symbol.details());
}

static bool IsOpenMPPointer(const Symbol &symbol) {
  if (IsPointer(symbol) || IsBuiltinCPtr(symbol))
    return true;
  return false;
}

static bool IsOpenMPAggregate(const Symbol &symbol) {
  if (IsAllocatable(symbol) || IsOpenMPPointer(symbol))
    return false;

  const auto *type{symbol.GetType()};
  // Symbols without a declared type (e.g. a derived-type name) are not
  // variables and belong to no defaultmap category.
  if (!type)
    return false;
  // OpenMP categorizes Fortran characters as aggregates.
  if (type->category() == Fortran::semantics::DeclTypeSpec::Category::Character)
    return true;

  if (const auto *det{symbol.GetUltimate()
              .detailsIf<Fortran::semantics::ObjectEntityDetails>()})
    if (det->IsArray())
      return true;

  if (type->AsDerived())
    return true;

  if (IsDeferredShape(symbol) || IsAssumedRank(symbol) ||
      IsAssumedShape(symbol))
    return true;
  return false;
}

static bool IsOpenMPScalar(const Symbol &symbol) {
  if (IsOpenMPAggregate(symbol) || IsOpenMPPointer(symbol) ||
      IsAllocatable(symbol))
    return false;
  const auto *type{symbol.GetType()};
  if (!type)
    return false;
  if ((!symbol.GetShape() || symbol.GetShape()->empty()) &&
      (type->category() ==
              Fortran::semantics::DeclTypeSpec::Category::Numeric ||
          type->category() ==
              Fortran::semantics::DeclTypeSpec::Category::Logical))
    return true;
  return false;
}

static bool DefaultMapCategoryMatchesSymbol(
    parser::OmpVariableCategory::Value category, const Symbol &symbol) {
  using VarCat = parser::OmpVariableCategory::Value;
  switch (category) {
  case VarCat::Scalar:
    return IsOpenMPScalar(symbol);
  case VarCat::Allocatable:
    return IsAllocatable(symbol);
  case VarCat::Aggregate:
    return IsOpenMPAggregate(symbol);
  case VarCat::Pointer:
    return IsOpenMPPointer(symbol);
  case VarCat::All:
    return true;
  }
  return false;
}

/// True if either symbol is in a namelist or some other symbol in the same
/// equivalence set as symbol is in a namelist.
static bool SymbolOrEquivalentIsInNamelist(const Symbol &symbol) {
  auto isInNamelist{[](const Symbol &sym) {
    const Symbol &ultimate{sym.GetUltimate()};
    return ultimate.test(Symbol::Flag::InNamelist);
  }};

  const EquivalenceSet *eqv{FindEquivalenceSet(symbol)};
  if (!eqv) {
    return isInNamelist(symbol);
  }

  return llvm::any_of(*eqv, [isInNamelist](const EquivalenceObject &obj) {
    return isInNamelist(obj.symbol);
  });
}

static bool WithMultipleAppearancesOmpException(
    const Symbol &symbol, Symbol::Flag flag) {
  return (flag == Symbol::Flag::OmpFirstPrivate &&
             symbol.test(Symbol::Flag::OmpLastPrivate)) ||
      (flag == Symbol::Flag::OmpLastPrivate &&
          symbol.test(Symbol::Flag::OmpFirstPrivate));
}

static bool IsSymbolThreadprivate(const Symbol &symbol) {
  const Symbol &ultimate{symbol.GetUltimate()};

  return ultimate.test(Symbol::Flag::OmpThreadprivate);
}

static bool IsSymbolPrivate(const Symbol &symbol) {
  LLVM_DEBUG(llvm::dbgs() << "IsSymbolPrivate(" << symbol.name() << "):\n");
  LLVM_DEBUG(dbg::DumpAssocSymbols(llvm::dbgs(), symbol));

  if (Symbol::Flags dsa{GetSymbolDSA(symbol)}; dsa.any()) {
    if (dsa.test(Symbol::Flag::OmpShared)) {
      return false;
    }
    return true;
  }

  // A symbol that has not gone through constructs that may privatize the
  // original symbol may be predetermined as private.
  // (OMP 5.2 5.1.1 - Variables Referenced in a Construct)
  if (symbol == symbol.GetUltimate()) {
    switch (symbol.owner().kind()) {
    case Scope::Kind::MainProgram:
    case Scope::Kind::Subprogram:
    case Scope::Kind::BlockConstruct:
      return !symbol.attrs().test(Attr::SAVE) &&
          !symbol.attrs().test(Attr::PARAMETER) && !IsAssumedShape(symbol) &&
          !symbol.flags().test(Symbol::Flag::InCommonBlock);
    default:
      return false;
    }
  }
  return false;
}

bool OmpAttributeVisitor::HasStaticStorageDuration(const Symbol &symbol) {
  auto &ultSym = symbol.GetUltimate();
  return IsSaved(ultSym) ||
      // Referenced in a common block
      ultSym.flags().test(Symbol::Flag::InCommonBlock);
}

const Symbol &OmpAttributeVisitor::GetStorageOwner(const Symbol &symbol) {
  static auto getParent = [](const Symbol *s) -> const Symbol * {
    if (auto *details{s->detailsIf<UseDetails>()}) {
      return &details->symbol();
    } else if (auto *details{s->detailsIf<HostAssocDetails>()}) {
      return &details->symbol();
    } else {
      return nullptr;
    }
  };
  static auto isPrivate = [](const Symbol &symbol) {
    static const Symbol::Flags privatizing{Symbol::Flag::OmpPrivate,
        Symbol::Flag::OmpFirstPrivate, Symbol::Flag::OmpLastPrivate,
        Symbol::Flag::OmpLinear};
    return (symbol.flags() & privatizing).any();
  };

  const Symbol *sym = &symbol;
  while (true) {
    if (isPrivate(*sym)) {
      return *sym;
    }
    if (const Symbol *parent{getParent(sym)}) {
      sym = parent;
    } else {
      return *sym;
    }
  }
  llvm_unreachable("Error while looking for storage owning symbol");
}

bool OmpAttributeVisitor::IsLocalInsideScope(
    const Symbol &symbol, const Scope &scope) {
  // A symbol that is marked with a DSA will be cloned in the construct
  // scope and marked as host-associated. This applies to privatized symbols
  // as well even though they will have their own storage. They should be
  // considered local regardless of the status of the original symbol.
  const Symbol &actual{GetStorageOwner(symbol)};
  return actual.owner() != scope && scope.Contains(actual.owner());
}

bool OmpAttributeVisitor::Pre(const parser::SpecificationPart &) {
  partStack_.push_back(PartKind::SpecificationPart);
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::ExecutionPart &) {
  partStack_.push_back(PartKind::ExecutionPart);
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::StmtFunctionStmt &x) {
  const auto &parsedExpr{std::get<parser::Scalar<parser::Expr>>(x.t)};
  if (const auto *expr{GetExpr(context_, parsedExpr)}) {
    for (const Symbol &symbol : evaluate::CollectSymbols(*expr)) {
      if (!IsStmtFunctionDummy(symbol)) {
        stmtFunctionExprSymbols_.insert(symbol.GetUltimate());
      }
    }
  }
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::UseStmt &x) {
  if (x.moduleName.symbol) {
    Scope &thisScope{context_.FindScope(x.moduleName.source)};
    const auto version{context_.langOptions().getOpenMPVersion()};
    if (version == 51 || version == 52) {
      Scope &programUnit{const_cast<Scope &>(omp::GetProgramUnit(thisScope))};
      if (auto *symbol{const_cast<Symbol *>(programUnit.symbol())}) {
        if (const auto *moduleDetails{
                x.moduleName.symbol->detailsIf<ModuleDetails>()}) {
          common::visit(
              [&](auto &details) {
                if constexpr (std::is_convertible_v<decltype(details),
                                  WithOmpDeclarative &>) {
                  details.set_version(version);
                  details.set_ompAssumes(
                      details.ompAssumes() | moduleDetails->ompAssumes());
                  for (llvm::omp::Directive directive :
                      moduleDetails->ompAssumesAbsent()) {
                    details.add_ompAssumesAbsent(directive);
                  }
                }
              },
              symbol->details());
        }
      }
    }
    common::visit(
        [&](auto &&details) {
          if constexpr (std::is_convertible_v<decltype(details),
                            const WithOmpDeclarative &>) {
            AddOmpRequiresToScope(thisScope, details.ompRequires(),
                details.ompAtomicDefaultMemOrder());
          }
        },
        x.moduleName.symbol->details());
  }
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OmpStylizedDeclaration &x) {
  static llvm::StringMap<Symbol::Flag> map{
      {"omp_in", Symbol::Flag::OmpInVar},
      {"omp_orig", Symbol::Flag::OmpOrigVar},
      {"omp_out", Symbol::Flag::OmpOutVar},
      {"omp_priv", Symbol::Flag::OmpPrivVar},
  };
  if (auto &name{std::get<parser::ObjectName>(x.var.t)}; name.symbol) {
    if (auto found{map.find(name.ToString())}; found != map.end()) {
      ResolveOmp(*name.symbol, found->second,
          const_cast<Scope &>(name.symbol->owner()));
    }
  }
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpMetadirectiveDirective &x) {
  PushContext(x.v.source, llvm::omp::Directive::OMPD_metadirective);
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OmpBlockConstruct &x) {
  const parser::OmpDirectiveSpecification &dirSpec{x.BeginDir()};
  llvm::omp::Directive dirId{dirSpec.DirId()};
  PushContext(dirSpec.source, dirId);
  ClearDataSharingAttributeObjects();
  return true;
}

void OmpAttributeVisitor::Post(const parser::OmpBlockConstruct &x) {
  PopContext();
}

void OmpAttributeVisitor::Post(const parser::OmpBeginDirective &x) {
  GetContext().withinConstruct = true;
}

bool OmpAttributeVisitor::Pre(const parser::OmpGroupprivateDirective &x) {
  PushContext(x.source, llvm::omp::Directive::OMPD_groupprivate);
  for (const parser::OmpArgument &arg : x.v.Arguments().v) {
    if (auto *object{parser::omp::GetArgumentObject(arg)}) {
      ResolveOmpObject(*object, Symbol::Flag::OmpGroupPrivate);
    }
  }

  // groupprivate carries an optional device_type clause (OpenMP 6.0). Always
  // record it, like declare_target's enter clause, so a clause-less directive
  // still round-trips through symbol dumps and .mod files; an absent clause
  // means the spec default (any).
  common::OmpDeviceType device{common::OmpDeviceType::Any};
  if (auto *devClause{
          parser::omp::FindClause(x.v, llvm::omp::Clause::OMPC_device_type)}) {
    device = parser::UnwrapRef<common::OmpDeviceType>(*devClause);
  }

  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  llvm::omp::Clauses clauses{llvm::omp::Clause::OMPC_device_type};
  for (const parser::OmpArgument &arg : x.v.Arguments().v) {
    if (const parser::OmpObject *object{parser::omp::GetArgumentObject(arg)}) {
      if (const Symbol *sym{omp::GetObjectSymbol(*object)}) {
        common::visit(
            [&](auto &d) {
              using TypeD = llvm::remove_cvref_t<decltype(d)>;
              if constexpr (std::is_base_of_v<WithOmpDeclarative, TypeD>) {
                d.set_version(version);
                d.set_ompGroupprivate(clauses);
                d.set_ompGroupprivate(device);
              }
            },
            const_cast<Symbol &>(sym->GetUltimate()).details());
      }
    }
  }

  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OpenMPStandaloneConstruct &x) {
  common::visit(
      [&](auto &&s) {
        using TypeS = llvm::remove_cvref_t<decltype(s)>;
        // These two cases are handled individually.
        if constexpr ( //
            !std::is_same_v<TypeS, parser::OpenMPSimpleStandaloneConstruct> &&
            !std::is_same_v<TypeS, parser::OmpMetadirectiveDirective>) {
          PushContext(x.source, s.v.DirId());
        }
      },
      x.u);
  return true;
}

void OmpAttributeVisitor::Post(const parser::OpenMPStandaloneConstruct &x) {
  // These two cases are handled individually.
  if (!std::holds_alternative<parser::OpenMPSimpleStandaloneConstruct>(x.u) &&
      !std::holds_alternative<parser::OmpMetadirectiveDirective>(x.u)) {
    PopContext();
  }
}

bool OmpAttributeVisitor::Pre(
    const parser::OpenMPSimpleStandaloneConstruct &x) {
  const auto &standaloneDir{std::get<parser::OmpDirectiveName>(x.v.t)};
  PushContext(standaloneDir.source, standaloneDir.v);
  ClearDataSharingAttributeObjects();
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OpenMPLoopConstruct &x) {
  const parser::OmpDirectiveSpecification &beginSpec{x.BeginDir()};
  const parser::OmpDirectiveName &beginName{beginSpec.DirName()};
  PushContext(beginName.source, beginName.v);
  ClearDataSharingAttributeObjects();

  if (beginName.v == llvm::omp::Directive::OMPD_do) {
    if (const parser::DoConstruct *doConstruct{x.GetNestedLoop()}) {
      if (doConstruct->IsDoWhile()) {
        return true;
      }
    }
  }

  PrivatizeAssociatedLoopIndex(x);
  return true;
}

// [OMP-4.5]2.15.1.1 Data-sharing Attribute Rules - Predetermined
//   - A loop iteration variable for a sequential loop in a parallel
//     or task generating construct is private in the innermost such
//     construct that encloses the loop
// Loop iteration variables are not well defined for DO WHILE loop.
// Use of DO CONCURRENT inside OpenMP construct is unspecified behavior
// till OpenMP-5.0 standard.
// In above both cases we skip the privatization of iteration variables.
bool OmpAttributeVisitor::Pre(const parser::DoConstruct &x) {
  if (WithinConstruct()) {
    llvm::SmallVector<const parser::Name *> ivs;
    if (x.IsDoNormal()) {
      const parser::Name *iv{GetLoopIndex(x)};
      if (iv && iv->symbol)
        ivs.push_back(iv);
    }
    for (auto iv : ivs) {
      if (!iv->symbol->test(Symbol::Flag::OmpPreDetermined)) {
        ResolveSeqLoopIndexInParallelOrTaskConstruct(*iv);
      } else {
        // TODO: conflict checks with explicitly determined DSA
      }
    }
  }
  return true;
}

// [OMP-5.2] 5.1.1 - Implied-DO indices are predetermined private.
bool OmpAttributeVisitor::Pre(const parser::InputImpliedDo &x) {
  if (WithinConstruct()) {
    ResolveSeqLoopIndexInParallelOrTaskConstruct(
        GetIoImpliedDoIndex(std::get<parser::IoImpliedDoControl>(x.t)));
  }
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OutputImpliedDo &x) {
  if (WithinConstruct()) {
    ResolveSeqLoopIndexInParallelOrTaskConstruct(
        GetIoImpliedDoIndex(std::get<parser::IoImpliedDoControl>(x.t)));
  }
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OpenMPSectionsConstruct &x) {
  const parser::OmpDirectiveSpecification &beginSpec{x.BeginDir()};
  const parser::OmpDirectiveName &beginName{beginSpec.DirName()};
  switch (beginName.v) {
  case llvm::omp::Directive::OMPD_parallel_sections:
  case llvm::omp::Directive::OMPD_sections:
    PushContext(beginName.source, beginName.v);
    GetContext().withinConstruct = true;
    break;
  default:
    break;
  }
  ClearDataSharingAttributeObjects();
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OmpSectionDirective &x) {
  PushContext(x.source, llvm::omp::Directive::OMPD_section);
  GetContext().withinConstruct = true;
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OpenMPCriticalConstruct &x) {
  const parser::OmpBeginDirective &beginSpec{x.BeginDir()};
  PushContext(beginSpec.DirName().source, beginSpec.DirId());
  GetContext().withinConstruct = true;
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OmpDeclareSimdDirective &x) {
  PushContext(x.source, llvm::omp::Directive::OMPD_declare_simd);
  ClearDataSharingAttributeObjects();
  for (const parser::OmpArgument &arg : x.v.Arguments().v) {
    if (auto *object{parser::omp::GetArgumentObject(arg)}) {
      ResolveOmpObject(*object, Symbol::Flag::OmpDeclareSimd);
    }
  }
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OpenMPDepobjConstruct &x) {
  PushContext(x.source, llvm::omp::Directive::OMPD_depobj);
  for (auto &arg : x.v.Arguments().v) {
    if (auto *object{parser::omp::GetArgumentObject(arg)}) {
      ResolveOmpObject(*object, Symbol::Flag::OmpDependObject);
    }
  }
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OpenMPFlushConstruct &x) {
  PushContext(x.source, llvm::omp::Directive::OMPD_flush);
  for (auto &arg : x.v.Arguments().v) {
    if (auto *object{parser::omp::GetArgumentObject(arg)}) {
      if (auto *name{parser::omp::GetCommonBlockFromObj(*object)}) {
        // ResolveOmpCommonBlockName resolves the symbol as a side effect
        if (!ResolveOmpCommonBlockName(name)) {
          context_.Say(name->source, // 2.15.3
              "COMMON block must be declared in the same scoping unit "
              "in which the OpenMP directive or clause appears"_err_en_US);
        }
      }
    }
  }
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OmpRequiresDirective &x) {
  PushContext(x.source, llvm::omp::Directive::OMPD_requires);

  // Gather information from the clauses.
  llvm::omp::Clauses reqs;
  std::optional<common::OmpMemoryOrderType> memOrder;
  for (const parser::OmpClause &clause : x.v.Clauses().v) {
    using OmpClause = parser::OmpClause;
    reqs |= common::visit(
        common::visitors{
            [&](const OmpClause::AtomicDefaultMemOrder &admo) {
              memOrder = admo.v.v;
              return llvm::omp::Clauses{clause.Id()};
            },
            [&](auto &&s) {
              using TypeS = llvm::remove_cvref_t<decltype(s)>;
              if constexpr ( //
                  std::is_same_v<TypeS, OmpClause::DeviceSafesync> ||
                  std::is_same_v<TypeS, OmpClause::DynamicAllocators> ||
                  std::is_same_v<TypeS, OmpClause::ReverseOffload> ||
                  std::is_same_v<TypeS, OmpClause::SelfMaps> ||
                  std::is_same_v<TypeS, OmpClause::UnifiedAddress> ||
                  std::is_same_v<TypeS, OmpClause::UnifiedSharedMemory>) {
                if (omp::GetLogicalArgument(s.v, context_).value_or(true)) {
                  return llvm::omp::Clauses{clause.Id()};
                }
              }
              return llvm::omp::Clauses{};
            },
        },
        clause.u);
  }

  // Merge clauses into parents' symbols details.
  AddOmpRequiresToScope(currScope(), reqs, memOrder);
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OmpDeclareTargetDirective &x) {
  PushContext(x.source, llvm::omp::Directive::OMPD_declare_target);

  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  std::map<const Symbol *, WithOmpDeclarative> details;
  std::optional<common::OmpDeviceType> device;

  if (auto *devClause{
          parser::omp::FindClause(x.v, llvm::omp::Clause::OMPC_device_type)}) {
    device = parser::UnwrapRef<common::OmpDeviceType>(*devClause);
  }

  auto addClause{
      [&](const parser::OmpObject &object, llvm::omp::Clause clauseId) {
        if (const Symbol *sym{omp::GetObjectSymbol(object)}) {
          auto &clauseSet{
              const_cast<llvm::omp::Clauses &>(details[sym].ompDeclTarget())};
          clauseSet.set(clauseId);
        }
      }};

  for (const parser::OmpArgument &arg : x.v.Arguments().v) {
    if (auto *object{parser::omp::GetArgumentObject(arg)}) {
      ResolveOmpObject(*object, Symbol::Flag::OmpDeclareTarget);
      // Always record this as "enter", even with older OpenMP versions
      // (as opposed to "to").
      addClause(*object, llvm::omp::Clause::OMPC_enter);
    }
  }

  for (const parser::OmpClause &clause : x.v.Clauses().v) {
    if (auto *objects{parser::omp::GetOmpObjectList(clause)}) {
      for (const parser::OmpObject &object : objects->v) {
        ResolveOmpObject(object, Symbol::Flag::OmpDeclareTarget);
        addClause(object, clause.Id());
      }
    }
  }

  if (x.v.Arguments().v.empty() && x.v.Clauses().v.empty()) {
    // "!$omp declare_target" alone applies to the associated procedure.
    const Scope &scope{omp::GetScopingUnit(context_.FindScope(x.source))};
    if (auto *proc{const_cast<Symbol *>(scope.symbol())}) {
      proc->flags().set(Symbol::Flag::OmpDeclareTarget);
      auto &clauseSet{
          const_cast<llvm::omp::Clauses &>(details[proc].ompDeclTarget())};
      clauseSet.set(llvm::omp::Clause::OMPC_enter);
    }
  }

  for (auto &pair : details) {
    const Symbol *sym{&pair.first->GetUltimate()};
    const WithOmpDeclarative &decl{pair.second};
    common::visit(
        [&](auto &d) {
          using TypeD = llvm::remove_cvref_t<decltype(d)>;
          if constexpr (std::is_base_of_v<WithOmpDeclarative, TypeD>) {
            d.set_version(version);
            auto &clauseSet{
                const_cast<llvm::omp::Clauses &>(d.ompDeclTarget())};
            clauseSet |= decl.ompDeclTarget();
            if (device) {
              clauseSet.set(llvm::omp::Clause::OMPC_device_type);
              auto &deviceType{
                  const_cast<decltype(device) &>(d.ompDeclTargetDeviceType())};
              deviceType = device;
            }
          } else if constexpr (std::is_same_v<GenericDetails, TypeD> ||
              std::is_same_v<TypeParamDetails, TypeD> ||
              std::is_same_v<MiscDetails, TypeD>) { // e.g. KindParamInquiry
            // These cannot be specified on DECLARE_TARGET. The symbol will
            // receive the OmpDeclareTarget flag (for a diagnostic message),
            // but no details will be modified.
          } else {
            // Catch any unexpected cases.
            assert((std::is_base_of_v<WithOmpDeclarative, TypeD>) &&
                "Unexpected details type");
          }
        },
        const_cast<Symbol *>(sym)->details());
  }

  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OmpDeclareMapperDirective &x) {
  const parser::OmpDirectiveName &dirName{x.v.DirName()};
  PushContext(dirName.source, dirName.v);
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OmpDeclareReductionDirective &x) {
  PushContext(x.source, llvm::omp::Directive::OMPD_declare_reduction);
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OmpThreadprivateDirective &x) {
  const parser::OmpDirectiveName &dirName{x.v.DirName()};
  PushContext(dirName.source, dirName.v);

  for (const parser::OmpArgument &arg : x.v.Arguments().v) {
    if (auto *object{parser::omp::GetArgumentObject(arg)}) {
      ResolveOmpObject(*object, Symbol::Flag::OmpThreadprivate);
    }
  }
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OmpAllocateDirective &x) {
  PushContext(x.source, llvm::omp::Directive::OMPD_allocate);
  assert(!partStack_.empty() && "Misplaced directive");

  auto ompFlag{partStack_.back() == PartKind::SpecificationPart
          ? Symbol::Flag::OmpDeclarativeAllocateDirective
          : Symbol::Flag::OmpExecutableAllocateDirective};

  parser::omp::OmpAllocateInfo info{parser::omp::SplitOmpAllocate(x)};
  for (const parser::OmpAllocateDirective *ad : info.dirs) {
    for (const parser::OmpArgument &arg : ad->BeginDir().Arguments().v) {
      if (auto *object{parser::omp::GetArgumentObject(arg)}) {
        ResolveOmpObject(*object, ompFlag);
      }
    }
  }

  PopContext();
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpAssumeDirective &x) {
  PushContext(x.source, llvm::omp::Directive::OMPD_assume);
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OpenMPAtomicConstruct &x) {
  PushContext(x.source, llvm::omp::Directive::OMPD_atomic);
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OpenMPDispatchConstruct &x) {
  PushContext(x.source, llvm::omp::Directive::OMPD_dispatch);
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OpenMPAllocatorsConstruct &x) {
  const parser::OmpDirectiveSpecification &dirSpec{x.BeginDir()};
  PushContext(x.source, dirSpec.DirId());

  for (const auto &clause : dirSpec.Clauses().v) {
    if (std::get_if<parser::OmpClause::Allocate>(&clause.u)) {
      ResolveOmpObjectList(*parser::omp::GetOmpObjectList(clause),
          Symbol::Flag::OmpExecutableAllocateDirective);
    }
  }
  return true;
}

void OmpAttributeVisitor::Post(const parser::OpenMPAllocatorsConstruct &x) {
  PopContext();
}

bool OmpAttributeVisitor::Pre(const parser::OmpUtilityDirective &x) {
  PushContext(x.source, parser::omp::GetOmpDirectiveName(x).v);
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OmpDeclareVariantDirective &x) {
  PushContext(x.source, llvm::omp::Directive::OMPD_declare_variant);
  return true;
}

bool OmpAttributeVisitor::Pre(const parser::OmpAlignedClause &x) {
  ResolveOmpObjectList(
      *parser::omp::GetOmpObjectList(x), Symbol::Flag::OmpAligned);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpAllocateClause &x) {
  ResolveOmpObjectList(
      *parser::omp::GetOmpObjectList(x), Symbol::Flag::OmpAllocate);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::Copyin &x) {
  ResolveOmpObjectList(x.v, Symbol::Flag::OmpCopyIn);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::Copyprivate &x) {
  ResolveOmpObjectList(x.v, Symbol::Flag::OmpCopyPrivate);
  return false;
}

void OmpAttributeVisitor::Post(const parser::OmpClause::Defaultmap &x) {
  using ImplicitBehavior = parser::OmpDefaultmapClause::ImplicitBehavior;
  using VariableCategory = parser::OmpVariableCategory;

  VariableCategory::Value varCategory;
  ImplicitBehavior impBehavior;

  if (!dirContext_.empty()) {
    impBehavior = std::get<ImplicitBehavior>(x.v.t);

    auto &modifiers{OmpGetModifiers(x.v)};
    auto *maybeCategory{
        OmpGetUniqueModifier<parser::OmpVariableCategory>(modifiers)};
    if (maybeCategory)
      varCategory = maybeCategory->v;
    else
      varCategory = VariableCategory::Value::All;

    AddContextDefaultmapBehaviour(varCategory, impBehavior);
  }
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::Exclusive &x) {
  ResolveOmpObjectList(x.v, Symbol::Flag::OmpExclusiveScan);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::Firstprivate &x) {
  ResolveOmpObjectList(x.v, Symbol::Flag::OmpFirstPrivate);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::HasDeviceAddr &x) {
  ResolveOmpObjectList(x.v, Symbol::Flag::OmpHasDeviceAddr);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::Inclusive &x) {
  ResolveOmpObjectList(x.v, Symbol::Flag::OmpInclusiveScan);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::IsDevicePtr &x) {
  ResolveOmpObjectList(x.v, Symbol::Flag::OmpIsDevicePtr);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::Lastprivate &x) {
  ResolveOmpObjectList(
      *parser::omp::GetOmpObjectList(x), Symbol::Flag::OmpLastPrivate);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::Nontemporal &x) {
  ResolveOmpObjectList(
      *parser::omp::GetOmpObjectList(x), Symbol::Flag::OmpNontemporal);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::Private &x) {
  ResolveOmpObjectList(x.v, Symbol::Flag::OmpPrivate);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::Reduction &x) {
  const auto &objList{*parser::omp::GetOmpObjectList(x)};
  ResolveOmpObjectList(objList, Symbol::Flag::OmpReduction);

  if (auto &modifiers{OmpGetModifiers(x.v)}) {
    for (auto &mod : *modifiers) {
      if (!std::holds_alternative<parser::OmpReductionIdentifier>(mod.u)) {
        continue;
      }
      ResolveOmpReductionIdentifier(
          std::get<parser::OmpReductionIdentifier>(mod.u));
    }
    using ReductionModifier = parser::OmpReductionModifier;
    if (auto *maybeModifier{
            OmpGetUniqueModifier<ReductionModifier>(modifiers)}) {
      if (maybeModifier->v == ReductionModifier::Value::Inscan) {
        ResolveOmpObjectList(objList, Symbol::Flag::OmpInScanReduction);
      }
    }
  }
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::Shared &x) {
  ResolveOmpObjectList(x.v, Symbol::Flag::OmpShared);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::Uniform &x) {
  ResolveOmpNameList(x.v, Symbol::Flag::OmpUniform);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::UseDeviceAddr &x) {
  ResolveOmpObjectList(x.v, Symbol::Flag::OmpUseDeviceAddr);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpClause::UseDevicePtr &x) {
  ResolveOmpObjectList(x.v, Symbol::Flag::OmpUseDevicePtr);
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpTaskReductionClause &x) {
  if (auto &modifiers{OmpGetModifiers(x)}) {
    if (auto *ident{
            OmpGetUniqueModifier<parser::OmpReductionIdentifier>(modifiers)}) {
      ResolveOmpReductionIdentifier(*ident);
    }
  }
  return true;
}

void OmpAttributeVisitor::ResolveOmpReductionIdentifier(
    const parser::OmpReductionIdentifier &opr) {
  auto createDummyProcSymbol = [&](const parser::Name *name) {
    // If name resolution failed, create a dummy symbol
    const auto namePair{
        currScope().try_emplace(name->source, Attrs{}, ProcEntityDetails{})};
    auto &newSymbol{*namePair.first->second};
    if (context_.intrinsics().IsIntrinsic(name->ToString())) {
      newSymbol.attrs().set(Attr::INTRINSIC);
    }
    name->symbol = &newSymbol;
  };

  if (auto *procD{parser::Unwrap<parser::ProcedureDesignator>(opr.u)}) {
    if (auto *name{parser::Unwrap<parser::Name>(procD->u)}) {
      if (!name->symbol) {
        if (!ResolveName(name)) {
          createDummyProcSymbol(name);
        }
      }
    }
    if (auto *procRef{parser::Unwrap<parser::ProcComponentRef>(procD->u)}) {
      if (!procRef->v.thing.Component().symbol) {
        if (!ResolveName(&procRef->v.thing.Component())) {
          createDummyProcSymbol(&procRef->v.thing.Component());
        }
      }
    }
  }
}

bool OmpAttributeVisitor::Pre(const parser::OmpInReductionClause &x) {
  ResolveOmpObjectList(
      *parser::omp::GetOmpObjectList(x), Symbol::Flag::OmpInReduction);
  if (auto &modifiers{OmpGetModifiers(x)}) {
    if (auto *ident{
            OmpGetUniqueModifier<parser::OmpReductionIdentifier>(modifiers)}) {
      ResolveOmpReductionIdentifier(*ident);
    }
  }
  return false;
}

bool OmpAttributeVisitor::Pre(const parser::OmpLinearClause &x) {
  ResolveOmpObjectList(
      *parser::omp::GetOmpObjectList(x), Symbol::Flag::OmpLinear);
  return false;
}

void OmpAttributeVisitor::Post(const parser::OmpDefaultClause &x) {
  // The DEFAULT clause may also be used on METADIRECTIVE. In that case
  // there is nothing to do.
  using DataSharingAttribute = parser::OmpDefaultClause::DataSharingAttribute;
  if (!dirContext_.empty()) {
    switch (x.v) {
    case DataSharingAttribute::Private:
      SetContextDefaultDSA(Symbol::Flag::OmpPrivate);
      break;
    case DataSharingAttribute::Firstprivate:
      SetContextDefaultDSA(Symbol::Flag::OmpFirstPrivate);
      break;
    case DataSharingAttribute::Shared:
      SetContextDefaultDSA(Symbol::Flag::OmpShared);
      break;
    case DataSharingAttribute::None:
      SetContextDefaultDSA(Symbol::Flag::OmpNone);
      break;
    }
  }
}

void OmpAttributeVisitor::Post(const parser::OmpFromClause &x) {
  const auto &ompObjList{*parser::omp::GetOmpObjectList(x)};
  ResolveOmpObjectsForMapClause(Symbol::Flag::OmpMapFrom, ompObjList);
}

void OmpAttributeVisitor::Post(const parser::OmpIteration &x) {
  if (const auto &name{std::get<parser::Name>(x.t)}; !name.symbol) {
    auto *symbol{currScope().FindSymbol(name.source)};
    if (!symbol) {
      // OmpIteration must use an existing object. If there isn't one,
      // create a fake one and flag an error later.
      symbol = &currScope().MakeSymbol(
          name.source, Attrs{}, EntityDetails(/*isDummy=*/true));
    }
    Resolve(name, symbol);
  }
}

void OmpAttributeVisitor::Post(const parser::OmpMapClause &x) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  std::optional<Symbol::Flag> ompFlag;

  auto &mods{OmpGetModifiers(x)};
  if (auto *mapType{OmpGetUniqueModifier<parser::OmpMapType>(mods)}) {
    switch (mapType->v) {
    case parser::OmpMapType::Value::To:
      ompFlag = Symbol::Flag::OmpMapTo;
      break;
    case parser::OmpMapType::Value::From:
      ompFlag = Symbol::Flag::OmpMapFrom;
      break;
    case parser::OmpMapType::Value::Tofrom:
      ompFlag = Symbol::Flag::OmpMapToFrom;
      break;
    case parser::OmpMapType::Value::Alloc:
    case parser::OmpMapType::Value::Release:
    case parser::OmpMapType::Value::Storage:
      ompFlag = Symbol::Flag::OmpMapStorage;
      break;
    case parser::OmpMapType::Value::Delete:
      ompFlag = Symbol::Flag::OmpMapDelete;
      break;
    }
  }
  if (!ompFlag) {
    if (version >= 60) {
      // [6.0:275:12-15]
      // When a map-type is not specified for a clause on which it may be
      // specified, the map-type defaults to storage if the delete-modifier
      // is present on the clause or if the list item for which the map-type
      // is not specified is an assumed-size array.
      if (OmpGetUniqueModifier<parser::OmpDeleteModifier>(mods)) {
        ompFlag = Symbol::Flag::OmpMapStorage;
      }
      // Otherwise, if delete-modifier is absent, leave ompFlag unset.
    } else {
      // [5.2:151:10]
      // If a map-type is not specified, the map-type defaults to tofrom.
      ompFlag = Symbol::Flag::OmpMapToFrom;
    }
  }

  const auto &ompObjList{*parser::omp::GetOmpObjectList(x)};
  for (const auto &ompObj : ompObjList.v) {
    common::visit(common::visitors{
                      [&](const parser::Designator &designator) {
                        if (const auto *name{parser::GetDesignatorNameIfDataRef(
                                designator)}) {
                          if (name->symbol) {
                            name->symbol->set(
                                ompFlag.value_or(Symbol::Flag::OmpMapStorage));
                            AddToContextObjectWithDSA(*name->symbol,
                                ompFlag.value_or(Symbol::Flag::OmpMapStorage));
                          }
                        }
                      },
                      [&](const auto &name) {},
                  },
        ompObj.u);

    ResolveOmpObject(ompObj, ompFlag.value_or(Symbol::Flag::OmpMapStorage));
  }
}

void OmpAttributeVisitor::Post(const parser::OmpToClause &x) {
  // This is different from the parser::OmpFromClause case, as this to applies
  // to both declare target to, and update to, so slightly different handling
  // is required in that we must exit early to avoid applying extra symbol
  // flags. This is reasonable for now, but if we wish to apply this
  // resolution to declare target to (and likely enter in another function
  // like this) we will have to extend the handling to act differently for
  // declare target rather than simply return.
  if (GetContext().directive == llvm::omp::Directive::OMPD_declare_target)
    return;

  const auto &ompObjList{*parser::omp::GetOmpObjectList(x)};
  ResolveOmpObjectsForMapClause(Symbol::Flag::OmpMapTo, ompObjList);
}

// For OpenMP constructs, check all the data-refs within the constructs
// and adjust the symbol for each Name if necessary
void OmpAttributeVisitor::Post(const parser::Name &name) {
  auto *symbol{name.symbol};

  if (symbol && WithinConstruct()) {
    if (omp::IsPrivatizable(*symbol) && !IsObjectWithDSA(*symbol) &&
        !IsLocalInsideScope(*symbol, currScope())) {
      // TODO: create a separate function to go through the rules for
      //       predetermined, explicitly determined, and implicitly
      //       determined data-sharing attributes (2.15.1.1).
      if (Symbol * found{currScope().FindSymbol(name.source)}) {
        if (symbol != found) {
          name.symbol = found; // adjust the symbol within region
        }
      }
    }

    // TODO: handle case where default and defaultmap are present on the same
    // construct and conflict, defaultmap should supersede default if they
    // conflict.
    if (!GetContext().defaultMap.empty()) {
      // Checked before implicit data sharing attributes as this rule ignores
      // them and expects explicit predetermined/specified attributes to be in
      // place for the types specified.
      if (Symbol * found{currScope().FindSymbol(name.source)}) {
        // If the variable has declare target applied to it (enter or link) it
        // is exempt from defaultmap(none) restrictions.
        // We also exempt procedures and named constants from defaultmap(none)
        // checking.
        if (!symbol->GetUltimate().test(Symbol::Flag::OmpDeclareTarget) &&
            !(IsProcedure(*symbol) &&
                !semantics::IsProcedurePointer(*symbol)) &&
            !IsNamedConstant(*symbol)) {
          auto &dMap = GetContext().defaultMap;
          for (auto defaults : dMap) {
            if (defaults.second ==
                parser::OmpDefaultmapClause::ImplicitBehavior::None) {
              if (DefaultMapCategoryMatchesSymbol(defaults.first, *found)) {
                if (!IsObjectWithDSA(*symbol)) {
                  context_.Say(name.source,
                      "The DEFAULTMAP(NONE) clause requires that '%s' must be "
                      "listed in a "
                      "data-sharing attribute, data-mapping attribute, or is_device_ptr clause"_err_en_US,
                      symbol->name());
                }
              }
            }
          }
        }
      }
    }

    if (Symbol * found{currScope().FindSymbol(name.source)}) {
      if (found->GetUltimate().test(semantics::Symbol::Flag::OmpThreadprivate))
        return;
    }

    // We should only create any additional symbols, if the one mentioned
    // in the source code was declared outside of the construct. This was
    // always the case before Fortran 2008. F2008 introduced the BLOCK
    // construct, and allowed local variable declarations.
    // In OpenMP, local variables in a given construct are private if they
    // have automatic storage duration or shared if they have static storage
    // duration, if they are declared inside the construct. In those cases
    // we don't need to do anything here (i.e. no flags are needed or
    // anything else).
    if (!IsLocalInsideScope(*symbol, currScope())) {
      CreateImplicitSymbols(name, symbol);
    }
  } // within OpenMP construct
}

void OmpAttributeVisitor::ResolveOmpObjectsForMapClause(
    Symbol::Flag mapFlag, const parser::OmpObjectList &objList) {
  for (const auto &ompObj : objList.v) {
    common::visit(common::visitors{
                      [&](const parser::Designator &designator) {
                        if (const auto *name{parser::GetDesignatorNameIfDataRef(
                                designator)}) {
                          if (name->symbol) {
                            name->symbol->set(mapFlag);
                          }
                        }
                      },
                      [&](const auto &name) {},
                  },
        ompObj.u);

    ResolveOmpObject(ompObj, mapFlag);
  }
}

// 2.15.1.1 Data-sharing Attribute Rules - Predetermined
//   - The loop iteration variable(s) in the associated do-loop(s) of a do,
//     parallel do, taskloop, or distribute construct is (are) private.
//   - The loop iteration variable in the associated do-loop of a simd construct
//     with just one associated do-loop is linear with a linear-step that is the
//     increment of the associated do-loop (only for OpenMP versions <= 4.5)
//   - The loop iteration variables in the associated do-loops of a simd
//     construct with multiple associated do-loops are lastprivate.
void OmpAttributeVisitor::PrivatizeAssociatedLoopIndex(
    const parser::OpenMPLoopConstruct &x) {
  const parser::OmpDirectiveSpecification &spec{x.BeginDir()};
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};

  auto [depth, _]{
      omp::GetAffectedNestDepthWithReason(spec, version, &context_)};

  // If depth is absent, then there is some issue. Leave it alone here,
  // and let the semantic checks diagnose the problem.
  if (!depth || *depth.value <= 0) {
    return;
  }

  int64_t level{*depth.value};
  Symbol::Flag ivDSA;
  if (!llvm::omp::allSimdSet.test(GetContext().directive)) {
    ivDSA = Symbol::Flag::OmpPrivate;
  } else if (level == 1 && version < 60) {
    ivDSA = Symbol::Flag::OmpLinear;
  } else {
    ivDSA = Symbol::Flag::OmpLastPrivate;
  }

  Scope &scope{currScope()};

  if (auto doLoops{omp::CollectAffectedDoLoops(x, version, &context_)}) {
    for (const parser::DoConstruct *loop : *doLoops) {
      const parser::Name *iv{GetLoopIndex(*loop)};
      if (!iv || (iv->symbol && IsLocalInsideScope(*iv->symbol, scope))) {
        continue;
      }
      if (auto *symbol{ResolveOmp(*iv, ivDSA, scope)}) {
        SetSymbolDSA(*symbol, {Symbol::Flag::OmpPreDetermined, ivDSA});
        iv->symbol = symbol; // adjust the symbol within region
        AddToContextObjectWithDSA(*symbol, ivDSA);
      }
    }
  }
}

void OmpAttributeVisitor::ResolveSeqLoopIndexInParallelOrTaskConstruct(
    const parser::Name &iv) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  // Find the parallel, teams or task generating construct enclosing the
  // sequential loop.
  auto targetIt{dirContext_.rbegin()};
  for (;; ++targetIt) {
    if (targetIt == dirContext_.rend()) {
      return;
    }
    if (llvm::omp::allParallelSet.test(targetIt->directive) ||
        llvm::omp::taskGeneratingSet.test(targetIt->directive)) {
      break;
    }
    if (version >= 52) {
      if (llvm::omp::allTeamsSet.test(targetIt->directive)) {
        break;
      }
    }
  }
  if (IsLocalInsideScope(*iv.symbol, targetIt->scope)) {
    return;
  }
  // If this symbol already has a data-sharing attribute then there is nothing
  // to do here.
  if (const Symbol *symbol{iv.symbol}) {
    for (auto symMap : targetIt->objectWithDSA) {
      if (symMap.first->name() == symbol->name()) {
        return;
      }
    }
  }
  // If this symbol already has an explicit data-sharing attribute in the
  // enclosing OpenMP parallel or task then there is nothing to do here.
  if (auto *symbol{targetIt->scope.FindSymbol(iv.source)}) {
    if (symbol->owner() == targetIt->scope) {
      if (symbol->test(Symbol::Flag::OmpExplicit) &&
          (symbol->flags() & dataSharingAttributeFlags).any()) {
        return;
      }
    }
  }
  // Otherwise find the symbol and make it Private for the entire enclosing
  // parallel or task
  if (auto *symbol{ResolveOmp(iv, Symbol::Flag::OmpPrivate, targetIt->scope)}) {
    targetIt++;
    SetSymbolDSA(
        *symbol, {Symbol::Flag::OmpPreDetermined, Symbol::Flag::OmpPrivate});
    iv.symbol = symbol; // adjust the symbol within region
    for (auto it{dirContext_.rbegin()}; it != targetIt; ++it) {
      AddToContextObjectWithDSA(*symbol, Symbol::Flag::OmpPrivate, *it);
    }
  }
}

bool OmpAttributeVisitor::IsNestedInDirective(llvm::omp::Directive directive) {
  if (dirContext_.size() >= 1) {
    for (std::size_t i = dirContext_.size() - 1; i > 0; --i) {
      if (dirContext_[i - 1].directive == directive) {
        return true;
      }
    }
  }
  return false;
}

void OmpAttributeVisitor::ResolveOmpObjectList(
    const parser::OmpObjectList &ompObjectList, Symbol::Flag ompFlag) {
  for (const auto &ompObject : ompObjectList.v) {
    ResolveOmpObject(ompObject, ompFlag);
  }
}

void OmpAttributeVisitor::ResolveOmpDesignator(
    const parser::Designator &designator, Symbol::Flag ompFlag) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  llvm::omp::Directive directive{GetContext().directive};

  const auto *name{parser::GetDesignatorNameIfDataRef(designator)};
  if (!name) {
    return;
  }

  if (auto *symbol{ResolveOmp(*name, ompFlag, currScope())}) {
    auto checkExclusivelists{//
        [&](const Symbol *symbol1, Symbol::Flag firstOmpFlag,
            const Symbol *symbol2, Symbol::Flag secondOmpFlag) {
          if ((symbol1->test(firstOmpFlag) && symbol2->test(secondOmpFlag)) ||
              (symbol1->test(secondOmpFlag) && symbol2->test(firstOmpFlag))) {
            context_.Say(designator.source,
                "Variable '%s' may not appear on both %s and %s clauses on a %s construct"_err_en_US,
                symbol2->name(), Symbol::OmpFlagToClauseName(firstOmpFlag),
                Symbol::OmpFlagToClauseName(secondOmpFlag),
                parser::omp::GetUpperName(directive, version));
          }
        }};
    if (dataCopyingAttributeFlags.test(ompFlag)) {
      CheckDataCopyingClause(*name, *symbol, ompFlag);
    } else {
      AddToContextObjectWithExplicitDSA(*symbol, ompFlag);
      if (dataSharingAttributeFlags.test(ompFlag)) {
        CheckMultipleAppearances(*name, *symbol, ompFlag);
      }
      if (privateDataSharingAttributeFlags.test(ompFlag)) {
        CheckObjectIsPrivatizable(*name, *symbol, ompFlag);
      }
    }
    // Save the original symbol. For privatizing clauses, ensure enclosing
    // constructs properly capture the variable.
    const Symbol *origSymbol{name->symbol};
    if (origSymbol && privateDataSharingAttributeFlags.test(ompFlag)) {
      CreateImplicitSymbols(*name, origSymbol);
    }
    if (ompFlag == Symbol::Flag::OmpReduction) {
      // Using variables inside of a namelist in OpenMP reductions
      // is allowed by the standard, but is not allowed for
      // privatisation. This looks like an oversight. If the
      // namelist is hoisted to a global, we cannot apply the
      // mapping for the reduction variable: resulting in incorrect
      // results. Disabling this hoisting could make some real
      // production code go slower. See discussion in #109303
      if (SymbolOrEquivalentIsInNamelist(*symbol)) {
        context_.Say(name->source,
            "Variable '%s' in NAMELIST cannot be in a REDUCTION clause"_err_en_US,
            name->ToString());
      }
    }
    if (ompFlag == Symbol::Flag::OmpInclusiveScan ||
        ompFlag == Symbol::Flag::OmpExclusiveScan) {
      if (!symbol->test(Symbol::Flag::OmpInScanReduction)) {
        context_.Say(name->source,
            "List item %s must appear in REDUCTION clause with the INSCAN modifier of the parent directive"_err_en_US,
            name->ToString());
      }
    }
    if (ompFlag == Symbol::Flag::OmpDeclareTarget) {
      if (IsFunctionResultWithSameNameAsFunction(*symbol)) {
        if (Symbol * func{currScope().symbol()}) {
          CHECK(func->IsSubprogram());
          func->set(ompFlag);
          name->symbol = func;
        }
      }
    }
    if (directive == llvm::omp::Directive::OMPD_target_data) {
      checkExclusivelists(symbol, Symbol::Flag::OmpUseDevicePtr, symbol,
          Symbol::Flag::OmpUseDeviceAddr);
    }
    if (llvm::omp::allDistributeSet.test(directive)) {
      checkExclusivelists(symbol, Symbol::Flag::OmpFirstPrivate, symbol,
          Symbol::Flag::OmpLastPrivate);
    }
    if (llvm::omp::allTargetSet.test(directive)) {
      checkExclusivelists(symbol, Symbol::Flag::OmpIsDevicePtr, symbol,
          Symbol::Flag::OmpHasDeviceAddr);
      const auto *hostAssocSym{symbol};
      if (!symbol->test(Symbol::Flag::OmpIsDevicePtr) &&
          !symbol->test(Symbol::Flag::OmpHasDeviceAddr)) {
        if (const auto *details{symbol->detailsIf<HostAssocDetails>()}) {
          hostAssocSym = &details->symbol();
        }
      }
      static Symbol::Flag dataMappingAttributeFlags[] = {//
          Symbol::Flag::OmpMapTo, Symbol::Flag::OmpMapFrom,
          Symbol::Flag::OmpMapToFrom, Symbol::Flag::OmpMapStorage,
          Symbol::Flag::OmpMapDelete, Symbol::Flag::OmpIsDevicePtr,
          Symbol::Flag::OmpHasDeviceAddr};

      static Symbol::Flag dataSharingAttributeFlags[] = {//
          Symbol::Flag::OmpPrivate, Symbol::Flag::OmpFirstPrivate,
          Symbol::Flag::OmpLastPrivate, Symbol::Flag::OmpShared,
          Symbol::Flag::OmpLinear};

      // For OMP TARGET TEAMS directive some sharing attribute
      // flags and mapping attribute flags can co-exist.
      if (!llvm::omp::allTeamsSet.test(directive) &&
          !llvm::omp::allParallelSet.test(directive)) {
        for (Symbol::Flag ompFlag1 : dataMappingAttributeFlags) {
          for (Symbol::Flag ompFlag2 : dataSharingAttributeFlags) {
            if ((hostAssocSym->test(ompFlag2) &&
                    hostAssocSym->test(Symbol::Flag::OmpExplicit)) ||
                (symbol->test(ompFlag2) &&
                    symbol->test(Symbol::Flag::OmpExplicit))) {
              checkExclusivelists(hostAssocSym, ompFlag1, symbol, ompFlag2);
            }
          }
        }
      }
    }
  }
}

void OmpAttributeVisitor::ResolveOmpCommonBlock(
    const parser::Name &name, Symbol::Flag ompFlag) {
  bool cbResolved{false};
  if (name.symbol) {
    if (auto *details{name.symbol->detailsIf<CommonBlockDetails>()}) {
      if (!details->objects().empty()) {
        // Common block already resolved
        cbResolved = true;
      }
    }
  }

  parser::Name cbName{name};
  Symbol *originalCB{ResolveOmpCommonBlockName(&cbName)};
  if (auto *symbol{cbResolved ? name.symbol : originalCB}) {
    bool allowRepeatedAppearance{false};
    if (!dataCopyingAttributeFlags.test(ompFlag)) {
      const Symbol::Flags mapFlags{Symbol::Flag::OmpMapTo,
          Symbol::Flag::OmpMapFrom, Symbol::Flag::OmpMapToFrom,
          Symbol::Flag::OmpMapStorage, Symbol::Flag::OmpMapDelete};
      const Symbol *commonBlock{&symbol->GetUltimate()};
      auto [it, inserted]{
          GetContext().commonBlockClauseFlags.try_emplace(commonBlock)};
      bool isTargetData{
          GetContext().directive == llvm::omp::Directive::OMPD_target_data};
      Symbol::Flags allowedRepeatFlags{mapFlags};
      if (isTargetData) {
        allowedRepeatFlags.set(Symbol::Flag::OmpUseDeviceAddr);
      }
      allowRepeatedAppearance = !inserted &&
          (it->second & ~allowedRepeatFlags).none() &&
          (mapFlags.test(ompFlag) ||
              (isTargetData && ompFlag == Symbol::Flag::OmpUseDeviceAddr &&
                  !it->second.test(Symbol::Flag::OmpUseDeviceAddr)));
      it->second.set(ompFlag);
    }
    // 2.15.3 When a named common block appears in a list, it has the
    // same meaning as if every explicit member of the common block
    // appeared in the list
    auto &details{symbol->get<CommonBlockDetails>()};
    bool cbCloned{cbResolved && name.symbol != originalCB};
    bool cloneCommonBlock{dataSharingAttributeFlags.test(ompFlag) && !cbCloned};
    CommonBlockDetails cloneDetails{symbol->name()};
    for (auto [index, object] : llvm::enumerate(details.objects())) {
      if (auto *resolvedObject{ResolveOmp(*object, ompFlag, currScope())}) {
        if (dataCopyingAttributeFlags.test(ompFlag)) {
          CheckDataCopyingClause(name, *resolvedObject, ompFlag);
        } else {
          if (!allowRepeatedAppearance) {
            CheckMultipleAppearances(name, *resolvedObject, ompFlag);
          }
          AddToContextObjectWithExplicitDSA(*resolvedObject, ompFlag);
        }
        if (cloneCommonBlock) {
          cloneDetails.add_object(*resolvedObject);
        } else {
          details.replace_object(*resolvedObject, index);
        }

        // Propagate the flag to symbols in the equivalence set
        if (ompFlag == Symbol::Flag::OmpThreadprivate) {
          PropagateOmpFlagToEquivalenceSet(*resolvedObject, ompFlag);
        }
      }
    }
    if (cloneCommonBlock) {
      name.symbol = &currScope().MakeSymbol(
          symbol->name(), symbol->attrs(), std::move(cloneDetails));
    } else {
      name.symbol = symbol;
    }
  } else {
    context_.Say(name.source, // 2.15.3
        "COMMON block must be declared in the same scoping unit in which the OpenMP directive or clause appears"_err_en_US);
  }
}

void OmpAttributeVisitor::ResolveOmpObject(
    const parser::OmpObject &ompObject, Symbol::Flag ompFlag) {
  common::visit( //
      common::visitors{
          [&](const parser::Designator &designator) {
            ResolveOmpDesignator(designator, ompFlag);
          },
          [&](const parser::Name &name) { // common block
            ResolveOmpCommonBlock(name, ompFlag);
          },
          [&](const parser::OmpLocator &ref) {
            // Do nothing here.
          },
          [&](const parser::OmpObject::Invalid &invalid) {
            switch (invalid.v) {
              SWITCH_COVERS_ALL_CASES
            case parser::OmpObject::Invalid::Kind::BlankCommonBlock:
              context_.Say(invalid.source,
                  "Blank common blocks are not allowed as directive or clause arguments"_err_en_US);
              break;
            }
          },
      },
      ompObject.u);
}

Symbol *OmpAttributeVisitor::ResolveOmp(
    const parser::Name &name, Symbol::Flag ompFlag, Scope &scope) {
  if (ompFlagsRequireNewSymbol.test(ompFlag)) {
    return DeclareAccessEntity(name, ompFlag, scope);
  } else {
    return DeclareOrMarkOtherAccessEntity(name, ompFlag);
  }
}

Symbol *OmpAttributeVisitor::ResolveOmp(
    Symbol &symbol, Symbol::Flag ompFlag, Scope &scope) {
  if (ompFlagsRequireNewSymbol.test(ompFlag)) {
    return DeclareAccessEntity(symbol, ompFlag, scope);
  } else {
    return DeclareOrMarkOtherAccessEntity(symbol, ompFlag);
  }
}

Symbol *OmpAttributeVisitor::ResolveOmpCommonBlockName(
    const parser::Name *name) {
  if (!name) {
    return nullptr;
  }
  if (auto *cb{GetProgramUnitOrBlockConstructContaining(GetContext().scope)
              .FindCommonBlock(name->source)}) {
    name->symbol = cb;
    return cb;
  }
  return nullptr;
}

void OmpAttributeVisitor::ResolveOmpNameList(
    const std::list<parser::Name> &nameList, Symbol::Flag ompFlag) {
  for (const auto &name : nameList) {
    ResolveOmpName(name, ompFlag);
  }
}

void OmpAttributeVisitor::ResolveOmpName(
    const parser::Name &name, Symbol::Flag ompFlag) {
  if (ResolveName(&name)) {
    if (auto *resolvedSymbol{ResolveOmp(name, ompFlag, currScope())}) {
      if (dataSharingAttributeFlags.test(ompFlag)) {
        AddToContextObjectWithExplicitDSA(*resolvedSymbol, ompFlag);
      }
    }
  } else if (ompFlag == Symbol::Flag::OmpCriticalLock) {
    const auto pair{
        GetContext().scope.try_emplace(name.source, Attrs{}, UnknownDetails{})};
    CHECK(pair.second);
    name.symbol = &pair.first->second.get();
  }
}

void OmpAttributeVisitor::PropagateOmpFlagToEquivalenceSet(
    const Symbol &symbol, Symbol::Flag ompFlag) {
  // Find the equivalence set containing this symbol
  if (const EquivalenceSet *eqSet{FindEquivalenceSet(symbol)}) {
    // Propagate the flag to all symbols in the equivalence set
    for (const EquivalenceObject &eqObj : *eqSet) {
      Symbol &eqSymbol{eqObj.symbol};

      // Skip the symbol itself (already has the flag)
      if (&eqSymbol == &symbol) {
        continue;
      }

      // Set the OpenMP flag on the equivalenced symbol
      if (Symbol * resolvedSymbol{ResolveOmp(eqSymbol, ompFlag, currScope())}) {
        // Also add to the context if needed
        AddToContextObjectWithExplicitDSA(*resolvedSymbol, ompFlag);
      }
    }
  }
}

Symbol *OmpAttributeVisitor::ResolveName(const parser::Name *name) {
  // TODO: why is the symbol not properly resolved by name resolution?
  if (auto *resolvedSymbol{
          name ? GetContext().scope.FindSymbol(name->source) : nullptr}) {
    name->symbol = resolvedSymbol;
    return resolvedSymbol;
  } else {
    return nullptr;
  }
}

Symbol *OmpAttributeVisitor::DeclareOrMarkOtherAccessEntity(
    const parser::Name &name, Symbol::Flag ompFlag) {
  Symbol *prev{currScope().FindSymbol(name.source)};
  if (!name.symbol || !prev) {
    return nullptr;
  } else if (prev != name.symbol) {
    name.symbol = prev;
  }
  return DeclareOrMarkOtherAccessEntity(*prev, ompFlag);
}

Symbol *OmpAttributeVisitor::DeclareOrMarkOtherAccessEntity(
    Symbol &object, Symbol::Flag ompFlag) {
  object.set(ompFlag);
  return &object;
}

void OmpAttributeVisitor::CheckMultipleAppearances(
    const parser::Name &name, const Symbol &symbol, Symbol::Flag ompFlag) {
  const Symbol &ultimate{symbol.GetUltimate()};
  if (HasDataSharingAttributeObject(ultimate) &&
      !WithMultipleAppearancesOmpException(symbol, ompFlag)) {
    context_.Say(name.source,
        "'%s' appears in more than one data-sharing clause "
        "on the same OpenMP directive"_err_en_US,
        name.ToString());
  } else {
    AddDataSharingAttributeObject(ultimate);
  }
}

void OmpAttributeVisitor::CheckDataCopyingClause(
    const parser::Name &name, const Symbol &symbol, Symbol::Flag ompFlag) {
  if (ompFlag == Symbol::Flag::OmpCopyIn) {
    // List of items/objects that can appear in a 'copyin' clause must be
    // 'threadprivate'
    if (!IsSymbolThreadprivate(symbol)) {
      context_.Say(name.source,
          "Non-THREADPRIVATE object '%s' in COPYIN clause"_err_en_US,
          symbol.name());
    }
  } else if (ompFlag == Symbol::Flag::OmpCopyPrivate &&
      GetContext().directive == llvm::omp::Directive::OMPD_single) {
    // A list item that appears in a 'copyprivate' clause may not appear on a
    // 'private' or 'firstprivate' clause on a single construct
    if (IsObjectWithDSA(symbol) &&
        (symbol.test(Symbol::Flag::OmpPrivate) ||
            symbol.test(Symbol::Flag::OmpFirstPrivate))) {
      context_.Say(name.source,
          "COPYPRIVATE variable '%s' may not appear on a PRIVATE or "
          "FIRSTPRIVATE clause on a SINGLE construct"_err_en_US,
          symbol.name());
    } else if (!IsSymbolThreadprivate(symbol) && !IsSymbolPrivate(symbol)) {
      // List of items/objects that can appear in a 'copyprivate' clause must be
      // either 'private' or 'threadprivate' in enclosing context.
      context_.Say(name.source,
          "COPYPRIVATE variable '%s' is not PRIVATE or THREADPRIVATE in "
          "outer context"_err_en_US,
          symbol.name());
    }
  }
}

void OmpAttributeVisitor::CheckObjectIsPrivatizable(
    const parser::Name &name, const Symbol &symbol, Symbol::Flag ompFlag) {
  const auto &ultimateSymbol{symbol.GetUltimate()};
  llvm::StringRef clauseName{"PRIVATE"};
  if (ompFlag == Symbol::Flag::OmpFirstPrivate) {
    clauseName = "FIRSTPRIVATE";
  } else if (ompFlag == Symbol::Flag::OmpLastPrivate) {
    clauseName = "LASTPRIVATE";
  } else if (ompFlag == Symbol::Flag::OmpLinear) {
    clauseName = "LINEAR";
  }

  if (SymbolOrEquivalentIsInNamelist(symbol)) {
    context_.Say(name.source,
        "Variable '%s' in NAMELIST cannot be in a %s clause"_err_en_US,
        name.ToString(), clauseName);
  }

  if (ultimateSymbol.has<AssocEntityDetails>()) {
    context_.Say(name.source,
        "Variable '%s' in ASSOCIATE cannot be in a %s clause"_err_en_US,
        name.ToString(), clauseName);
  }

  if (stmtFunctionExprSymbols_.find(ultimateSymbol) !=
      stmtFunctionExprSymbols_.end()) {
    context_.Say(name.source,
        "Variable '%s' in statement function expression cannot be in a "
        "%s clause"_err_en_US,
        name.ToString(), clauseName);
  }
}

void OmpAttributeVisitor::AddOmpRequiresToScope(Scope &scope,
    const llvm::omp::Clauses &reqs,
    const std::optional<common::OmpMemoryOrderType> &memOrder) {
  llvm::omp::Version version{context_.langOptions().getOpenMPVersion()};
  const Scope &programUnit{omp::GetProgramUnit(scope)};

  if (auto *symbol{const_cast<Symbol *>(programUnit.symbol())}) {
    common::visit(
        [&](auto &details) {
          if constexpr (std::is_convertible_v<decltype(&details),
                            WithOmpDeclarative *>) {
            if (reqs.any()) {
              details.set_ompRequires(reqs | details.ompRequires());
              details.set_version(version);
            }
            if (memOrder) {
              if (auto &admo{details.ompAtomicDefaultMemOrder()};
                  admo && *admo != *memOrder) {
                context_.Say(programUnit.sourceRange(),
                    "Conflicting '%s' REQUIRES clauses found in compilation unit"_err_en_US,
                    parser::omp::GetUpperName(
                        llvm::omp::Clause::OMPC_atomic_default_mem_order,
                        version));
              }
              details.set_ompAtomicDefaultMemOrder(*memOrder);
            }
          }
        },
        symbol->details());
  }
}

void OmpAttributeVisitor::CreateImplicitSymbols(
    const parser::Name &name, const Symbol *symbol) {
  if (!omp::IsPrivatizable(*symbol)) {
    return;
  }

  LLVM_DEBUG(llvm::dbgs() << "CreateImplicitSymbols: " << *symbol << '\n');

  // Implicitly determined DSAs
  // OMP 5.2 5.1.1 - Variables Referenced in a Construct
  Symbol *lastDeclSymbol = nullptr;
  Symbol::Flags prevDSA;
  bool checkDefaultNone = false;
  for (int dirDepth{0}; dirDepth < (int)dirContext_.size(); ++dirDepth) {
    DirContext &dirContext = dirContext_[dirDepth];
    Symbol::Flags dsa;

    Scope &scope{context_.FindScope(dirContext.directiveSource)};
    // Skip constructs that enclose the symbol declaration (e.g. in a nested
    // BLOCK).
    if (IsLocalInsideScope(symbol->GetUltimate(), scope)) {
      continue;
    }

    auto initSymbolDSA = [&](const Symbol *sym, Symbol::Flags &dsa) {
      auto it{scope.find(sym->name())};
      if (it != scope.end()) {
        // There is already a symbol in the current scope, use its DSA.
        dsa = GetSymbolDSA(*it->second);
      } else {
        for (auto symMap : dirContext.objectWithDSA) {
          if (symMap.first->name() == sym->name()) {
            // `sym` already has a data-sharing attribute in the current
            // context, use it.
            dsa.set(symMap.second);
            break;
          }
        }
      }
    };
    initSymbolDSA(symbol, dsa);

    // When handling each implicit rule for a given symbol, one of the
    // following actions may be taken:
    // 1. Declare a new private or shared symbol.
    // 2. Use the last declared symbol, by inserting a new symbol in the
    //    scope being processed, associated with it.
    //    If no symbol was declared previously, then no association is needed
    //    and the symbol from the enclosing scope will be inherited by the
    //    current one.
    //
    // Because of how symbols are collected in lowering, not inserting a new
    // symbol in the second case could lead to the conclusion that a symbol
    // from an enclosing construct was declared in the current construct,
    // which would result in wrong privatization code being generated.
    // Consider the following example:
    //
    // !$omp parallel default(private)              ! p1
    //   !$omp parallel default(private) shared(x)  ! p2
    //     x = 10
    //   !$omp end parallel
    // !$omp end parallel
    //
    // If a new x symbol was not inserted in the inner parallel construct
    // (p2), it would use the x symbol definition from the enclosing scope.
    // Then, when p2's default symbols were collected in lowering, the x
    // symbol from the outer parallel construct (p1) would be collected, as
    // it would have the private flag set.
    // This would make x appear to be defined in p2, causing it to be
    // privatized in p2 and its privatization in p1 to be skipped.
    auto makeSymbol = [&](Symbol::Flags flags) {
      const Symbol *hostSymbol =
          lastDeclSymbol ? lastDeclSymbol : &symbol->GetUltimate();
      assert(flags.LeastElement());
      Symbol::Flag flag = *flags.LeastElement();
      lastDeclSymbol = DeclareNewAccessEntity(symbol->name(), *hostSymbol, flag,
          context_.FindScope(dirContext.directiveSource));
      lastDeclSymbol->flags() |= flags;
      return lastDeclSymbol;
    };
    auto useLastDeclSymbol = [&]() {
      if (lastDeclSymbol) {
        const Symbol *hostSymbol =
            lastDeclSymbol ? lastDeclSymbol : &symbol->GetUltimate();
        MakeAssocSymbol(hostSymbol->name(), *hostSymbol,
            context_.FindScope(dirContext.directiveSource));
      }
    };

#ifndef NDEBUG
    auto printImplicitRule = [&](const char *id) {
      LLVM_DEBUG(llvm::dbgs() << "\t" << id << ": dsa: " << dsa << '\n');
      LLVM_DEBUG(
          llvm::dbgs() << "\t\tScope: " << dbg::ScopeSourcePos(scope) << '\n');
    };
#define PRINT_IMPLICIT_RULE(id) printImplicitRule(id)
#else
#define PRINT_IMPLICIT_RULE(id)
#endif

    bool taskGenDir = llvm::omp::taskGeneratingSet.test(dirContext.directive);
    bool targetDir = llvm::omp::allTargetSet.test(dirContext.directive);
    bool parallelDir = llvm::omp::topParallelSet.test(dirContext.directive);
    bool teamsDir = llvm::omp::allTeamsSet.test(dirContext.directive);

    const Symbol *crayPtr = nullptr;
    Symbol::Flags crayPtrDSA;
    if (symbol->GetUltimate().test(Symbol::Flag::CrayPointee)) {
      crayPtr =
          currScope().FindSymbol(semantics::GetCrayPointer(*symbol).name());
      if (crayPtr) {
        initSymbolDSA(crayPtr, crayPtrDSA);
      }
    }
    if (dsa.none() && crayPtrDSA.none() &&
        dirContext.defaultDSA == Symbol::Flag::OmpNone) {
      checkDefaultNone = true;
    }
    bool hasDefaultNoneError{false};
    if (checkDefaultNone) {
      auto defaultNoneError = [&](parser::CharBlock loc, const Symbol *sym) {
        if (crayPtr) {
          context_.Say(loc,
              "The DEFAULT(NONE) clause requires that the Cray Pointer '%s' must be listed in a data-sharing attribute clause"_err_en_US,
              crayPtr->name());
        } else {
          context_.Say(loc,
              "The DEFAULT(NONE) clause requires that '%s' must be listed in a data-sharing attribute clause"_err_en_US,
              sym->name());
        }
        hasDefaultNoneError = true;
      };
      Symbol *curSymbol{nullptr};
      if (auto it{scope.find(symbol->name())}; it != scope.end()) {
        curSymbol = &*it->second;
      }
      // Setting the DSA of a symbol with OmpNone DSA in the enclosing construct
      // is allowed when:
      // - The DSA is private (no read or write to the original variable).
      // - The DSA is predetermined (should only private be allowed?).
      // - The DSA is implicit. The standard seems to allow this only for
      //   variables that are not referenced in the construct
      //   (OpenMP 6.0 - 7.5.1 default Clause), but current implementation
      //   allows the DSA to be implicitly set by a non-leaf directive.
      if (dsa.test(Symbol::Flag::OmpPrivate) ||
          crayPtrDSA.test(Symbol::Flag::OmpPrivate)) {
        checkDefaultNone = false;
      } else if ((dsa.any() && curSymbol &&
                     curSymbol->test(Symbol::Flag::OmpExplicit)) ||
          (crayPtrDSA.any() && crayPtr &&
              crayPtr->test(Symbol::Flag::OmpExplicit))) {
        defaultNoneError(dirContext.directiveSource, symbol);
      } else if (dsa.none() && crayPtrDSA.none() &&
          dirDepth == (int)dirContext_.size() - 1) {
        defaultNoneError(name.source, symbol);
      }
    }

    if (dsa.any()) {
      if (parallelDir || taskGenDir || teamsDir) {
        Symbol *prevDeclSymbol{lastDeclSymbol};
        // NOTE As `dsa` will match that of the symbol in the current scope
        //      (if any), we won't override the DSA of any existing symbol.
        if ((dsa & dataSharingAttributeFlags).any()) {
          makeSymbol(dsa);
        }
        // Fix host association of explicit symbols, as they can be created
        // before implicit ones in enclosing scope.
        if (prevDeclSymbol && prevDeclSymbol != lastDeclSymbol &&
            lastDeclSymbol->test(Symbol::Flag::OmpExplicit)) {
          const auto *hostAssoc{lastDeclSymbol->detailsIf<HostAssocDetails>()};
          if (hostAssoc && hostAssoc->symbol() != *prevDeclSymbol) {
            lastDeclSymbol->set_details(HostAssocDetails{*prevDeclSymbol});
          }
        }
      }
      prevDSA = dsa;
      PRINT_IMPLICIT_RULE("0) already has DSA");
      continue;
    }

    // NOTE Because of how lowering uses OmpImplicit flag, we can only set it
    //      for symbols with private DSA.
    //      Also, as the default clause is handled separately in lowering,
    //      don't mark its symbols with OmpImplicit either.
    //      Ideally, lowering should be changed and all implicit symbols
    //      should be marked with OmpImplicit.

    if (dirContext.defaultDSA == Symbol::Flag::OmpPrivate ||
        dirContext.defaultDSA == Symbol::Flag::OmpFirstPrivate ||
        dirContext.defaultDSA == Symbol::Flag::OmpShared ||
        (dirContext.defaultDSA == Symbol::Flag::OmpNone &&
            !hasDefaultNoneError)) {
      // 1) default
      // Allowed only with parallel, teams and task generating constructs.
      if (!parallelDir && !taskGenDir && !teamsDir) {
        return;
      }
      dsa = {dirContext.defaultDSA};
      if (dirContext.defaultDSA != Symbol::Flag::OmpNone) {
        makeSymbol(dsa);
      }
      PRINT_IMPLICIT_RULE("1) default");
    } else if (parallelDir) {
      // 2) parallel -> shared
      dsa = {Symbol::Flag::OmpShared};
      makeSymbol(dsa);
      PRINT_IMPLICIT_RULE("2) parallel");
    } else if (!taskGenDir && !targetDir) {
      // 3) enclosing context
      dsa = prevDSA;
      useLastDeclSymbol();
      PRINT_IMPLICIT_RULE("3) enclosing context");
    } else if (targetDir) {
      // 4) not mapped target variable  -> firstprivate
      //    - i.e. implicit, but meets OpenMP specification rules for
      //    firstprivate "promotion"
      if (enableDelayedPrivatizationStaging &&
          IsTargetCaptureImplicitlyFirstprivatizeable(*symbol, prevDSA,
              dataSharingAttributeFlags, dataMappingAttributeFlags,
              dirContext.defaultMap)) {
        prevDSA.set(Symbol::Flag::OmpImplicit);
        prevDSA.set(Symbol::Flag::OmpFirstPrivate);
        makeSymbol(prevDSA);
      }
      dsa = prevDSA;
      PRINT_IMPLICIT_RULE("4) not mapped target variable  -> firstprivate");
    } else if (taskGenDir) {
      // TODO 5) dummy arg in orphaned taskgen construct -> firstprivate
      if (prevDSA.test(Symbol::Flag::OmpShared) ||
          (HasStaticStorageDuration(*symbol) &&
              (prevDSA & dataSharingAttributeFlags).none())) {
        // 6) shared in enclosing context -> shared
        dsa = {Symbol::Flag::OmpShared};
        makeSymbol(dsa);
        PRINT_IMPLICIT_RULE("6) taskgen: shared");
      } else {
        // 7) firstprivate
        dsa = {Symbol::Flag::OmpFirstPrivate};
        makeSymbol(dsa)->set(Symbol::Flag::OmpImplicit);
        PRINT_IMPLICIT_RULE("7) taskgen: firstprivate");
      }
    }
    if (hasDefaultNoneError &&
        (dsa.none() || dsa == Symbol::Flags{Symbol::Flag::OmpNone})) {
      // Set DSA to avoid reporting the same error multiple times.
      dsa = {Symbol::Flag::OmpShared};
      makeSymbol(dsa);
    }
    prevDSA = dsa;
  }
}

void OmpAttributeVisitor::AddToContextObjectWithExplicitDSA(
    Symbol &symbol, Symbol::Flag flag) {
  AddToContextObjectWithDSA(symbol, flag);
  if (dataSharingAttributeFlags.test(flag)) {
    symbol.set(Symbol::Flag::OmpExplicit);
  }
}

#ifndef NDEBUG

static llvm::raw_ostream &operator<<(
    llvm::raw_ostream &os, const Symbol::Flags &flags) {
  flags.Dump(os, Symbol::EnumToString);
  return os;
}

namespace dbg {

static llvm::raw_ostream &operator<<(
    llvm::raw_ostream &os, std::optional<parser::SourcePosition> srcPos) {
  if (srcPos) {
    os << *srcPos.value().path << ":" << srcPos.value().line << ": ";
  }
  return os;
}

static std::optional<parser::SourcePosition> GetSourcePosition(
    const Fortran::semantics::Scope &scope,
    const Fortran::parser::CharBlock &src) {
  parser::AllCookedSources &allCookedSources{
      scope.context().allCookedSources()};
  if (std::optional<parser::ProvenanceRange> prange{
          allCookedSources.GetProvenanceRange(src)}) {
    return allCookedSources.allSources().GetSourcePosition(prange->start());
  }
  return std::nullopt;
}

// Returns a string containing the source location of `scope` followed by
// its first source line.
static std::string ScopeSourcePos(const Fortran::semantics::Scope &scope) {
  const parser::CharBlock &sourceRange{scope.sourceRange()};
  std::string src{sourceRange.ToString()};
  size_t nl{src.find('\n')};
  std::string str;
  llvm::raw_string_ostream ss{str};

  ss << GetSourcePosition(scope, sourceRange) << src.substr(0, nl);
  return str;
}

static void DumpAssocSymbols(llvm::raw_ostream &os, const Symbol &sym) {
  os << '\t' << sym << '\n';
  os << "\t\tOwner: " << ScopeSourcePos(sym.owner()) << '\n';
  if (const auto *details{sym.detailsIf<HostAssocDetails>()}) {
    DumpAssocSymbols(os, details->symbol());
  }
}

} // namespace dbg

#endif

} // namespace Fortran::semantics
