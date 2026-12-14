//===-- PFTBuilder.cpp ----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Lower/PFTBuilder.h"
#include "flang/Evaluate/intrinsics.h"
#include "flang/Evaluate/traverse.h"
#include "flang/Lower/LoweringOptions.h"
#include "flang/Lower/Support/Utils.h"
#include "flang/Optimizer/Support/InternalNames.h"
#include "flang/Parser/dump-parse-tree.h"
#include "flang/Parser/openmp-utils.h"
#include "flang/Parser/parse-tree-visitor.h"
#include "flang/Semantics/openmp-utils.h"
#include "flang/Semantics/semantics.h"
#include "flang/Semantics/tools.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/IntervalMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include <algorithm>
#include <limits>
#include <variant>

#define DEBUG_TYPE "flang-pft"

static llvm::cl::opt<bool> clDisableStructuredFir(
    "no-structured-fir", llvm::cl::desc("disable generation of structured FIR"),
    llvm::cl::init(false), llvm::cl::Hidden);

llvm::cl::opt<bool> wrapUnstructuredConstructsInExecuteRegion(
    "wrap-unstructured-constructs-in-execute-region", llvm::cl::init(true),
    llvm::cl::desc("try to wrap unstructured constructs' CFGs in "
                   "self-contained MLIR regions"));

using namespace Fortran;

static void detectStructuredWithUnstructuredInternals(
    Fortran::lower::pft::FunctionLikeUnit &unit);

namespace {
static llvm::cl::opt<bool> lowerDoWhileToSCFWhile(
    "lower-do-while-to-scf-while", llvm::cl::init(false),
    llvm::cl::desc("lower structured DO WHILE loops to scf.while"),
    llvm::cl::Hidden);
/// Helpers to unveil parser node inside Fortran::parser::Statement<>,
/// Fortran::parser::UnlabeledStatement, and Fortran::common::Indirection<>
template <typename A>
struct RemoveIndirectionHelper {
  using Type = A;
};
template <typename A>
struct RemoveIndirectionHelper<common::Indirection<A>> {
  using Type = A;
};

template <typename A>
struct UnwrapStmt {
  static constexpr bool isStmt{false};
};
template <typename A>
struct UnwrapStmt<parser::Statement<A>> {
  static constexpr bool isStmt{true};
  using Type = typename RemoveIndirectionHelper<A>::Type;
  constexpr UnwrapStmt(const parser::Statement<A> &a)
      : unwrapped{removeIndirection(a.statement)}, position{a.source},
        label{a.label} {}
  const Type &unwrapped;
  parser::CharBlock position;
  std::optional<parser::Label> label;
};
template <typename A>
struct UnwrapStmt<parser::UnlabeledStatement<A>> {
  static constexpr bool isStmt{true};
  using Type = typename RemoveIndirectionHelper<A>::Type;
  constexpr UnwrapStmt(const parser::UnlabeledStatement<A> &a)
      : unwrapped{removeIndirection(a.statement)}, position{a.source} {}
  const Type &unwrapped;
  parser::CharBlock position;
  std::optional<parser::Label> label;
};

#ifndef NDEBUG
void dumpScope(const semantics::Scope *scope, int depth = -1);
#endif

/// Names from DO CONCURRENT SHARED lists or references implied by a symbol.
enum class SymbolVisitKind { SharedLocality, Dependencies };

/// Nodes the caller can handle instead of the default symbol traversal.
/// Pointers are valid only during the callback.
using SymbolVisit =
    std::variant<SymbolVisitKind, const lower::pft::SomeExpr *,
                 const evaluate::Assignment *, const evaluate::ProcedureRef *>;

/// Collect direct references and user-call arguments. Elemental intrinsics
/// and both BESSEL_JN/YN forms contribute arguments used to compute values.
/// Arguments used only for declared type, kind parameters or rank are skipped,
/// as are other intrinsics, intrinsic-module procedures, constructors and
/// coarray references.
struct DirectSymbolVisitor
    : public evaluate::AllTraverse<DirectSymbolVisitor, true> {
  using Base = evaluate::AllTraverse<DirectSymbolVisitor, true>;
  /// The callbacks and intrinsic table must remain valid throughout this
  /// expression traversal.
  explicit DirectSymbolVisitor(
      llvm::function_ref<void(const semantics::Symbol &)> callback,
      const evaluate::IntrinsicProcTable &intrinsics,
      llvm::function_ref<bool(const semantics::Symbol &)> inIntrinsicModule)
      : Base{*this}, callback{callback}, intrinsics{intrinsics},
        inIntrinsicModule{inIntrinsicModule} {}
  using Base::operator();
  /// Stream each direct symbol occurrence without building subtree sets.
  bool operator()(const semantics::Symbol &symbol) const {
    callback(symbol);
    return true;
  }
  /// Computed derived constants cannot add direct storage uses.
  bool operator()(
      const evaluate::Constant<evaluate::Type<common::TypeCategory::Derived>> &)
      const {
    return true;
  }
  /// TODO: Collect runtime operands of coindexed references.
  bool operator()(const evaluate::CoarrayRef &) const { return true; }
  /// Visit call arguments and a procedure-component base, not the procedure
  /// name. Intrinsic arguments are filtered below.
  bool operator()(const evaluate::ProcedureRef &call) const {
    if (const auto *component = call.proc().GetComponent())
      if (!(*this)(component->base()))
        return false;
    const auto &arguments = call.arguments();
    if (arguments.empty())
      return true;
    // TODO: Classify runtime arguments of other intrinsic procedures before
    // traversing them.
    if (const auto *intrinsic = call.proc().GetSpecificIntrinsic()) {
      const auto &characteristics = intrinsic->characteristics.value();
      // Classification is by name: the three-argument BESSEL_JN/YN forms are
      // included with their elemental forms and need all three argument values.
      if (!characteristics.IsFunction() ||
          intrinsics.GetIntrinsicClass(intrinsic->name) !=
              evaluate::IntrinsicClass::elementalFunction)
        return true;
      const auto &dummies = characteristics.dummyArguments;
      auto isInquiryOnly = [](const auto &dummy) {
        const auto *object =
            std::get_if<evaluate::characteristics::DummyDataObject>(&dummy.u);
        return object &&
               object->attrs.test(evaluate::characteristics::DummyDataObject::
                                      Attr::OnlyIntrinsicInquiry);
      };
      // Folding IZEXT/JZEXT into IAND adds a mask argument without updating
      // the original parameter list, so argument counts can differ.
      if (arguments.size() != dummies.size()) {
        if (llvm::any_of(dummies, isInquiryOnly))
          return true;
        return (*this)(arguments);
      }
      // Resolved actuals follow dummy order, including keyword arguments.
      for (auto [argument, dummy] : llvm::zip_equal(arguments, dummies)) {
        if (isInquiryOnly(dummy))
          continue;
        if (!(*this)(argument))
          return false;
      }
      return true;
    } else if (const auto *symbol = call.proc().GetSymbol()) {
      if (inIntrinsicModule(*symbol))
        return true;
    }
    return (*this)(arguments);
  }
  /// Visit a defined assignment's arguments once, or both intrinsic operands.
  bool operator()(const evaluate::Assignment &assignment) const {
    if (const auto *call = std::get_if<evaluate::ProcedureRef>(&assignment.u))
      return (*this)(*call);
    return Base::operator()(assignment);
  }
  /// TODO: Collect component values and runtime derived-type parameters.
  bool operator()(const evaluate::StructureConstructor &) const { return true; }
  /// TODO: Collect array elements and implied-DO bounds; CHARACTER length
  /// expressions need an explicit visit.
  template <typename A>
  bool operator()(const evaluate::ArrayConstructor<A> &) const {
    return true;
  }

private:
  llvm::function_ref<void(const semantics::Symbol &)> callback;
  const evaluate::IntrinsicProcTable &intrinsics;
  llvm::function_ref<bool(const semantics::Symbol &)> inIntrinsicModule;
};

/// Visit symbol references with an optional hook before entering subtrees.
template <typename A>
void visitSymbols(const A &node,
                  llvm::function_ref<void(const semantics::Symbol &)> callback,
                  llvm::function_ref<bool(SymbolVisit)> preVisit = {});

/// Select small MAIN scalars directly used inside explicit host PARALLEL
/// regions during PFT construction, before host associations are classified.
/// Offload constructs and metadirectives conservatively disable selection
/// for MAIN, so host and device procedures use identical capture layouts.
class MainGlobalAnalysis {
public:
  /// The intrinsic table must outlive the analysis. Disabled analyses skip
  /// symbol collection and scope traversal.
  MainGlobalAnalysis(bool enabled,
                     const evaluate::IntrinsicProcTable &intrinsics)
      : enabled{enabled}, intrinsics{intrinsics} {}
  /// Track MAIN and all its internal procedures for scalar collection.
  void enterFunction(const lower::pft::FunctionLikeUnit &unit) {
    if (!enabled)
      return;
    const auto &scope = unit.getScope();
    relevant = unit.isMainProgram();
    if (relevant) {
      mainScope = &scope;
      // Bare MAIN SAVE already gives every eligible object global storage.
      if (scope.hasSAVE()) {
        enabled = false;
        relevant = false;
        return;
      }
    }
    // An internal procedure cannot contain another internal procedure, so
    // only the immediate PFT parent can be MAIN.
    if (!relevant && mainScope)
      if (const auto *host =
              unit.parent.getIf<lower::pft::FunctionLikeUnit>()) {
        relevant = host->isMainProgram();
      }
    if (relevant && scope.symbol()) {
      const auto &symbol = *scope.symbol();
      if (symbol.test(semantics::Symbol::Flag::OmpDeclareTarget))
        unsupported = true;
    }
  }
  /// Detect offload data directives, DECLARE TARGET and metadirectives.
  /// TARGET constructs, standalone or combined, are handled by enterOpenMP().
  void directive(llvm::omp::Directive id) {
    if (!relevant || unsupported)
      return;
    switch (id) {
    case llvm::omp::Directive::OMPD_metadirective:
    case llvm::omp::Directive::OMPD_declare_target:
    case llvm::omp::Directive::OMPD_target_data:
    case llvm::omp::Directive::OMPD_target_enter_data:
    case llvm::omp::Directive::OMPD_target_exit_data:
    case llvm::omp::Directive::OMPD_target_update:
      unsupported = true;
      return;
    default:
      return;
    }
  }
  /// Track nesting independently of fallback state, keeping entry and exit
  /// balanced when an unsupported context is encountered inside PARALLEL.
  void enterOpenMP(const parser::OpenMPConstruct &construct) {
    if (!relevant)
      return;
    bool parallel = false;
    for (auto leaf : llvm::omp::getLeafConstructsOrSelf(
             parser::omp::GetOmpDirectiveName(construct).v)) {
      parallel |= leaf == llvm::omp::Directive::OMPD_parallel;
      unsupported |= leaf == llvm::omp::Directive::OMPD_target;
    }
    parallels.push_back(parallel);
    parallelDepth += parallel;
  }
  /// Restore the enclosing PARALLEL nesting after its PFT construct.
  void exitOpenMP() {
    if (relevant) {
      parallelDepth -= parallels.back();
      parallels.pop_back();
    }
  }
  /// Visit statements inside PARALLEL, including WHERE/FORALL statements
  /// without separate PFT entries. OpenMP clause lists are skipped; IF actions
  /// have their own PFT entries.
  template <typename A>
  void collect(const A &node) {
    if (!relevant || unsupported || !parallelDepth)
      return;
    auto collectSymbol = [&](const semantics::Symbol &symbol) {
      const auto *original = root(symbol);
      if (&original->owner() == mainScope)
        objects.insert(original);
    };
    auto inIntrinsicModule = [&](const semantics::Symbol &symbol) {
      return isIntrinsicModuleProcedure(symbol);
    };
    DirectSymbolVisitor expressions{collectSymbol, intrinsics,
                                    inIntrinsicModule};
    // Use analyzed operands instead of their source names: the source walk
    // would also collect operands that this analysis deliberately skips.
    // SHARED locality lists and implicit dependencies do not select storage.
    auto preVisit = [&](SymbolVisit node) {
      return common::visit(
          common::visitors{[](SymbolVisitKind) { return false; },
                           [&](const auto *expr) {
                             expressions(*expr);
                             return false;
                           }},
          node);
    };
    if constexpr (std::is_same_v<A, lower::pft::Evaluation>) {
      node.visit([&](const auto &stmt) {
        if constexpr (std::is_same_v<std::decay_t<decltype(stmt)>,
                                     parser::IfStmt>)
          visitSymbols(std::get<parser::ScalarLogicalExpr>(stmt.t),
                       collectSymbol, preVisit);
        else if constexpr (lower::pft::isActionStmt<
                               std::decay_t<decltype(stmt)>> ||
                           lower::pft::isConstructStmt<
                               std::decay_t<decltype(stmt)>>)
          visitSymbols(stmt, collectSymbol, preVisit);
      });
    } else {
      visitSymbols(node, collectSymbol, preVisit);
    }
  }
  /// Return the eligible MAIN scalars after applying storage restrictions.
  /// Set iteration cannot affect independent decisions or declaration order.
  llvm::DenseSet<const semantics::Symbol *>
  finalize(const lower::pft::Program &program) {
    if (unsupported || objects.empty())
      return {};
    const auto candidateCount = objects.size();
    objects.remove_if([&](const semantics::Symbol *symbol) {
      return !canUseGlobal(*symbol, program);
    });
    if (objects.empty())
      return {};
    // EQUIVALENCE members share an allocation; this analysis does not move
    // whole allocation groups.
    for (const auto &set : mainScope->equivalenceSets())
      for (const auto &object : set)
        if (objects.erase(&object.symbol) && objects.empty())
          return {};
    // Semantic analysis fixes OpenMP data sharing. This conservative policy
    // excludes originals with private/locality copies anywhere in MAIN,
    // including uncalled procedures, to avoid analyzing each copy's storage.
    // Exclude NAMELIST members without analyzing their group descriptors.
    // LocalityReduce uses the original accumulator and can use global storage.
    const semantics::Symbol::Flags excluded{
        semantics::Symbol::Flag::OmpPrivate,
        semantics::Symbol::Flag::OmpFirstPrivate,
        semantics::Symbol::Flag::OmpLastPrivate,
        semantics::Symbol::Flag::OmpLinear,
        semantics::Symbol::Flag::OmpReduction,
        semantics::Symbol::Flag::OmpInReduction,
        semantics::Symbol::Flag::OmpGroupPrivate,
        semantics::Symbol::Flag::OmpCopyPrivate,
        semantics::Symbol::Flag::OmpPreDetermined,
        semantics::Symbol::Flag::LocalityLocal,
        semantics::Symbol::Flag::LocalityLocalInit,
        semantics::Symbol::Flag::InNamelist};
    llvm::SmallVector<const semantics::Scope *> scopes{mainScope};
    while (!scopes.empty()) {
      const auto *scope = scopes.pop_back_val();
      // This sweep only removes candidates; stop resolving after exhaustion.
      for (const auto &[name, symbol] : *scope)
        if ((symbol->flags() & excluded).any() &&
            objects.erase(root(*symbol)) && objects.empty())
          return {};
      for (const auto &child : scope->children())
        scopes.push_back(&child);
    }
    // When most candidates were rejected, keep a compact table for the
    // selection that lives throughout lowering.
    if (objects.size() < candidateCount - objects.size()) {
      llvm::DenseSet<const semantics::Symbol *> globals(objects.size());
      globals.insert(objects.begin(), objects.end());
      return globals;
    }
    return std::move(objects);
  }

private:
  /// Follow USE/host associations, caching shared parts of their chains.
  /// Return direct objects and ASSOCIATE entities without a cache lookup.
  const semantics::Symbol *root(const semantics::Symbol &symbol) {
    const auto *original = &symbol;
    llvm::SmallVector<const semantics::Symbol *> path;
    while (true) {
      const semantics::Symbol *next;
      if (const auto *details =
              original->detailsIf<semantics::HostAssocDetails>())
        next = &details->symbol();
      else if (const auto *details =
                   original->detailsIf<semantics::UseDetails>())
        next = &details->symbol();
      else
        break;
      if (auto it = roots.find(original); it != roots.end()) {
        original = it->second;
        break;
      }
      path.push_back(original);
      original = next;
    }
    for (const auto *entry : path)
      roots.try_emplace(entry, original);
    return original;
  }
  /// True for procedures owned by intrinsic modules. Cache scope ancestry so
  /// repeated calls do not walk the same parent scopes again.
  bool isIntrinsicModuleProcedure(const semantics::Symbol &symbol) {
    const auto *scope = &root(symbol)->owner();
    llvm::SmallVector<const semantics::Scope *> path;
    bool intrinsic = false;
    while (true) {
      if (auto it = intrinsicScopes.find(scope); it != intrinsicScopes.end()) {
        intrinsic = it->second;
        break;
      }
      path.push_back(scope);
      if (scope->IsModule()) {
        intrinsic = scope->parent().IsIntrinsicModules();
        break;
      }
      if (scope->IsGlobal() || scope->IsIntrinsicModules())
        break;
      scope = &scope->parent();
    }
    for (const auto *entry : path)
      intrinsicScopes.try_emplace(entry, intrinsic);
    return intrinsic;
  }
  /// Allow static storage for nonstatic intrinsic MAIN scalars of 1--32 bytes.
  /// Descriptor-backed objects, Cray pointers and special allocation rules
  /// require separate handling. Potential name collisions are excluded too.
  static bool canUseGlobal(const semantics::Symbol &symbol,
                           const lower::pft::Program &program) {
    // FIXME: Teach AddDebugInfo to recognize globals behind fir.volatile_cast
    // before promoting VOLATILE variables, to avoid duplicate local and global
    // debug entries.
    // See https://github.com/llvm/llvm-project/issues/238918.
    if (symbol.attrs().test(semantics::Attr::VOLATILE))
      return false;
    const auto name = toStringRef(symbol.name());
    // Avoid collisions between user globals and generated privatizer names.
    // FIXME: Remove the privatizer exclusions once naming is fixed.
    // See https://github.com/llvm/llvm-project/issues/236705.
    for (llvm::StringRef suffix : lower::privatizerSuffixes)
      if (name.contains(suffix))
        return false;
    // A coarray named x creates a global handle named x_coarray_handle.
    if (name.ends_with(fir::coarrayHandleSuffix))
      return false;
    const auto *object = symbol.detailsIf<semantics::ObjectEntityDetails>();
    const auto *type = symbol.GetType();
    return object && !object->IsArray() && type && type->AsIntrinsic() &&
           semantics::IsSmallMainProgramVariable(symbol) && symbol.size() &&
           !semantics::IsAllocatableOrPointer(symbol) &&
           !semantics::IsAutomatic(symbol) &&
           !lower::symbolIsGlobal(symbol, program) &&
           !symbol.test(semantics::Symbol::Flag::OmpThreadprivate) &&
           !symbol.test(semantics::Symbol::Flag::CrayPointer) &&
           !symbol.test(semantics::Symbol::Flag::CrayPointee) &&
           !symbol.test(
               semantics::Symbol::Flag::OmpDeclarativeAllocateDirective) &&
           !symbol.test(
               semantics::Symbol::Flag::OmpExecutableAllocateDirective);
  }
  bool enabled;
  const evaluate::IntrinsicProcTable &intrinsics;
  bool relevant = false;
  bool unsupported = false;
  const semantics::Scope *mainScope = nullptr;
  unsigned parallelDepth = 0;
  llvm::SmallVector<bool> parallels;
  llvm::DenseMap<const semantics::Symbol *, const semantics::Symbol *> roots;
  llvm::DenseMap<const semantics::Scope *, bool> intrinsicScopes;
  llvm::DenseSet<const semantics::Symbol *> objects;
};

/// The instantiation of a parse tree visitor (Pre and Post) is extremely
/// expensive in terms of compile and link time. So one goal here is to
/// limit the bridge to one such instantiation.
class PFTBuilder {
public:
  PFTBuilder(const semantics::SemanticsContext &semanticsContext,
             const lower::LoweringOptions &loweringOptions)
      : pgm{std::make_unique<lower::pft::Program>(
            semanticsContext.GetCommonBlocks())},
        semanticsContext{semanticsContext}, loweringOptions{loweringOptions},
        mainGlobals{
            loweringOptions.shouldPromoteOpenMPMainProgramScalars() &&
                semanticsContext.languageFeatures().IsEnabled(
                    common::LanguageFeature::OpenMP) &&
                !semanticsContext.langOptions().OpenMPSimd &&
                !semanticsContext.langOptions().OpenMPIsTargetDevice &&
                // TODO: Resolve OpenACC/CUDA device routines before choosing
                // storage, so host and device procedures use matching captures.
                !semanticsContext.languageFeatures().IsEnabled(
                    common::LanguageFeature::OpenACC) &&
                !semanticsContext.languageFeatures().IsEnabled(
                    common::LanguageFeature::CUDA) &&
                !semanticsContext.languageFeatures().IsEnabled(
                    common::LanguageFeature::SaveMainProgram) &&
                !semanticsContext.languageFeatures().IsEnabled(
                    common::LanguageFeature::DefaultSave),
            semanticsContext.intrinsics()} {
    lower::pft::PftNode pftRoot{*pgm.get()};
    pftParentStack.push_back(pftRoot);
  }

  /// Get the result
  std::unique_ptr<lower::pft::Program> result() {
    pgm->setMainGlobals(mainGlobals.finalize(*pgm));
    return std::move(pgm);
  }

  template <typename A>
  constexpr bool Pre(const A &a) {
    if constexpr (std::is_base_of_v<parser::OmpDirectiveSpecification, A>) {
      if (currentFunctionUnit && !interfaceBodyLevel)
        mainGlobals.directive(a.DirId());
      return true;
    } else if constexpr (lower::pft::isFunctionLike<A>) {
      return enterFunction(a, semanticsContext);
    } else if constexpr (lower::pft::isConstruct<A> ||
                         lower::pft::isDirective<A>) {
      return enterConstructOrDirective(a);
    } else if constexpr (UnwrapStmt<A>::isStmt) {
      using T = typename UnwrapStmt<A>::Type;
      // Node "a" being visited has one of the following types:
      // Statement<T>, Statement<Indirection<T>>, UnlabeledStatement<T>,
      // or UnlabeledStatement<Indirection<T>>
      auto stmt{UnwrapStmt<A>(a)};
      if constexpr (lower::pft::isConstructStmt<T> ||
                    lower::pft::isOtherStmt<T>) {
        addEvaluation(lower::pft::Evaluation{
            stmt.unwrapped, pftParentStack.back(), stmt.position, stmt.label});
        return false;
      } else if constexpr (std::is_same_v<T, parser::ActionStmt>) {
        return Fortran::common::visit(
            common::visitors{
                [&](const common::Indirection<parser::CallStmt> &x) {
                  addEvaluation(lower::pft::Evaluation{
                      removeIndirection(x), pftParentStack.back(),
                      stmt.position, stmt.label});
                  checkForFPEnvironmentCalls(x.value());
                  return true;
                },
                [&](const common::Indirection<parser::IfStmt> &x) {
                  convertIfStmt(x.value(), stmt.position, stmt.label);
                  return false;
                },
                [&](const auto &x) {
                  addEvaluation(lower::pft::Evaluation{
                      removeIndirection(x), pftParentStack.back(),
                      stmt.position, stmt.label});
                  return true;
                },
            },
            stmt.unwrapped.u);
      } else if constexpr (std::is_same_v<T, parser::WhereStmt> ||
                           std::is_same_v<T, parser::ForallStmt>) {
        // Nested WHERE/FORALL statements have no separate PFT evaluation, so
        // collect their expressions while visiting the parse tree.
        mainGlobals.collect(stmt.unwrapped);
      } else if constexpr (std::is_same_v<T, parser::UseStmt>) {
        // Process USE statement for debug info generation
        processUseStmt(stmt.unwrapped);
        return false;
      }
    }
    return true;
  }

  /// Check for calls that could modify the floating point environment.
  /// See F18 Clauses
  ///  - 17.1p3 (Overview of IEEE arithmetic support)
  ///  - 17.3p3 (The exceptions)
  ///  - 17.4p5 (The rounding modes)
  ///  - 17.6p1 (Halting)
  void checkForFPEnvironmentCalls(const parser::CallStmt &callStmt) {
    const auto &call = std::get<parser::Call>(callStmt.t);
    const auto *callName = std::get_if<parser::Name>(
        &std::get<parser::ProcedureDesignator>(call.t).u);
    if (!callName)
      return;
    const Fortran::semantics::Symbol &procSym = callName->symbol->GetUltimate();
    if (!procSym.owner().IsModule())
      return;
    const Fortran::semantics::Symbol &modSym = *procSym.owner().symbol();
    if (!modSym.attrs().test(Fortran::semantics::Attr::INTRINSIC))
      return;
    // Modules IEEE_FEATURES, IEEE_EXCEPTIONS, and IEEE_ARITHMETIC get common
    // declarations from several __fortran_... support module files.
    llvm::StringRef modName = toStringRef(modSym.name());
    if (!modName.starts_with("ieee_") && !modName.starts_with("__fortran_"))
      return;
    llvm::StringRef procName = toStringRef(procSym.name());
    if (!procName.starts_with("ieee_"))
      return;
    lower::pft::FunctionLikeUnit *proc =
        evaluationListStack.back()->back().getOwningProcedure();
    proc->hasIeeeAccess = true;
    if (!procName.starts_with("ieee_set_"))
      return;
    if (procName.starts_with("ieee_set_modes_") ||
        procName.starts_with("ieee_set_status_"))
      proc->mayModifyHaltingMode = proc->mayModifyRoundingMode =
          proc->mayModifyUnderflowMode = true;
    else if (procName.starts_with("ieee_set_halting_mode_"))
      proc->mayModifyHaltingMode = true;
    else if (procName.starts_with("ieee_set_rounding_mode_"))
      proc->mayModifyRoundingMode = true;
    else if (procName.starts_with("ieee_set_underflow_mode_"))
      proc->mayModifyUnderflowMode = true;
  }

  /// Convert an IfStmt into an IfConstruct, retaining the IfStmt as the
  /// first statement of the construct.
  void convertIfStmt(const parser::IfStmt &ifStmt, parser::CharBlock position,
                     std::optional<parser::Label> label) {
    // Generate a skeleton IfConstruct parse node. Its components are never
    // referenced. The actual components are available via the IfConstruct
    // evaluation's nested evaluationList, with the ifStmt in the position of
    // the otherwise normal IfThenStmt. Caution: All other PFT nodes reference
    // front end generated parse nodes; this is an exceptional case.
    static const auto ifConstruct = parser::IfConstruct{
        parser::Statement<parser::IfThenStmt>{
            std::nullopt,
            parser::IfThenStmt{
                std::optional<parser::Name>{},
                parser::ScalarLogicalExpr{parser::LogicalExpr{parser::Expr{
                    parser::LiteralConstant{parser::LogicalLiteralConstant{
                        false, std::optional<parser::KindParam>{}}}}}}}},
        parser::Block{}, std::list<parser::IfConstruct::ElseIfBlock>{},
        std::optional<parser::IfConstruct::ElseBlock>{},
        parser::Statement<parser::EndIfStmt>{std::nullopt,
                                             parser::EndIfStmt{std::nullopt}}};
    enterConstructOrDirective(ifConstruct);
    addEvaluation(
        lower::pft::Evaluation{ifStmt, pftParentStack.back(), position, label});
    Pre(std::get<parser::UnlabeledStatement<parser::ActionStmt>>(ifStmt.t));
    static const auto endIfStmt = parser::EndIfStmt{std::nullopt};
    addEvaluation(
        lower::pft::Evaluation{endIfStmt, pftParentStack.back(), {}, {}});
    exitConstructOrDirective();
  }

  /// Process USE statements for debug info generation.
  /// Captures USE statement information and stores it in the current
  /// FunctionLikeUnit or ModuleLikeUnit for later use.
  void processUseStmt(const parser::UseStmt &useStmt) {
    if (!loweringOptions.getPreserveUseDebugInfo())
      return;

    if (!currentFunctionUnit && !currentModuleUnit)
      return;

    // For function-like units, only process USE statements in specification
    // part.
    if (currentFunctionUnit && specificationPartLevel == 0)
      return;

    std::string moduleName{useStmt.moduleName.source.ToString()};

    auto addUseStmt = [&](Fortran::semantics::PreservedUseStmt &&stmt) {
      if (currentFunctionUnit)
        currentFunctionUnit->preservedUseStmts.push_back(std::move(stmt));
      else if (currentModuleUnit)
        currentModuleUnit->preservedUseStmts.push_back(std::move(stmt));
    };

    if (const auto *onlyList{
            std::get_if<std::list<parser::Only>>(&useStmt.u)}) {
      // USE mod, ONLY: list
      Fortran::semantics::PreservedUseStmt stmt{moduleName};

      for (const auto &only : *onlyList) {
        Fortran::common::visit(
            Fortran::common::visitors{
                [&](const parser::Rename &rename) {
                  // ONLY with rename: ONLY: local => use
                  Fortran::common::visit(
                      Fortran::common::visitors{
                          [&](const parser::Rename::Names &names) {
                            std::string localName{
                                std::get<0>(names.t).source.ToString()};
                            stmt.renames.push_back(localName);
                            stmt.hasOnlyWithRenames = true;
                          },
                          [&](const parser::Rename::Operators &) {
                            // Operator renames - not commonly needed for debug
                            // info
                          },
                      },
                      rename.u);
                },
                [&](const parser::Name &name) {
                  // ONLY without rename: ONLY: name
                  stmt.onlyNames.push_back(name.source.ToString());
                },
                [&](const Fortran::common::Indirection<parser::GenericSpec>
                        &genericSpec) {
                  // Generic spec can contain a Name (for regular symbols) or
                  // operators
                  Fortran::common::visit(Fortran::common::visitors{
                                             [&](const parser::Name &name) {
                                               stmt.onlyNames.push_back(
                                                   name.source.ToString());
                                             },
                                             [&](const auto &) {
                                               // Operators and special forms -
                                               // not commonly needed for
                                               // variable debug info
                                             },
                                         },
                                         genericSpec.value().u);
                },
            },
            only.u);
      }

      addUseStmt(std::move(stmt));
    } else if (const auto *renameList{
                   std::get_if<std::list<parser::Rename>>(&useStmt.u)}) {
      // USE mod with optional renames (not ONLY)
      if (renameList->empty()) {
        // USE mod (import all, no renames)
        Fortran::semantics::PreservedUseStmt stmt{moduleName};
        addUseStmt(std::move(stmt));
      } else {
        // USE mod, renames (import all with some renames)
        Fortran::semantics::PreservedUseStmt stmt{moduleName};

        for (const auto &rename : *renameList) {
          Fortran::common::visit(
              Fortran::common::visitors{
                  [&](const parser::Rename::Names &names) {
                    std::string localName{
                        std::get<0>(names.t).source.ToString()};
                    stmt.renames.push_back(localName);
                  },
                  [&](const parser::Rename::Operators &) {
                    // Operator renames - not commonly needed for debug info
                  },
              },
              rename.u);
        }

        addUseStmt(std::move(stmt));
      }
    }
  }

  template <typename A>
  constexpr void Post(const A &) {
    if constexpr (lower::pft::isFunctionLike<A>) {
      exitFunction();
    } else if constexpr (lower::pft::isConstruct<A> ||
                         lower::pft::isDirective<A>) {
      exitConstructOrDirective();
    }
  }

  bool Pre(const parser::SpecificationPart &) {
    ++specificationPartLevel;
    return true;
  }
  void Post(const parser::SpecificationPart &) { --specificationPartLevel; }

  bool Pre(const parser::InterfaceBody &) {
    ++interfaceBodyLevel;
    return true;
  }
  void Post(const parser::InterfaceBody &) { --interfaceBodyLevel; }

  // An acc declare in an interface body describes the interface's procedure,
  // not the enclosing unit; skip it so it is not hoisted and lowered there.
  bool Pre(const parser::OpenACCDeclarativeConstruct &accDecl) {
    if (interfaceBodyLevel > 0)
      return false;
    return enterConstructOrDirective(accDecl);
  }

  bool Pre(const parser::ContainsStmt &) {
    if (!specificationPartLevel) {
      assert(containsStmtStack.size() && "empty contains stack");
      containsStmtStack.back() = true;
    }
    return false;
  }

  // Module like
  bool Pre(const parser::Module &node) { return enterModule(node); }
  bool Pre(const parser::Submodule &node) { return enterModule(node); }

  void Post(const parser::Module &) { exitModule(); }
  void Post(const parser::Submodule &) { exitModule(); }

  // Block data
  bool Pre(const parser::BlockData &node) {
    addUnit(lower::pft::BlockDataUnit{node, pftParentStack.back(),
                                      semanticsContext});
    return false;
  }

  // Get rid of production wrapper
  bool Pre(const parser::Statement<parser::ForallAssignmentStmt> &statement) {
    addEvaluation(Fortran::common::visit(
        [&](const auto &x) {
          return lower::pft::Evaluation{x, pftParentStack.back(),
                                        statement.source, statement.label};
        },
        statement.statement.u));
    return false;
  }
  bool Pre(const parser::WhereBodyConstruct &whereBody) {
    return Fortran::common::visit(
        common::visitors{
            [&](const parser::Statement<parser::AssignmentStmt> &stmt) {
              // Not caught as other AssignmentStmt because it is not
              // wrapped in a parser::ActionStmt.
              addEvaluation(lower::pft::Evaluation{stmt.statement,
                                                   pftParentStack.back(),
                                                   stmt.source, stmt.label});
              return false;
            },
            [&](const auto &) { return true; },
        },
        whereBody.u);
  }

  // A CompilerDirective may appear outside any program unit, after a module
  // or function contains statement, or inside a module or function.
  bool Pre(const parser::CompilerDirective &directive) {
    assert(pftParentStack.size() > 0 && "no program");
    lower::pft::PftNode &node = pftParentStack.back();
    if (node.isA<lower::pft::Program>()) {
      addUnit(lower::pft::CompilerDirectiveUnit(directive, node));
      return false;
    } else if ((node.isA<lower::pft::ModuleLikeUnit>() ||
                node.isA<lower::pft::FunctionLikeUnit>())) {
      assert(containsStmtStack.size() && "empty contains stack");
      if (containsStmtStack.back()) {
        addContainedUnit(lower::pft::CompilerDirectiveUnit{directive, node});
        return false;
      }
    }
    return enterConstructOrDirective(directive);
  }

  bool Pre(const parser::OpenACCRoutineConstruct &directive) {
    assert(pftParentStack.size() > 0 &&
           "At least the Program must be a parent");
    if (pftParentStack.back().isA<lower::pft::Program>()) {
      addUnit(
          lower::pft::OpenACCDirectiveUnit(directive, pftParentStack.back()));
      return false;
    }
    return enterConstructOrDirective(directive);
  }

private:
  /// Initialize a new module-like unit and make it the builder's focus.
  template <typename A>
  bool enterModule(const A &mod) {
    lower::pft::ModuleLikeUnit &unit =
        addUnit(lower::pft::ModuleLikeUnit{mod, pftParentStack.back()});
    containsStmtStack.push_back(false);
    containedUnitList = &unit.containedUnitList;
    pushEvaluationList(&unit.evaluationList);
    pftParentStack.emplace_back(unit);
    currentModuleUnit = &unit;
    LLVM_DEBUG(dumpScope(&unit.getScope()));
    return true;
  }

  void exitModule() {
    currentModuleUnit = nullptr; // Clear when exiting module
    containsStmtStack.pop_back();
    if (!evaluationListStack.empty())
      popEvaluationList();
    pftParentStack.pop_back();
    resetFunctionState();
  }

  /// Add the end statement Evaluation of a sub/program to the PFT.
  /// There may be intervening internal subprogram definitions between
  /// prior statements and this end statement.
  void endFunctionBody() {
    if (evaluationListStack.empty())
      return;
    auto evaluationList = evaluationListStack.back();
    if (evaluationList->empty() || !evaluationList->back().isEndStmt()) {
      const auto &endStmt =
          pftParentStack.back().get<lower::pft::FunctionLikeUnit>().endStmt;
      endStmt.visit(common::visitors{
          [&](const parser::Statement<parser::EndProgramStmt> &s) {
            addEvaluation(lower::pft::Evaluation{
                s.statement, pftParentStack.back(), s.source, s.label});
          },
          [&](const parser::Statement<parser::EndFunctionStmt> &s) {
            addEvaluation(lower::pft::Evaluation{
                s.statement, pftParentStack.back(), s.source, s.label});
          },
          [&](const parser::Statement<parser::EndSubroutineStmt> &s) {
            addEvaluation(lower::pft::Evaluation{
                s.statement, pftParentStack.back(), s.source, s.label});
          },
          [&](const parser::Statement<parser::EndMpSubprogramStmt> &s) {
            addEvaluation(lower::pft::Evaluation{
                s.statement, pftParentStack.back(), s.source, s.label});
          },
          [&](const auto &s) {
            llvm::report_fatal_error("missing end statement or unexpected "
                                     "begin statement reference");
          },
      });
    }
    lastLexicalEvaluation = nullptr;
  }

  /// Pop the ModuleLikeUnit evaluationList when entering the first module
  /// procedure.
  void cleanModuleEvaluationList() {
    if (evaluationListStack.empty())
      return;
    if (pftParentStack.back().isA<lower::pft::ModuleLikeUnit>())
      popEvaluationList();
  }

  /// Initialize a new function-like unit and make it the builder's focus.
  template <typename A>
  bool enterFunction(const A &func,
                     const semantics::SemanticsContext &semanticsContext) {
    cleanModuleEvaluationList();
    endFunctionBody(); // enclosing host subprogram body, if any
    lower::pft::FunctionLikeUnit &unit =
        addContainedUnit(lower::pft::FunctionLikeUnit{
            func, pftParentStack.back(), semanticsContext});
    labelEvaluationMap = &unit.labelEvaluationMap;
    incomingBranches = &unit.incomingBranches;
    assignSymbolLabelMap = &unit.assignSymbolLabelMap;
    containsStmtStack.push_back(false);
    containedUnitList = &unit.containedUnitList;
    pushEvaluationList(&unit.evaluationList);
    pftParentStack.emplace_back(unit);
    currentFunctionUnit = &unit;
    mainGlobals.enterFunction(unit);
    LLVM_DEBUG(dumpScope(&unit.getScope()));
    return true;
  }

  /// Record every label ASSIGNed in the unit, before branches are analyzed.
  ///
  /// An assigned GO TO reaches the labels ASSIGNed to its variable anywhere in
  /// the unit, including in statements that follow it. Collecting them up front
  /// lets analyzeBranches mark all of those targets rather than only the ones
  /// the walk has already passed.
  void collectAssignedLabels(lower::pft::EvaluationList &evaluationList) {
    for (lower::pft::Evaluation &eval : evaluationList) {
      if (const auto *s = eval.getIf<parser::AssignStmt>()) {
        parser::Label label = std::get<parser::Label>(s->t);
        if (const semantics::Symbol *sym =
                std::get<parser::Name>(s->t).symbol) {
          auto iter = assignSymbolLabelMap->find(*sym);
          if (iter == assignSymbolLabelMap->end()) {
            lower::pft::LabelSet labelSet{};
            labelSet.insert(label);
            assignSymbolLabelMap->try_emplace(*sym, labelSet);
          } else {
            iter->second.insert(label);
          }
        }
      }
      if (eval.evaluationList)
        collectAssignedLabels(*eval.evaluationList);
    }
  }

  void exitFunction() {
    lower::pft::FunctionLikeUnit *exitingUnit = currentFunctionUnit;
    currentFunctionUnit = nullptr; // Clear when exiting function
    rewriteIfGotos();
    endFunctionBody();
    collectAssignedLabels(*evaluationListStack.back());
    analyzeBranches(nullptr, *evaluationListStack.back()); // add branch links

    // Branch analysis is complete, so the incoming-branch map is too.
    if (exitingUnit)
      detectStructuredWithUnstructuredInternals(*exitingUnit);

    processEntryPoints();
    containsStmtStack.pop_back();
    popEvaluationList();
    labelEvaluationMap = nullptr;
    incomingBranches = nullptr;
    assignSymbolLabelMap = nullptr;
    pftParentStack.pop_back();
    resetFunctionState();
  }

  /// Initialize a new construct or directive and make it the builder's focus.
  template <typename A>
  bool enterConstructOrDirective(const A &constructOrDirective) {
    lower::pft::Evaluation &eval = addEvaluation(
        lower::pft::Evaluation{constructOrDirective, pftParentStack.back()});
    if constexpr (std::is_same_v<A, parser::OpenMPConstruct>)
      mainGlobals.enterOpenMP(constructOrDirective);
    eval.evaluationList.reset(new lower::pft::EvaluationList);
    pushEvaluationList(eval.evaluationList.get());
    pftParentStack.emplace_back(eval);
    constructAndDirectiveStack.emplace_back(&eval);
    return true;
  }

  void exitConstructOrDirective() {
    auto isOpenMPLoopConstruct = [](lower::pft::Evaluation *eval) {
      if (const auto *ompConstruct = eval->getIf<parser::OpenMPConstruct>())
        if (std::holds_alternative<parser::OpenMPLoopConstruct>(
                ompConstruct->u))
          return true;
      return false;
    };

    rewriteIfGotos();
    rewriteTrailingCycle();
    auto *eval = constructAndDirectiveStack.back();
    if (eval->isA<parser::OpenMPConstruct>())
      mainGlobals.exitOpenMP();
    if (eval->isExecutableDirective() && !isOpenMPLoopConstruct(eval)) {
      // A construct at the end of an (unstructured) OpenACC or OpenMP
      // construct region must have an exit target inside the region.
      // This is not applicable to the OpenMP loop construct since the
      // end of the loop is an available target inside the region.
      lower::pft::EvaluationList &evaluationList = *eval->evaluationList;
      if (!evaluationList.empty() && evaluationList.back().isConstruct()) {
        static const parser::ContinueStmt exitTarget{};
        addEvaluation(
            lower::pft::Evaluation{exitTarget, pftParentStack.back(), {}, {}});
      }
    }
    popEvaluationList();
    pftParentStack.pop_back();
    constructAndDirectiveStack.pop_back();
  }

  /// Reset function state to that of an enclosing host function.
  void resetFunctionState() {
    if (!pftParentStack.empty()) {
      pftParentStack.back().visit(common::visitors{
          [&](lower::pft::ModuleLikeUnit &p) {
            containedUnitList = &p.containedUnitList;
          },
          [&](lower::pft::FunctionLikeUnit &p) {
            containedUnitList = &p.containedUnitList;
            labelEvaluationMap = &p.labelEvaluationMap;
            incomingBranches = &p.incomingBranches;
            assignSymbolLabelMap = &p.assignSymbolLabelMap;
          },
          [&](auto &) { containedUnitList = nullptr; },
      });
    }
  }

  template <typename A>
  A &addUnit(A &&unit) {
    pgm->getUnits().emplace_back(std::move(unit));
    return std::get<A>(pgm->getUnits().back());
  }

  template <typename A>
  A &addContainedUnit(A &&unit) {
    if (!containedUnitList)
      return addUnit(std::move(unit));
    containedUnitList->emplace_back(std::move(unit));
    return std::get<A>(containedUnitList->back());
  }

  // ActionStmt has a couple of non-conforming cases, explicitly handled here.
  // The other cases use an Indirection, which are discarded in the PFT.
  lower::pft::Evaluation
  makeEvaluationAction(const parser::ActionStmt &statement,
                       parser::CharBlock position,
                       std::optional<parser::Label> label) {
    return Fortran::common::visit(
        common::visitors{
            [&](const auto &x) {
              return lower::pft::Evaluation{
                  removeIndirection(x), pftParentStack.back(), position, label};
            },
        },
        statement.u);
  }

  /// Append an Evaluation to the end of the current list.
  lower::pft::Evaluation &addEvaluation(lower::pft::Evaluation &&eval) {
    assert(!evaluationListStack.empty() && "empty evaluation list stack");
    if (!constructAndDirectiveStack.empty())
      eval.parentConstruct = constructAndDirectiveStack.back();
    lower::pft::FunctionLikeUnit *owningProcedure = eval.getOwningProcedure();
    evaluationListStack.back()->emplace_back(std::move(eval));
    lower::pft::Evaluation *p = &evaluationListStack.back()->back();
    const bool isActionOrConstruct = p->isActionStmt() || p->isConstructStmt();
    if (owningProcedure && isActionOrConstruct)
      mainGlobals.collect(*p);
    if (isActionOrConstruct || p->isEndStmt() || p->isExecutableDirective()) {
      if (lastLexicalEvaluation) {
        lastLexicalEvaluation->lexicalSuccessor = p;
        p->printIndex = lastLexicalEvaluation->printIndex + 1;
      } else {
        p->printIndex = 1;
      }
      lastLexicalEvaluation = p;
      if (owningProcedure) {
        auto &entryPointList = owningProcedure->entryPointList;
        for (std::size_t entryIndex = entryPointList.size() - 1;
             entryIndex && !entryPointList[entryIndex].second->lexicalSuccessor;
             --entryIndex)
          // Link to the entry's first executable statement.
          entryPointList[entryIndex].second->lexicalSuccessor = p;
      }
    } else if (const auto *entryStmt = p->getIf<parser::EntryStmt>()) {
      const semantics::Symbol *sym =
          std::get<parser::Name>(entryStmt->t).symbol;
      if (auto *details = sym->detailsIf<semantics::GenericDetails>())
        sym = details->specific();
      assert(sym->has<semantics::SubprogramDetails>() &&
             "entry must be a subprogram");
      owningProcedure->entryPointList.push_back(std::pair{sym, p});
    }
    if (p->label.has_value())
      labelEvaluationMap->try_emplace(*p->label, p);
    return evaluationListStack.back()->back();
  }

  /// push a new list on the stack of Evaluation lists
  void pushEvaluationList(lower::pft::EvaluationList *evaluationList) {
    assert(evaluationList && evaluationList->empty() &&
           "invalid evaluation list");
    evaluationListStack.emplace_back(evaluationList);
  }

  /// pop the current list and return to the last Evaluation list
  void popEvaluationList() {
    assert(!evaluationListStack.empty() &&
           "trying to pop an empty evaluationListStack");
    evaluationListStack.pop_back();
  }

  /// Delete a CycleStmt that is the last statement of the body of its own
  /// DoConstruct, where it is a no-op. The pre-branch-analysis code:
  ///
  ///       <<DoConstruct>>
  ///         1 NonLabelDoStmt: do n = 1, nb
  ///         2 Statement: ...
  ///         3 CycleStmt: cycle
  ///         4 EndDoStmt
  ///       <<End DoConstruct>>
  ///
  /// becomes:
  ///
  ///       <<DoConstruct>>
  ///         1 NonLabelDoStmt: do n = 1, nb
  ///         2 Statement: ...
  ///         4 EndDoStmt
  ///       <<End DoConstruct>>
  ///
  /// Branching to the EndDoStmt and falling through to it are the same thing,
  /// so the CycleStmt has no effect. Deleting it matters because branch
  /// analysis otherwise marks the DoConstruct unstructured, which costs the
  /// structured form of the loop -- and with it the induction variable
  /// semantics that later passes rely on.
  void rewriteTrailingCycle() {
    auto &evaluationList = *evaluationListStack.back();
    if (evaluationList.size() < 3)
      return;
    const auto *doStmt =
        evaluationList.begin()->getIf<parser::NonLabelDoStmt>();
    if (!doStmt)
      return;
    lower::pft::EvaluationList::iterator endDoStmtIt =
        std::prev(evaluationList.end());
    if (!endDoStmtIt->isA<parser::EndDoStmt>())
      return;
    lower::pft::EvaluationList::iterator cycleStmtIt = std::prev(endDoStmtIt);
    const auto *cycleStmt = cycleStmtIt->getIf<parser::CycleStmt>();
    if (!cycleStmt || cycleStmtIt->label)
      return;
    std::string cycleName = getConstructName(*cycleStmt);
    if (!cycleName.empty() && cycleName != getConstructName(*doStmt))
      return; // cycle for an outer construct
    // Relink the lexical predecessor of the CycleStmt to the EndDoStmt. That
    // predecessor is the last statement reachable from the preceding
    // evaluation, so descend through nested evaluation lists to find it.
    lower::pft::Evaluation *predecessor = &*std::prev(cycleStmtIt);
    while (predecessor->evaluationList && !predecessor->evaluationList->empty())
      predecessor = &predecessor->evaluationList->back();
    assert(predecessor->lexicalSuccessor == &*cycleStmtIt);
    predecessor->lexicalSuccessor = cycleStmtIt->lexicalSuccessor;
    evaluationList.erase(cycleStmtIt);
  }

  /// Rewrite IfConstructs containing a GotoStmt or CycleStmt to eliminate an
  /// unstructured branch and a trivial basic block. The pre-branch-analysis
  /// code:
  ///
  ///       <<IfConstruct>>
  ///         1 If[Then]Stmt: if(cond) goto L
  ///         2 GotoStmt: goto L
  ///         3 EndIfStmt
  ///       <<End IfConstruct>>
  ///       4 Statement: ...
  ///       5 Statement: ...
  ///       6 Statement: L ...
  ///
  /// becomes:
  ///
  ///       <<IfConstruct>>
  ///         1 If[Then]Stmt [negate]: if(cond) goto L
  ///         4 Statement: ...
  ///         5 Statement: ...
  ///         3 EndIfStmt
  ///       <<End IfConstruct>>
  ///       6 Statement: L ...
  ///
  /// The If[Then]Stmt condition is implicitly negated. It is not modified
  /// in the PFT. It must be negated when generating FIR. The GotoStmt or
  /// CycleStmt is deleted.
  ///
  /// The transformation is only valid for forward branch targets at the same
  /// construct nesting level as the IfConstruct. The result must not violate
  /// construct nesting requirements or contain an EntryStmt. The result
  /// is subject to normal un/structured code classification analysis. Except
  /// for a branch to the EndIfStmt, the result is allowed to violate the F18
  /// Clause 11.1.2.1 prohibition on transfer of control into the interior of
  /// a construct block, as that does not compromise correct code generation.
  /// When two transformation candidates overlap, at least one must be
  /// disallowed. In such cases, the current heuristic favors simple code
  /// generation, which happens to favor later candidates over earlier
  /// candidates. That choice is probably not significant, but could be
  /// changed.
  void rewriteIfGotos() {
    auto &evaluationList = *evaluationListStack.back();
    if (!evaluationList.size())
      return;
    struct T {
      lower::pft::EvaluationList::iterator ifConstructIt;
      parser::Label ifTargetLabel;
      bool isCycleStmt = false;
    };
    llvm::SmallVector<T> ifCandidateStack;
    const auto *doStmt =
        evaluationList.begin()->getIf<parser::NonLabelDoStmt>();
    std::string doName = doStmt ? getConstructName(*doStmt) : std::string{};
    for (auto it = evaluationList.begin(), end = evaluationList.end();
         it != end; ++it) {
      auto &eval = *it;
      if (eval.isA<parser::EntryStmt>() || eval.isIntermediateConstructStmt()) {
        ifCandidateStack.clear();
        continue;
      }
      auto firstStmt = [](lower::pft::Evaluation *e) {
        return e->isConstruct() ? &*e->evaluationList->begin() : e;
      };
      const Fortran::lower::pft::Evaluation &targetEval = *firstStmt(&eval);
      bool targetEvalIsEndDoStmt = targetEval.isA<parser::EndDoStmt>();
      auto branchTargetMatch = [&]() {
        if (const parser::Label targetLabel =
                ifCandidateStack.back().ifTargetLabel)
          if (targetEval.label && targetLabel == *targetEval.label)
            return true; // goto target match
        if (targetEvalIsEndDoStmt && ifCandidateStack.back().isCycleStmt)
          return true; // cycle target match
        return false;
      };
      if (targetEval.label || targetEvalIsEndDoStmt) {
        while (!ifCandidateStack.empty() && branchTargetMatch()) {
          lower::pft::EvaluationList::iterator ifConstructIt =
              ifCandidateStack.back().ifConstructIt;
          lower::pft::EvaluationList::iterator successorIt =
              std::next(ifConstructIt);
          if (successorIt != it) {
            Fortran::lower::pft::EvaluationList &ifBodyList =
                *ifConstructIt->evaluationList;
            lower::pft::EvaluationList::iterator branchStmtIt =
                std::next(ifBodyList.begin());
            assert((branchStmtIt->isA<parser::GotoStmt>() ||
                    branchStmtIt->isA<parser::CycleStmt>()) &&
                   "expected goto or cycle statement");
            ifBodyList.erase(branchStmtIt);
            lower::pft::Evaluation &ifStmt = *ifBodyList.begin();
            ifStmt.negateCondition = true;
            ifStmt.lexicalSuccessor = firstStmt(&*successorIt);
            lower::pft::EvaluationList::iterator endIfStmtIt =
                std::prev(ifBodyList.end());
            std::prev(it)->lexicalSuccessor = &*endIfStmtIt;
            endIfStmtIt->lexicalSuccessor = firstStmt(&*it);
            ifBodyList.splice(endIfStmtIt, evaluationList, successorIt, it);
            for (; successorIt != endIfStmtIt; ++successorIt)
              successorIt->parentConstruct = &*ifConstructIt;
          }
          ifCandidateStack.pop_back();
        }
      }
      if (eval.isA<parser::IfConstruct>() && eval.evaluationList->size() == 3) {
        const auto bodyEval = std::next(eval.evaluationList->begin());
        if (const auto *gotoStmt = bodyEval->getIf<parser::GotoStmt>()) {
          if (!bodyEval->lexicalSuccessor->label)
            ifCandidateStack.push_back({it, gotoStmt->v});
        } else if (doStmt) {
          if (const auto *cycleStmt = bodyEval->getIf<parser::CycleStmt>()) {
            std::string cycleName = getConstructName(*cycleStmt);
            if (cycleName.empty() || cycleName == doName)
              // This candidate will match doStmt's EndDoStmt.
              ifCandidateStack.push_back({it, {}, true});
          }
        }
      }
    }
  }

  /// Mark IO statement ERR, EOR, and END specifier branch targets.
  /// Mark an IO statement with an assigned format as unstructured.
  template <typename A>
  void analyzeIoBranches(lower::pft::Evaluation &eval, const A &stmt) {
    auto analyzeFormatSpec = [&](const parser::Format &format) {
      if (const auto *expr = std::get_if<parser::Expr>(&format.u)) {
        if (semantics::ExprHasTypeCategory(*semantics::GetExpr(*expr),
                                           common::TypeCategory::Integer))
          eval.markUnstructured();
      }
    };
    auto analyzeSpecs{[&](const auto &specList) {
      for (const auto &spec : specList) {
        Fortran::common::visit(
            Fortran::common::visitors{
                [&](const Fortran::parser::Format &format) {
                  analyzeFormatSpec(format);
                },
                [&](const auto &label) {
                  using LabelNodes =
                      std::tuple<parser::ErrLabel, parser::EorLabel,
                                 parser::EndLabel>;
                  if constexpr (common::HasMember<decltype(label), LabelNodes>)
                    markBranchTarget(eval, label.v);
                }},
            spec.u);
      }
    }};

    using OtherIOStmts =
        std::tuple<parser::BackspaceStmt, parser::CloseStmt,
                   parser::EndfileStmt, parser::FlushStmt, parser::OpenStmt,
                   parser::RewindStmt, parser::WaitStmt>;

    if constexpr (std::is_same_v<A, parser::ReadStmt> ||
                  std::is_same_v<A, parser::WriteStmt>) {
      if (stmt.format)
        analyzeFormatSpec(*stmt.format);
      analyzeSpecs(stmt.controls);
    } else if constexpr (std::is_same_v<A, parser::PrintStmt>) {
      analyzeFormatSpec(std::get<parser::Format>(stmt.t));
    } else if constexpr (std::is_same_v<A, parser::InquireStmt>) {
      if (const auto *specList =
              std::get_if<std::list<parser::InquireSpec>>(&stmt.u))
        analyzeSpecs(*specList);
    } else if constexpr (common::HasMember<A, OtherIOStmts>) {
      analyzeSpecs(stmt.v);
    } else {
      // Always crash if this is instantiated
      static_assert(!std::is_same_v<A, parser::ReadStmt>,
                    "Unexpected IO statement");
    }
  }

  /// Set the exit of a construct, possibly from multiple enclosing constructs.
  void setConstructExit(lower::pft::Evaluation &eval) {
    eval.constructExit = &eval.evaluationList->back().nonNopSuccessor();
  }

  /// Mark the target of a branch as a new block.
  void markBranchTarget(lower::pft::Evaluation &sourceEvaluation,
                        lower::pft::Evaluation &targetEvaluation) {
    sourceEvaluation.markUnstructured();
    if (!sourceEvaluation.controlSuccessor)
      sourceEvaluation.controlSuccessor = &targetEvaluation;
    else if (sourceEvaluation.controlSuccessor != &targetEvaluation &&
             llvm::find(sourceEvaluation.extraControlSuccessors,
                        &targetEvaluation) ==
                 sourceEvaluation.extraControlSuccessors.end())
      sourceEvaluation.extraControlSuccessors.push_back(&targetEvaluation);
    // Record the reverse edge beside the forward one.
    (*incomingBranches)[&targetEvaluation].insert(&sourceEvaluation);
    targetEvaluation.isNewBlock = true;
    // If this is a branch into the body of a construct (usually illegal,
    // but allowed in some legacy cases), then the targetEvaluation and its
    // ancestors must be marked as unstructured.
    lower::pft::Evaluation *sourceConstruct = sourceEvaluation.parentConstruct;
    lower::pft::Evaluation *targetConstruct = targetEvaluation.parentConstruct;
    if (targetConstruct &&
        &targetConstruct->getFirstNestedEvaluation() == &targetEvaluation)
      // A branch to an initial constructStmt is a branch to the construct.
      targetConstruct = targetConstruct->parentConstruct;
    if (targetConstruct) {
      while (sourceConstruct && sourceConstruct != targetConstruct)
        sourceConstruct = sourceConstruct->parentConstruct;
      if (sourceConstruct != targetConstruct) // branch into a construct body
        for (lower::pft::Evaluation *eval = &targetEvaluation; eval;
             eval = eval->parentConstruct) {
          eval->markUnstructured();
          // If the branch is a backward branch into an already analyzed
          // DO or IF construct, mark the construct exit as a new block.
          // For a forward branch, the Unstructured classification will cause
          // this to be done when the construct is analyzed.
          if (eval->constructExit && (eval->isA<parser::DoConstruct>() ||
                                      eval->isA<parser::IfConstruct>()))
            eval->constructExit->isNewBlock = true;
        }
    }
  }
  void markBranchTarget(lower::pft::Evaluation &sourceEvaluation,
                        parser::Label label) {
    assert(label && "missing branch target label");
    lower::pft::Evaluation *targetEvaluation{
        labelEvaluationMap->find(label)->second};
    assert(targetEvaluation && "missing branch target evaluation");
    markBranchTarget(sourceEvaluation, *targetEvaluation);
  }

  /// Mark the successor of an Evaluation as a new block.
  void markSuccessorAsNewBlock(lower::pft::Evaluation &eval) {
    eval.nonNopSuccessor().isNewBlock = true;
  }

  template <typename A>
  inline std::string getConstructName(const A &stmt) {
    using MaybeConstructNameWrapper =
        std::tuple<parser::BlockStmt, parser::CycleStmt, parser::ElseStmt,
                   parser::ElsewhereStmt, parser::EndAssociateStmt,
                   parser::EndBlockStmt, parser::EndCriticalStmt,
                   parser::EndDoStmt, parser::EndForallStmt, parser::EndIfStmt,
                   parser::EndSelectStmt, parser::EndWhereStmt,
                   parser::ExitStmt>;
    if constexpr (common::HasMember<A, MaybeConstructNameWrapper>) {
      if (stmt.v)
        return stmt.v->ToString();
    }

    using MaybeConstructNameInTuple = std::tuple<
        parser::AssociateStmt, parser::CaseStmt, parser::ChangeTeamStmt,
        parser::CriticalStmt, parser::ElseIfStmt, parser::EndChangeTeamStmt,
        parser::ForallConstructStmt, parser::IfThenStmt, parser::LabelDoStmt,
        parser::MaskedElsewhereStmt, parser::NonLabelDoStmt,
        parser::SelectCaseStmt, parser::SelectRankCaseStmt,
        parser::TypeGuardStmt, parser::WhereConstructStmt>;
    if constexpr (common::HasMember<A, MaybeConstructNameInTuple>) {
      if (auto name = std::get<std::optional<parser::Name>>(stmt.t))
        return name->ToString();
    }

    // These statements have multiple std::optional<parser::Name> elements.
    if constexpr (std::is_same_v<A, parser::SelectRankStmt> ||
                  std::is_same_v<A, parser::SelectTypeStmt>) {
      if (auto name = std::get<0>(stmt.t))
        return name->ToString();
    }

    return {};
  }

  /// \p parentConstruct can be null if this statement is at the highest
  /// level of a program.
  template <typename A>
  void insertConstructName(const A &stmt,
                           lower::pft::Evaluation *parentConstruct) {
    std::string name = getConstructName(stmt);
    if (!name.empty())
      constructNameMap[name] = parentConstruct;
  }

  /// Insert branch links for a list of Evaluations.
  /// \p parentConstruct can be null if the evaluationList contains the
  /// top-level statements of a program.
  void analyzeBranches(lower::pft::Evaluation *parentConstruct,
                       std::list<lower::pft::Evaluation> &evaluationList) {
    lower::pft::Evaluation *lastConstructStmtEvaluation{};
    for (auto &eval : evaluationList) {
      eval.visit(common::visitors{
          // Action statements (except IO statements)
          [&](const parser::CallStmt &s) {
            // Look for alternate return specifiers.
            const auto &call = std::get<parser::Call>(s.t);
            const auto &args =
                std::get<std::list<parser::ActualArgSpec>>(call.t);
            for (const auto &arg : args) {
              const auto &actual = std::get<parser::ActualArg>(arg.t);
              if (const auto *altReturn =
                      std::get_if<parser::AltReturnSpec>(&actual.u))
                markBranchTarget(eval, altReturn->v);
            }
          },
          [&](const parser::CycleStmt &s) {
            std::string name = getConstructName(s);
            lower::pft::Evaluation *construct{name.empty()
                                                  ? doConstructStack.back()
                                                  : constructNameMap[name]};
            assert(construct && "missing CYCLE construct");
            markBranchTarget(eval, construct->evaluationList->back());
          },
          [&](const parser::ExitStmt &s) {
            std::string name = getConstructName(s);
            lower::pft::Evaluation *construct{name.empty()
                                                  ? doConstructStack.back()
                                                  : constructNameMap[name]};
            assert(construct && "missing EXIT construct");
            markBranchTarget(eval, *construct->constructExit);
          },
          [&](const parser::FailImageStmt &) {
            eval.markUnstructured();
            if (eval.lexicalSuccessor->lexicalSuccessor)
              markSuccessorAsNewBlock(eval);
          },
          [&](const parser::GotoStmt &s) { markBranchTarget(eval, s.v); },
          [&](const parser::IfStmt &) {
            eval.lexicalSuccessor->isNewBlock = true;
            lastConstructStmtEvaluation = &eval;
          },
          [&](const parser::ReturnStmt &) {
            eval.markUnstructured();
            if (eval.lexicalSuccessor->lexicalSuccessor)
              markSuccessorAsNewBlock(eval);
          },
          [&](const parser::StopStmt &) {
            eval.markUnstructured();
            if (eval.lexicalSuccessor->lexicalSuccessor)
              markSuccessorAsNewBlock(eval);
          },
          [&](const parser::ComputedGotoStmt &s) {
            for (auto &label : std::get<std::list<parser::Label>>(s.t))
              markBranchTarget(eval, label);
          },
          [&](const parser::ArithmeticIfStmt &s) {
            markBranchTarget(eval, std::get<1>(s.t));
            markBranchTarget(eval, std::get<2>(s.t));
            markBranchTarget(eval, std::get<3>(s.t));
          },
          [&](const parser::AssignStmt &s) { // legacy label assignment
            auto &label = std::get<parser::Label>(s.t);
            assert(std::get<parser::Name>(s.t).symbol &&
                   "missing AssignStmt symbol");
            auto labelIter{labelEvaluationMap->find(label)};
            assert(labelIter != labelEvaluationMap->end() &&
                   "assigned label has no evaluation");
            lower::pft::Evaluation *target{labelIter->second};
            assert(target && "missing branch target evaluation");
            // Consult the same classification the assigned GO TO uses, so the
            // two agree on which statements may be branched to.
            if (semanticsContext.IsRecordedBranchTarget(target->position)) {
              target->isNewBlock = true;
              for (lower::pft::Evaluation *parent = target->parentConstruct;
                   parent; parent = parent->parentConstruct) {
                parent->markUnstructured();
                // The exit of an enclosing DO or IF construct is a new block.
                if (parent->constructExit &&
                    (parent->isA<parser::DoConstruct>() ||
                     parent->isA<parser::IfConstruct>()))
                  parent->constructExit->isNewBlock = true;
              }
            }
          },
          [&](const parser::AssignedGotoStmt &s) {
            // See Fortran 90 Clause 8.2.4.
            // Relax the requirement that the GOTO variable must have a value in
            // the label list when a list is present, and allow a branch to any
            // non-format target that has an ASSIGN statement for the variable.
            //
            // (Both PFT builder and MLIR lowering bridge apply the same
            // relaxation)
            auto markIfBranchTarget = [&](parser::Label label) {
              assert(label && "missing branch target label");
              auto iter{labelEvaluationMap->find(label)};
              assert(iter != labelEvaluationMap->end() &&
                     "branch target label has no evaluation");
              lower::pft::Evaluation *target{iter->second};
              assert(target && "missing branch target evaluation");
              if (semanticsContext.IsRecordedBranchTarget(target->position))
                markBranchTarget(eval, *target);
            };
            for (const auto &label : std::get<std::list<parser::Label>>(s.t))
              markIfBranchTarget(label);
            // collectAssignedLabels filled this map before the walk started,
            // so it names every label ASSIGNed to the variable, including by
            // statements this GO TO has not reached yet.
            if (const auto *sym = std::get<parser::Name>(s.t).symbol) {
              auto iter = assignSymbolLabelMap->find(*sym);
              if (iter != assignSymbolLabelMap->end())
                for (auto label : iter->second)
                  markIfBranchTarget(label);
            }
            eval.markUnstructured();
            markSuccessorAsNewBlock(eval);
          },

          // The first executable statement after an EntryStmt is a new block.
          [&](const parser::EntryStmt &) {
            eval.lexicalSuccessor->isNewBlock = true;
          },

          // Construct statements
          [&](const parser::AssociateStmt &s) {
            insertConstructName(s, parentConstruct);
          },
          [&](const parser::BlockStmt &s) {
            insertConstructName(s, parentConstruct);
          },
          [&](const parser::SelectCaseStmt &s) {
            insertConstructName(s, parentConstruct);
            lastConstructStmtEvaluation = &eval;
          },
          [&](const parser::CaseStmt &) {
            eval.isNewBlock = true;
            lastConstructStmtEvaluation->controlSuccessor = &eval;
            lastConstructStmtEvaluation = &eval;
          },
          [&](const parser::EndSelectStmt &) {
            eval.isNewBlock = true;
            lastConstructStmtEvaluation = nullptr;
          },
          [&](const parser::ChangeTeamStmt &s) {
            insertConstructName(s, parentConstruct);
          },
          [&](const parser::CriticalStmt &s) {
            insertConstructName(s, parentConstruct);
          },
          [&](const parser::NonLabelDoStmt &s) {
            insertConstructName(s, parentConstruct);
            doConstructStack.push_back(parentConstruct);
            const auto &loopControl =
                std::get<std::optional<parser::LoopControl>>(s.t);
            if (!loopControl.has_value()) {
              eval.markUnstructured(); // infinite loop
              return;
            }
            eval.nonNopSuccessor().isNewBlock = true;
            eval.controlSuccessor = &evaluationList.back();
            if (const auto *bounds =
                    std::get_if<parser::LoopControl::Bounds>(&loopControl->u)) {
              if (bounds->Name().thing.symbol->GetType()->IsNumeric(
                      common::TypeCategory::Real))
                eval.markUnstructured(); // real-valued loop control
            } else if (std::get_if<parser::ScalarLogicalExpr>(
                           &loopControl->u)) {
              // Leave DO WHILE structured when -lower-do-while-to-scf-while is
              // enabled; branch analysis will mark unstructured cases.
              if (!lowerDoWhileToSCFWhile)
                eval.markUnstructured(); // while loop
            }
          },
          [&](const parser::EndDoStmt &) {
            lower::pft::Evaluation &doEval = evaluationList.front();
            eval.controlSuccessor = &doEval;
            doConstructStack.pop_back();
            if (parentConstruct->lowerAsStructured())
              return;
            // The loop is unstructured, which wasn't known for all cases when
            // visiting the NonLabelDoStmt.
            parentConstruct->constructExit->isNewBlock = true;
            const auto &doStmt = *doEval.getIf<parser::NonLabelDoStmt>();
            const auto &loopControl =
                std::get<std::optional<parser::LoopControl>>(doStmt.t);
            if (!loopControl.has_value())
              return; // infinite loop
            if (const auto *concurrent =
                    std::get_if<parser::LoopControl::Concurrent>(
                        &loopControl->u)) {
              // If there is a mask, the EndDoStmt starts a new block.
              const auto &header =
                  std::get<parser::ConcurrentHeader>(concurrent->t);
              eval.isNewBlock |=
                  std::get<std::optional<parser::ScalarLogicalExpr>>(header.t)
                      .has_value();
            }
          },
          [&](const parser::IfThenStmt &s) {
            insertConstructName(s, parentConstruct);
            eval.lexicalSuccessor->isNewBlock = true;
            lastConstructStmtEvaluation = &eval;
          },
          [&](const parser::ElseIfStmt &) {
            eval.isNewBlock = true;
            eval.lexicalSuccessor->isNewBlock = true;
            lastConstructStmtEvaluation->controlSuccessor = &eval;
            lastConstructStmtEvaluation = &eval;
          },
          [&](const parser::ElseStmt &) {
            eval.isNewBlock = true;
            lastConstructStmtEvaluation->controlSuccessor = &eval;
            lastConstructStmtEvaluation = nullptr;
          },
          [&](const parser::EndIfStmt &) {
            if (parentConstruct->lowerAsUnstructured())
              parentConstruct->constructExit->isNewBlock = true;
            if (lastConstructStmtEvaluation) {
              lastConstructStmtEvaluation->controlSuccessor =
                  parentConstruct->constructExit;
              lastConstructStmtEvaluation = nullptr;
            }
          },
          [&](const parser::SelectRankStmt &s) {
            insertConstructName(s, parentConstruct);
            lastConstructStmtEvaluation = &eval;
          },
          [&](const parser::SelectRankCaseStmt &) {
            eval.isNewBlock = true;
            lastConstructStmtEvaluation->controlSuccessor = &eval;
            lastConstructStmtEvaluation = &eval;
          },
          [&](const parser::SelectTypeStmt &s) {
            insertConstructName(s, parentConstruct);
            lastConstructStmtEvaluation = &eval;
          },
          [&](const parser::TypeGuardStmt &) {
            eval.isNewBlock = true;
            lastConstructStmtEvaluation->controlSuccessor = &eval;
            lastConstructStmtEvaluation = &eval;
          },

          // Constructs - set (unstructured) construct exit targets
          [&](const parser::AssociateConstruct &) {
            eval.constructExit = &eval.evaluationList->back();
          },
          [&](const parser::BlockConstruct &) {
            eval.constructExit = &eval.evaluationList->back();
          },
          [&](const parser::CaseConstruct &) {
            eval.constructExit = &eval.evaluationList->back();
            eval.markUnstructured();
          },
          [&](const parser::ChangeTeamConstruct &) {
            eval.constructExit = &eval.evaluationList->back();
          },
          [&](const parser::CriticalConstruct &) {
            eval.constructExit = &eval.evaluationList->back();
          },
          [&](const parser::DoConstruct &) { setConstructExit(eval); },
          [&](const parser::ForallConstruct &) { setConstructExit(eval); },
          [&](const parser::IfConstruct &) { setConstructExit(eval); },
          [&](const parser::SelectRankConstruct &) {
            eval.constructExit = &eval.evaluationList->back();
            eval.markUnstructured();
          },
          [&](const parser::SelectTypeConstruct &) {
            eval.constructExit = &eval.evaluationList->back();
            eval.markUnstructured();
          },
          [&](const parser::WhereConstruct &) { setConstructExit(eval); },

          // Default - Common analysis for IO statements; otherwise nop.
          [&](const auto &stmt) {
            using A = std::decay_t<decltype(stmt)>;
            using IoStmts = std::tuple<
                parser::BackspaceStmt, parser::CloseStmt, parser::EndfileStmt,
                parser::FlushStmt, parser::InquireStmt, parser::OpenStmt,
                parser::PrintStmt, parser::ReadStmt, parser::RewindStmt,
                parser::WaitStmt, parser::WriteStmt>;
            if constexpr (common::HasMember<A, IoStmts>)
              analyzeIoBranches(eval, stmt);
          },
      });

      // Analyze construct evaluations.
      if (eval.evaluationList)
        analyzeBranches(&eval, *eval.evaluationList);

      // Propagate the Unstructured classification to the enclosing construct --
      // unless the wrap pass will fold this construct into a self-contained
      // scf.execute_region, in which case the parent sees only a single op.
      if (parentConstruct && eval.isUnstructured() &&
          !lower::pft::isWrappableConstruct(eval, semanticsContext))
        parentConstruct->markUnstructured();

      // The successor of a branch starts a new block.
      if (eval.controlSuccessor && eval.isActionStmt() &&
          eval.lowerAsUnstructured())
        markSuccessorAsNewBlock(eval);
    }
  }

  /// Do processing specific to subprograms with multiple entry points.
  void processEntryPoints() {
    lower::pft::Evaluation *initialEval = &evaluationListStack.back()->front();
    lower::pft::FunctionLikeUnit *unit = initialEval->getOwningProcedure();
    int entryCount = unit->entryPointList.size();
    if (entryCount == 1)
      return;

    // The first executable statement in the subprogram is preceded by a
    // branch to the entry point, so it starts a new block.
    // OpenMP directives can generate code around the nested evaluations.
    if (initialEval->hasNestedEvaluations() &&
        !initialEval->isOpenMPDirective())
      initialEval = &initialEval->getFirstNestedEvaluation();
    else if (initialEval->isA<Fortran::parser::EntryStmt>())
      initialEval = initialEval->lexicalSuccessor;
    initialEval->isNewBlock = true;

    // All function entry points share a single result container.
    // Find one of the largest results.
    for (int entryIndex = 0; entryIndex < entryCount; ++entryIndex) {
      unit->setActiveEntry(entryIndex);
      const auto &details =
          unit->getSubprogramSymbol().get<semantics::SubprogramDetails>();
      if (details.isFunction()) {
        const semantics::Symbol *resultSym = &details.result();
        assert(resultSym && "missing result symbol");
        if (!unit->primaryResult ||
            unit->primaryResult->size() < resultSym->size())
          unit->primaryResult = resultSym;
      }
    }
    unit->setActiveEntry(0);
  }

  std::unique_ptr<lower::pft::Program> pgm;
  std::vector<lower::pft::PftNode> pftParentStack;
  const semantics::SemanticsContext &semanticsContext;
  const lower::LoweringOptions &loweringOptions;
  MainGlobalAnalysis mainGlobals;

  llvm::SmallVector<bool> containsStmtStack{};
  lower::pft::ContainedUnitList *containedUnitList{};
  std::vector<lower::pft::Evaluation *> constructAndDirectiveStack{};
  std::vector<lower::pft::Evaluation *> doConstructStack{};
  /// evaluationListStack is the current nested construct evaluationList state.
  std::vector<lower::pft::EvaluationList *> evaluationListStack{};
  llvm::DenseMap<parser::Label, lower::pft::Evaluation *> *labelEvaluationMap{};
  lower::pft::SymbolLabelMap *assignSymbolLabelMap{};
  lower::pft::IncomingBranchMap *incomingBranches{};
  std::map<std::string, lower::pft::Evaluation *> constructNameMap{};
  int specificationPartLevel{};
  int interfaceBodyLevel{};
  lower::pft::Evaluation *lastLexicalEvaluation{};
  /// Current function-like unit being processed (for USE statement tracking)
  lower::pft::FunctionLikeUnit *currentFunctionUnit{nullptr};
  /// Current module-like unit being processed (for USE statement tracking)
  lower::pft::ModuleLikeUnit *currentModuleUnit{nullptr};
};

#ifndef NDEBUG
/// Dump all program scopes and symbols with addresses to disambiguate names.
/// This is static, unchanging front end information, so dump it only once.
void dumpScope(const semantics::Scope *scope, int depth) {
  static int initialVisitCounter = 0;
  if (depth < 0) {
    if (++initialVisitCounter != 1)
      return;
    while (!scope->IsGlobal())
      scope = &scope->parent();
    LLVM_DEBUG(llvm::dbgs() << "Full program scope information.\n"
                               "Addresses in angle brackets are scopes. "
                               "Unbracketed addresses are symbols.\n");
  }
  static const std::string white{"                                      ++"};
  std::string w = white.substr(0, depth * 2);
  if (depth >= 0) {
    LLVM_DEBUG(llvm::dbgs() << w << "<" << scope << "> ");
    if (auto *sym{scope->symbol()}) {
      LLVM_DEBUG(llvm::dbgs() << sym << " " << *sym << "\n");
    } else {
      if (scope->IsIntrinsicModules()) {
        LLVM_DEBUG(llvm::dbgs() << "IntrinsicModules (no detail)\n");
        return;
      }
      if (scope->kind() == Fortran::semantics::Scope::Kind::BlockConstruct)
        LLVM_DEBUG(llvm::dbgs() << "[block]\n");
      else
        LLVM_DEBUG(llvm::dbgs() << "[anonymous]\n");
    }
  }
  for (const auto &scp : scope->children())
    if (!scp.symbol())
      dumpScope(&scp, depth + 1);
  for (auto iter = scope->begin(); iter != scope->end(); ++iter) {
    common::Reference<semantics::Symbol> sym = iter->second;
    if (auto scp = sym->scope())
      dumpScope(scp, depth + 1);
    else
      LLVM_DEBUG(llvm::dbgs() << w + "  " << &*sym << "   " << *sym << "\n");
  }
}
#endif // NDEBUG

class PFTDumper {
public:
  void dumpPFT(llvm::raw_ostream &outputStream,
               const lower::pft::Program &pft) {
    for (auto &unit : pft.getUnits()) {
      Fortran::common::visit(
          common::visitors{
              [&](const lower::pft::BlockDataUnit &unit) {
                outputStream << getNodeIndex(unit) << " ";
                outputStream << "BlockData: ";
                outputStream << "\nEnd BlockData\n\n";
              },
              [&](const lower::pft::FunctionLikeUnit &func) {
                dumpFunctionLikeUnit(outputStream, func);
              },
              [&](const lower::pft::ModuleLikeUnit &unit) {
                dumpModuleLikeUnit(outputStream, unit);
              },
              [&](const lower::pft::CompilerDirectiveUnit &unit) {
                dumpCompilerDirectiveUnit(outputStream, unit);
              },
              [&](const lower::pft::OpenACCDirectiveUnit &unit) {
                dumpOpenACCDirectiveUnit(outputStream, unit);
              },
          },
          unit);
    }
  }

  llvm::StringRef evaluationName(const lower::pft::Evaluation &eval) {
    return eval.visit([](const auto &parseTreeNode) {
      return parser::ParseTreeDumper::GetNodeName(parseTreeNode);
    });
  }

  void dumpEvaluation(llvm::raw_ostream &outputStream,
                      const lower::pft::Evaluation &eval,
                      const std::string &indentString, int indent = 1) {
    llvm::StringRef name = evaluationName(eval);
    llvm::StringRef newBlock = eval.isNewBlock ? "^" : "";
    // "!" marks an unstructured evaluation. "~" marks one that is structured
    // on the outside but has unstructured internals.
    llvm::StringRef bang = eval.hasUnstructuredInternals()
                               ? "~"
                               : (eval.isUnstructured() ? "!" : "");
    outputStream << indentString;
    if (eval.printIndex)
      outputStream << eval.printIndex << ' ';
    if (eval.hasNestedEvaluations())
      outputStream << "<<" << newBlock << name << bang << ">>";
    else
      outputStream << newBlock << name << bang;
    if (eval.negateCondition)
      outputStream << " [negate]";
    if (eval.constructExit) {
      outputStream << " -> " << eval.constructExit->printIndex;
    } else if (eval.controlSuccessor) {
      outputStream << " -> " << eval.controlSuccessor->printIndex;
      // Multiway branches (computed GO TO, arithmetic IF) put additional
      // targets in extraControlSuccessors; print them so PFT dumps expose
      // every target rather than only the first.
      for (const Fortran::lower::pft::Evaluation *extra :
           eval.extraControlSuccessors)
        outputStream << ", " << extra->printIndex;
    } else if (eval.isA<parser::EntryStmt>() && eval.lexicalSuccessor) {
      outputStream << " -> " << eval.lexicalSuccessor->printIndex;
    }

    // Incoming branches, the inverse of the "-> N" edges above.
    if (const lower::pft::FunctionLikeUnit *unit = eval.getOwningProcedure()) {
      auto it = unit->incomingBranches.find(&eval);
      if (it != unit->incomingBranches.end() && !it->second.empty()) {
        outputStream << " <- ";
        llvm::interleaveComma(it->second, outputStream,
                              [&](const lower::pft::Evaluation *src) {
                                outputStream << src->printIndex;
                              });
      }
    }

    bool extraNewline = false;
    if (!eval.position.empty())
      outputStream << ": " << eval.position.ToString();
    else if (auto *dir = eval.getIf<parser::CompilerDirective>()) {
      extraNewline = dir->source.ToString().back() == '\n';
      outputStream << ": !" << dir->source.ToString();
    }
    if (!extraNewline)
      outputStream << '\n';
    if (eval.hasNestedEvaluations()) {
      dumpEvaluationList(outputStream, *eval.evaluationList, indent + 1);
      outputStream << indentString << "<<End " << name << bang << ">>\n";
    }
  }

  void dumpEvaluation(llvm::raw_ostream &ostream,
                      const lower::pft::Evaluation &eval) {
    dumpEvaluation(ostream, eval, "");
  }

  void dumpEvaluationList(llvm::raw_ostream &outputStream,
                          const lower::pft::EvaluationList &evaluationList,
                          int indent = 1) {
    static const auto white = "                                      ++"s;
    auto indentString = white.substr(0, indent * 2);
    for (const lower::pft::Evaluation &eval : evaluationList)
      dumpEvaluation(outputStream, eval, indentString, indent);
  }

  void
  dumpFunctionLikeUnit(llvm::raw_ostream &outputStream,
                       const lower::pft::FunctionLikeUnit &functionLikeUnit) {
    outputStream << getNodeIndex(functionLikeUnit) << " ";
    llvm::StringRef unitKind;
    llvm::StringRef name;
    llvm::StringRef header;
    if (functionLikeUnit.beginStmt) {
      functionLikeUnit.beginStmt->visit(common::visitors{
          [&](const parser::Statement<parser::ProgramStmt> &stmt) {
            unitKind = "Program";
            name = toStringRef(stmt.statement.v.source);
          },
          [&](const parser::Statement<parser::FunctionStmt> &stmt) {
            unitKind = "Function";
            name = toStringRef(std::get<parser::Name>(stmt.statement.t).source);
            header = toStringRef(stmt.source);
          },
          [&](const parser::Statement<parser::SubroutineStmt> &stmt) {
            unitKind = "Subroutine";
            name = toStringRef(std::get<parser::Name>(stmt.statement.t).source);
            header = toStringRef(stmt.source);
          },
          [&](const parser::Statement<parser::MpSubprogramStmt> &stmt) {
            unitKind = "MpSubprogram";
            name = toStringRef(stmt.statement.v.source);
            header = toStringRef(stmt.source);
          },
          [&](const auto &) { llvm_unreachable("not a valid begin stmt"); },
      });
    } else {
      unitKind = "Program";
      name = "<anonymous>";
    }
    outputStream << unitKind << ' ' << name;
    if (!header.empty())
      outputStream << ": " << header;
    outputStream << '\n';
    dumpEvaluationList(outputStream, functionLikeUnit.evaluationList);
    dumpContainedUnitList(outputStream, functionLikeUnit.containedUnitList);
    outputStream << "End " << unitKind << ' ' << name << "\n\n";
  }

  void dumpModuleLikeUnit(llvm::raw_ostream &outputStream,
                          const lower::pft::ModuleLikeUnit &moduleLikeUnit) {
    outputStream << getNodeIndex(moduleLikeUnit) << " ";
    llvm::StringRef unitKind;
    llvm::StringRef name;
    llvm::StringRef header;
    moduleLikeUnit.beginStmt.visit(common::visitors{
        [&](const parser::Statement<parser::ModuleStmt> &stmt) {
          unitKind = "Module";
          name = toStringRef(stmt.statement.v.source);
          header = toStringRef(stmt.source);
        },
        [&](const parser::Statement<parser::SubmoduleStmt> &stmt) {
          unitKind = "Submodule";
          name = toStringRef(std::get<parser::Name>(stmt.statement.t).source);
          header = toStringRef(stmt.source);
        },
        [&](const auto &) {
          llvm_unreachable("not a valid module begin stmt");
        },
    });
    outputStream << unitKind << ' ' << name << ": " << header << '\n';
    dumpEvaluationList(outputStream, moduleLikeUnit.evaluationList);
    dumpContainedUnitList(outputStream, moduleLikeUnit.containedUnitList);
    outputStream << "End " << unitKind << ' ' << name << "\n\n";
  }

  // Top level directives
  void dumpCompilerDirectiveUnit(
      llvm::raw_ostream &outputStream,
      const lower::pft::CompilerDirectiveUnit &directive) {
    outputStream << getNodeIndex(directive) << " ";
    outputStream << "CompilerDirective: !";
    bool extraNewline =
        directive.get<parser::CompilerDirective>().source.ToString().back() ==
        '\n';
    outputStream
        << directive.get<parser::CompilerDirective>().source.ToString();
    if (!extraNewline)
      outputStream << "\n";
    outputStream << "\n";
  }

  void dumpContainedUnitList(
      llvm::raw_ostream &outputStream,
      const lower::pft::ContainedUnitList &containedUnitList) {
    if (containedUnitList.empty())
      return;
    outputStream << "\nContains\n";
    for (const lower::pft::ContainedUnit &unit : containedUnitList)
      if (const auto *func = std::get_if<lower::pft::FunctionLikeUnit>(&unit)) {
        dumpFunctionLikeUnit(outputStream, *func);
      } else if (const auto *dir =
                     std::get_if<lower::pft::CompilerDirectiveUnit>(&unit)) {
        outputStream << getNodeIndex(*dir) << " ";
        dumpEvaluation(outputStream,
                       lower::pft::Evaluation{
                           dir->get<parser::CompilerDirective>(), dir->parent});
        outputStream << "\n";
      }
    outputStream << "End Contains\n";
  }

  void
  dumpOpenACCDirectiveUnit(llvm::raw_ostream &outputStream,
                           const lower::pft::OpenACCDirectiveUnit &directive) {
    outputStream << getNodeIndex(directive) << " ";
    outputStream << "OpenACCDirective: !$acc ";
    outputStream
        << directive.get<parser::OpenACCRoutineConstruct>().source.ToString();
    outputStream << "\nEnd OpenACCDirective\n\n";
  }

  template <typename T>
  std::size_t getNodeIndex(const T &node) {
    auto addr = static_cast<const void *>(&node);
    auto it = nodeIndexes.find(addr);
    if (it != nodeIndexes.end())
      return it->second;
    nodeIndexes.try_emplace(addr, nextIndex);
    return nextIndex++;
  }
  std::size_t getNodeIndex(const lower::pft::Program &) { return 0; }

private:
  llvm::DenseMap<const void *, std::size_t> nodeIndexes;
  std::size_t nextIndex{1}; // 0 is the root
};

} // namespace

template <typename A, typename T>
static lower::pft::FunctionLikeUnit::FunctionStatement
getFunctionStmt(const T &func) {
  lower::pft::FunctionLikeUnit::FunctionStatement result{
      std::get<parser::Statement<A>>(func.t)};
  return result;
}

template <typename A, typename T>
static lower::pft::ModuleLikeUnit::ModuleStatement getModuleStmt(const T &mod) {
  lower::pft::ModuleLikeUnit::ModuleStatement result{
      std::get<parser::Statement<A>>(mod.t)};
  return result;
}

template <typename A>
static const semantics::Symbol *getSymbol(A &beginStmt) {
  const auto *symbol = beginStmt.visit(common::visitors{
      [](const parser::Statement<parser::ProgramStmt> &stmt)
          -> const semantics::Symbol * { return stmt.statement.v.symbol; },
      [](const parser::Statement<parser::FunctionStmt> &stmt)
          -> const semantics::Symbol * {
        return std::get<parser::Name>(stmt.statement.t).symbol;
      },
      [](const parser::Statement<parser::SubroutineStmt> &stmt)
          -> const semantics::Symbol * {
        return std::get<parser::Name>(stmt.statement.t).symbol;
      },
      [](const parser::Statement<parser::MpSubprogramStmt> &stmt)
          -> const semantics::Symbol * { return stmt.statement.v.symbol; },
      [](const parser::Statement<parser::ModuleStmt> &stmt)
          -> const semantics::Symbol * { return stmt.statement.v.symbol; },
      [](const parser::Statement<parser::SubmoduleStmt> &stmt)
          -> const semantics::Symbol * {
        return std::get<parser::Name>(stmt.statement.t).symbol;
      },
      [](const auto &) -> const semantics::Symbol * {
        llvm_unreachable("unknown FunctionLike or ModuleLike beginStmt");
        return nullptr;
      }});
  assert(symbol && "parser::Name must have resolved symbol");
  return symbol;
}

bool Fortran::lower::pft::Evaluation::lowerAsStructured() const {
  return !lowerAsUnstructured();
}

bool Fortran::lower::pft::Evaluation::lowerAsUnstructured() const {
  return isUnstructured() || clDisableStructuredFir;
}

bool Fortran::lower::pft::Evaluation::lowerBodyAsWrappedRegion() const {
  return hasUnstructuredInternals() && !lowerAsUnstructured();
}

bool Fortran::lower::pft::Evaluation::forceAsUnstructured() const {
  return clDisableStructuredFir;
}

lower::pft::FunctionLikeUnit *
Fortran::lower::pft::Evaluation::getOwningProcedure() const {
  return parent.visit(common::visitors{
      [](lower::pft::FunctionLikeUnit &c) { return &c; },
      [&](lower::pft::Evaluation &c) { return c.getOwningProcedure(); },
      [](auto &) -> lower::pft::FunctionLikeUnit * { return nullptr; },
  });
}

bool Fortran::lower::definedInCommonBlock(const semantics::Symbol &sym) {
  return semantics::FindCommonBlockContaining(sym);
}

/// Is the symbol `sym` a global?
bool Fortran::lower::symbolIsGlobal(const semantics::Symbol &sym,
                                    const lower::pft::Program &program) {
  const auto &ultimate = sym.GetUltimate();
  return ((semantics::IsSaved(ultimate) || program.isMainGlobal(ultimate)) &&
          semantics::CanCUDASymbolBeGlobal(sym)) ||
         lower::definedInCommonBlock(sym) || semantics::IsNamedConstant(sym);
}

namespace {
/// Byte alignment required by \p sym, or zero if it cannot be determined.
static std::size_t getSymbolAlignment(const semantics::Symbol &sym) {
  if (auto dynamicType = evaluate::DynamicType::From(sym))
    return dynamicType->GetAlignment(
        sym.owner().context().targetCharacteristics());
  return 0;
}

/// This helper class sorts the symbols in a scope such that a symbol will
/// be placed after those it depends upon. Otherwise the sort is stable and
/// preserves the order of the symbol table, which is sorted by name. This
/// analysis may also be done for an individual symbol.
struct SymbolDependenceAnalysis {
  explicit SymbolDependenceAnalysis(const semantics::Scope &scope,
                                    const lower::pft::Program &program)
      : program{program} {
    analyzeEquivalenceSets(scope);
    for (const auto &iter : scope)
      analyze(iter.second.get());
    finalize();
  }
  explicit SymbolDependenceAnalysis(const semantics::Symbol &symbol,
                                    const lower::pft::Program &program)
      : program{program} {
    analyzeEquivalenceSets(symbol.owner());
    analyze(symbol);
    finalize();
  }
  /// Analyze the dependencies of a set of module variables that are host
  /// associated (or use associated in host module scopes).
  explicit SymbolDependenceAnalysis(
      const llvm::SetVector<const semantics::Symbol *> &moduleVariables,
      const lower::pft::Program &program)
      : program{program} {
    for (const semantics::Symbol *sym : moduleVariables)
      analyzeLocalEquivalenceSets(sym->owner());
    // Add all aggregate stores to the front of the variable list.
    adjustSize(1);
    for (auto st : stores)
      layeredVarList[0].emplace_back(std::move(st));
    for (const semantics::Symbol *sym : moduleVariables)
      analyze(*sym);
    finalize();
  }
  Fortran::lower::pft::VariableList getVariableList() {
    return std::move(layeredVarList[0]);
  }

private:
  /// Analyze the equivalence sets defined in \p scope, plus the equivalence
  /// sets in host module, submodule, and procedure scopes that may define
  /// symbols referenced in \p scope. This analysis excludes equivalence sets
  /// involving common blocks, which are handled elsewhere.
  void analyzeEquivalenceSets(const semantics::Scope &scope) {
    // FIXME: When this function is called on the scope of an internal
    // procedure whose parent contains an EQUIVALENCE set and the internal
    // procedure uses variables from that EQUIVALENCE set, we end up creating
    // an AggregateStore for those variables unnecessarily.

    // A function defined in a [sub]module has no explicit USE of its ancestor
    // [sub]modules. Analyze those scopes here to accommodate references to
    // symbols in them.
    for (auto *scp = &scope.parent(); !scp->IsGlobal(); scp = &scp->parent())
      if (scp->kind() == Fortran::semantics::Scope::Kind::Module)
        analyzeLocalEquivalenceSets(*scp);
    // Analyze local, USEd, and host procedure scope equivalences.
    for (const auto &iter : scope) {
      const semantics::Symbol &ultimate = iter.second.get().GetUltimate();
      if (!skipSymbol(ultimate))
        analyzeLocalEquivalenceSets(ultimate.owner());
    }
    // Add all aggregate stores to the front of the variable list.
    adjustSize(1);
    // The copy in the loop matters, 'stores' will still be used.
    for (auto st : stores)
      layeredVarList[0].emplace_back(std::move(st));
  }

  /// Analyze the equivalence sets defined locally in \p scope that don't
  /// involve common blocks.
  void analyzeLocalEquivalenceSets(const semantics::Scope &scope) {
    if (scope.equivalenceSets().empty())
      return; // no equivalence sets to analyze
    if (analyzedScopes.contains(&scope))
      return; // equivalence sets already analyzed

    analyzedScopes.insert(&scope);
    std::list<std::list<semantics::SymbolRef>> aggregates =
        Fortran::semantics::GetStorageAssociations(scope);
    for (std::list<semantics::SymbolRef> aggregate : aggregates) {
      const Fortran::semantics::Symbol *aggregateSym = nullptr;
      bool isGlobal = false;
      const semantics::Symbol &first = *aggregate.front();
      // Exclude equivalence sets involving common blocks.
      // Those are handled in instantiateCommon.
      if (lower::definedInCommonBlock(first))
        continue;
      std::size_t start = first.offset();
      std::size_t end = first.offset() + first.size();
      std::size_t alignment = 0;
      const Fortran::semantics::Symbol *namingSym = nullptr;
      for (semantics::SymbolRef symRef : aggregate) {
        const semantics::Symbol &sym = *symRef;
        aliasSyms.insert(&sym);
        if (sym.test(Fortran::semantics::Symbol::Flag::CompilerCreated)) {
          aggregateSym = &sym;
        } else {
          isGlobal |= lower::symbolIsGlobal(sym, program);
          start = std::min(sym.offset(), start);
          end = std::max(sym.offset() + sym.size(), end);
          alignment = std::max(alignment, getSymbolAlignment(sym));
          if (!namingSym || (sym.name() < namingSym->name()))
            namingSym = &sym;
        }
      }
      assert(namingSym && "must contain at least one user symbol");
      if (!aggregateSym) {
        stores.emplace_back(
            Fortran::lower::pft::Variable::Interval{start, end - start},
            *namingSym, isGlobal);
      } else {
        stores.emplace_back(*aggregateSym, *namingSym, isGlobal);
      }
      stores.back().alignment = alignment;
    }
  }

  // Recursively visit each symbol to determine the height of its dependence on
  // other symbols.
  int analyze(const semantics::Symbol &sym) {
    auto done = seen.insert(&sym);
    if (!done.second)
      return 0;
    LLVM_DEBUG(llvm::dbgs() << "analyze symbol " << &sym << " in <"
                            << &sym.owner() << ">: " << sym << '\n');
    const semantics::Symbol &ultimate = sym.GetUltimate();
    if (const auto *details = ultimate.detailsIf<semantics::GenericDetails>()) {
      // Procedure pointers may be "hidden" behind to the generic symbol if they
      // have the same name.
      if (const semantics::Symbol *specific = details->specific())
        analyze(*specific);
      return 0;
    }
    const bool isProcedurePointerOrDummy =
        semantics::IsProcedurePointer(sym) ||
        (semantics::IsProcedure(sym) && IsDummy(sym));
    // A procedure argument in a subprogram with multiple entry points might
    // need a layeredVarList entry to trigger creation of a symbol map entry
    // in some cases. Non-dummy procedures don't.
    if (semantics::IsProcedure(sym) && !isProcedurePointerOrDummy)
      return 0;
    // Derived type component symbols may be collected by "CollectSymbols"
    // below when processing something like "real :: x(derived%component)". The
    // symbol "component" has "ObjectEntityDetails", but it should not be
    // instantiated: it is part of "derived" that should be the only one to
    // be instantiated.
    if (sym.owner().IsDerivedType())
      return 0;

    if (const auto *details =
            ultimate.detailsIf<semantics::NamelistDetails>()) {
      // handle namelist group symbols
      for (const semantics::SymbolRef &s : details->objects())
        analyze(s);
      return 0;
    }
    if (!ultimate.has<semantics::ObjectEntityDetails>() &&
        !isProcedurePointerOrDummy)
      return 0;

    if (sym.has<semantics::DerivedTypeDetails>())
      llvm_unreachable("not yet implemented - derived type analysis");

    // Symbol must be something lowering will have to allocate.
    int depth = 0;
    // Analyze symbols appearing in object entity specification expressions.
    // This ensures these symbols will be instantiated before the current one.
    // This is not done for object entities that are host associated because
    // they must be instantiated from the value of the host symbols.
    // (The specification expressions should not be re-evaluated.)
    if (const auto *details = sym.detailsIf<semantics::ObjectEntityDetails>()) {
      const semantics::DeclTypeSpec *symTy = sym.GetType();
      assert(symTy && "symbol must have a type");
      // check CHARACTER's length
      if (symTy->category() == semantics::DeclTypeSpec::Character)
        if (auto e = symTy->characterTypeSpec().length().GetExplicit())
          for (const auto &s : evaluate::CollectSymbols(*e))
            depth = std::max(analyze(s) + 1, depth);

      auto doExplicit = [&](const auto &bound) {
        if (bound.isExplicit()) {
          semantics::SomeExpr e{*bound.GetExplicit()};
          for (const auto &s : evaluate::CollectSymbols(e))
            depth = std::max(analyze(s) + 1, depth);
        }
      };
      // Handle any symbols in array bound declarations.
      for (const semantics::ShapeSpec &subs : details->shape()) {
        doExplicit(subs.lbound());
        doExplicit(subs.ubound());
      }
      // Handle any symbols in coarray bound declarations.
      for (const semantics::ShapeSpec &subs : details->coshape()) {
        doExplicit(subs.lbound());
        doExplicit(subs.ubound());
      }
      // Handle any symbols in initialization expressions.
      if (auto e = details->init())
        for (const auto &s : evaluate::CollectSymbols(*e))
          if (!s->has<semantics::DerivedTypeDetails>())
            depth = std::max(analyze(s) + 1, depth);
    }

    // Make sure cray pointer is instantiated even if it is not visible.
    if (ultimate.test(Fortran::semantics::Symbol::Flag::CrayPointee))
      depth = std::max(
          analyze(Fortran::semantics::GetCrayPointer(ultimate)) + 1, depth);
    adjustSize(depth + 1);
    bool global = lower::symbolIsGlobal(sym, program);
    layeredVarList[depth].emplace_back(sym, global, depth);
    if (semantics::IsAllocatable(sym))
      layeredVarList[depth].back().setHeapAlloc();
    if (semantics::IsPointer(sym))
      layeredVarList[depth].back().setPointer();
    if (ultimate.attrs().test(semantics::Attr::TARGET))
      layeredVarList[depth].back().setTarget();

    // If there are alias sets, then link the participating variables to their
    // aggregate stores when constructing the new variable on the list.
    if (lower::pft::Variable::AggregateStore *store = findStoreIfAlias(sym))
      layeredVarList[depth].back().setAlias(store->getOffset());
    return depth;
  }

  /// Skip symbol in alias analysis.
  bool skipSymbol(const semantics::Symbol &sym) {
    // Common block equivalences are largely managed by the front end.
    // Compiler generated symbols ('.' names) cannot be equivalenced.
    // FIXME: Equivalence code generation may need to be revisited.
    return !sym.has<semantics::ObjectEntityDetails>() ||
           lower::definedInCommonBlock(sym) || sym.name()[0] == '.';
  }

  // Make sure the table is of appropriate size.
  void adjustSize(std::size_t size) {
    if (layeredVarList.size() < size)
      layeredVarList.resize(size);
  }

  Fortran::lower::pft::Variable::AggregateStore *
  findStoreIfAlias(const Fortran::evaluate::Symbol &sym) {
    const semantics::Symbol &ultimate = sym.GetUltimate();
    const semantics::Scope &scope = ultimate.owner();
    // Expect the total number of EQUIVALENCE sets to be small for a typical
    // Fortran program.
    if (aliasSyms.contains(&ultimate)) {
      LLVM_DEBUG(llvm::dbgs() << "found aggregate containing " << &ultimate
                              << " " << ultimate.name() << " in <" << &scope
                              << "> " << scope.GetName() << '\n');
      std::size_t off = ultimate.offset();
      std::size_t symSize = ultimate.size();
      for (lower::pft::Variable::AggregateStore &v : stores) {
        if (&v.getOwningScope() == &scope) {
          auto intervalOff = std::get<0>(v.interval);
          auto intervalSize = std::get<1>(v.interval);
          if (off >= intervalOff && off < intervalOff + intervalSize)
            return &v;
          // Zero sized symbol in zero sized equivalence.
          if (off == intervalOff && symSize == 0)
            return &v;
        }
      }
      // clang-format off
      LLVM_DEBUG(
          llvm::dbgs() << "looking for " << off << "\n{\n";
          for (lower::pft::Variable::AggregateStore &v : stores) {
            llvm::dbgs() << " in scope: " << &v.getOwningScope() << "\n";
            llvm::dbgs() << "  i = [" << std::get<0>(v.interval) << ".."
                << std::get<0>(v.interval) + std::get<1>(v.interval)
                << "]\n";
          }
          llvm::dbgs() << "}\n");
      // clang-format on
      llvm_unreachable("the store must be present");
    }
    return nullptr;
  }

  /// Flatten the result VariableList.
  void finalize() {
    for (int i = 1, end = layeredVarList.size(); i < end; ++i)
      layeredVarList[0].insert(layeredVarList[0].end(),
                               layeredVarList[i].begin(),
                               layeredVarList[i].end());
  }

  /// The PFT owns the storage choices and must outlive this analysis.
  const lower::pft::Program &program;
  llvm::SmallPtrSet<const semantics::Symbol *, 32> seen;
  std::vector<Fortran::lower::pft::VariableList> layeredVarList;
  llvm::SmallPtrSet<const semantics::Symbol *, 32> aliasSyms;
  /// Set of scopes that have been analyzed for aliases.
  llvm::SmallPtrSet<const semantics::Scope *, 4> analyzedScopes;
  std::vector<Fortran::lower::pft::Variable::AggregateStore> stores;
};
} // namespace

//===----------------------------------------------------------------------===//
// FunctionLikeUnit implementation
//===----------------------------------------------------------------------===//

Fortran::lower::pft::FunctionLikeUnit::FunctionLikeUnit(
    const parser::MainProgram &func, const lower::pft::PftNode &parent,
    const semantics::SemanticsContext &semanticsContext)
    : ProgramUnit{func, parent},
      endStmt{getFunctionStmt<parser::EndProgramStmt>(func)} {
  const auto &programStmt =
      std::get<std::optional<parser::Statement<parser::ProgramStmt>>>(func.t);
  if (programStmt.has_value()) {
    beginStmt = FunctionStatement(programStmt.value());
    const semantics::Symbol *symbol = getSymbol(*beginStmt);
    entryPointList[0].first = symbol;
    scope = symbol->scope();
  } else {
    scope = &semanticsContext.FindScope(
        std::get<parser::Statement<parser::EndProgramStmt>>(func.t).source);
  }
}

Fortran::lower::pft::FunctionLikeUnit::FunctionLikeUnit(
    const parser::FunctionSubprogram &func, const lower::pft::PftNode &parent,
    const semantics::SemanticsContext &)
    : ProgramUnit{func, parent},
      beginStmt{getFunctionStmt<parser::FunctionStmt>(func)},
      endStmt{getFunctionStmt<parser::EndFunctionStmt>(func)} {
  const semantics::Symbol *symbol = getSymbol(*beginStmt);
  entryPointList[0].first = symbol;
  scope = symbol->scope();
}

Fortran::lower::pft::FunctionLikeUnit::FunctionLikeUnit(
    const parser::SubroutineSubprogram &func, const lower::pft::PftNode &parent,
    const semantics::SemanticsContext &)
    : ProgramUnit{func, parent},
      beginStmt{getFunctionStmt<parser::SubroutineStmt>(func)},
      endStmt{getFunctionStmt<parser::EndSubroutineStmt>(func)} {
  const semantics::Symbol *symbol = getSymbol(*beginStmt);
  entryPointList[0].first = symbol;
  scope = symbol->scope();
}

Fortran::lower::pft::FunctionLikeUnit::FunctionLikeUnit(
    const parser::SeparateModuleSubprogram &func,
    const lower::pft::PftNode &parent, const semantics::SemanticsContext &)
    : ProgramUnit{func, parent},
      beginStmt{getFunctionStmt<parser::MpSubprogramStmt>(func)},
      endStmt{getFunctionStmt<parser::EndMpSubprogramStmt>(func)} {
  const semantics::Symbol *symbol = getSymbol(*beginStmt);
  entryPointList[0].first = symbol;
  scope = symbol->scope();
}

void Fortran::lower::pft::FunctionLikeUnit::setHostAssociatedSymbols(
    const llvm::SetVector<const semantics::Symbol *> &symbols) {
  Program *program = getAncestor<Program>(*this);
  assert(program && "pft must have a root");
  hostAssociations.addSymbolsToBind(symbols, *program);
}

Fortran::lower::HostAssociations &
Fortran::lower::pft::FunctionLikeUnit::parentHostAssoc() {
  if (auto *par = parent.getIf<FunctionLikeUnit>())
    return par->hostAssociations;
  llvm::report_fatal_error("parent is not a function");
}

bool Fortran::lower::pft::FunctionLikeUnit::parentHasTupleHostAssoc() {
  if (auto *par = parent.getIf<FunctionLikeUnit>())
    return par->hostAssociations.hasTupleAssociations();
  return false;
}

bool Fortran::lower::pft::FunctionLikeUnit::parentHasHostAssoc() {
  if (auto *par = parent.getIf<FunctionLikeUnit>())
    return !par->hostAssociations.empty();
  return false;
}

parser::CharBlock
Fortran::lower::pft::FunctionLikeUnit::getStartingSourceLoc() const {
  if (beginStmt)
    return stmtSourceLoc(*beginStmt);
  // Without a begin statement, e.g. for a main program with no program-stmt,
  // the position comes from the scope. The scope source range may span an
  // INCLUDE boundary, and such a range has no single provenance, so it maps to
  // no source position at all. Narrow it to its first character, which does
  // have a single provenance, so that the unit does not end up with an unknown
  // location.
  parser::CharBlock range{scope->sourceRange()};
  if (range.empty())
    return range;
  return parser::CharBlock{range.begin(), 1};
}

//===----------------------------------------------------------------------===//
// ModuleLikeUnit implementation
//===----------------------------------------------------------------------===//

Fortran::lower::pft::ModuleLikeUnit::ModuleLikeUnit(
    const parser::Module &m, const lower::pft::PftNode &parent)
    : ProgramUnit{m, parent}, beginStmt{getModuleStmt<parser::ModuleStmt>(m)},
      endStmt{getModuleStmt<parser::EndModuleStmt>(m)} {}

Fortran::lower::pft::ModuleLikeUnit::ModuleLikeUnit(
    const parser::Submodule &m, const lower::pft::PftNode &parent)
    : ProgramUnit{m, parent},
      beginStmt{getModuleStmt<parser::SubmoduleStmt>(m)},
      endStmt{getModuleStmt<parser::EndSubmoduleStmt>(m)} {}

parser::CharBlock
Fortran::lower::pft::ModuleLikeUnit::getStartingSourceLoc() const {
  return stmtSourceLoc(beginStmt);
}
const Fortran::semantics::Scope &
Fortran::lower::pft::ModuleLikeUnit::getScope() const {
  const Fortran::semantics::Symbol *symbol = getSymbol(beginStmt);
  assert(symbol && symbol->scope() &&
         "Module statement must have a symbol with a scope");
  return *symbol->scope();
}

//===----------------------------------------------------------------------===//
// BlockDataUnit implementation
//===----------------------------------------------------------------------===//

Fortran::lower::pft::BlockDataUnit::BlockDataUnit(
    const parser::BlockData &bd, const lower::pft::PftNode &parent,
    const semantics::SemanticsContext &semanticsContext)
    : ProgramUnit{bd, parent},
      symTab{semanticsContext.FindScope(
          std::get<parser::Statement<parser::EndBlockDataStmt>>(bd.t).source)} {
}

//===----------------------------------------------------------------------===//
// Variable implementation
//===----------------------------------------------------------------------===//

bool Fortran::lower::pft::Variable::isRuntimeTypeInfoData() const {
  // So far, use flags to detect if this symbol were generated during
  // semantics::BuildRuntimeDerivedTypeTables(). Scope cannot be used since the
  // symbols are injected in the user scopes defining the described derived
  // types. A robustness improvement for this test could be to get hands on the
  // semantics::RuntimeDerivedTypeTables and to check if the symbol names
  // belongs to this structure.
  using Flags = Fortran::semantics::Symbol::Flag;
  const auto *nominal = std::get_if<Nominal>(&var);
  return nominal && nominal->symbol->test(Flags::CompilerCreated) &&
         nominal->symbol->test(Flags::ReadOnly);
}

//===----------------------------------------------------------------------===//
// API implementation
//===----------------------------------------------------------------------===//

std::unique_ptr<lower::pft::Program>
Fortran::lower::createPFT(const parser::Program &root,
                          const semantics::SemanticsContext &semanticsContext,
                          const LoweringOptions &loweringOptions) {
  PFTBuilder walker(semanticsContext, loweringOptions);
  Walk(root, walker);
  return walker.result();
}

void Fortran::lower::dumpPFT(llvm::raw_ostream &outputStream,
                             const lower::pft::Program &pft) {
  PFTDumper{}.dumpPFT(outputStream, pft);
}

void Fortran::lower::pft::Program::dump() const {
  dumpPFT(llvm::errs(), *this);
}

void Fortran::lower::pft::Evaluation::dump() const {
  PFTDumper{}.dumpEvaluation(llvm::errs(), *this);
}

void Fortran::lower::pft::Variable::dump() const {
  if (auto *s = std::get_if<Nominal>(&var)) {
    llvm::errs() << s->symbol << " " << *s->symbol;
    llvm::errs() << " (depth: " << s->depth << ')';
    if (s->global)
      llvm::errs() << ", global";
    if (s->heapAlloc)
      llvm::errs() << ", allocatable";
    if (s->pointer)
      llvm::errs() << ", pointer";
    if (s->target)
      llvm::errs() << ", target";
    if (s->aliaser)
      llvm::errs() << ", equivalence(" << s->aliasOffset << ')';
  } else if (auto *s = std::get_if<AggregateStore>(&var)) {
    llvm::errs() << "interval[" << std::get<0>(s->interval) << ", "
                 << std::get<1>(s->interval) << "]:";
    llvm::errs() << " name: " << toStringRef(s->getNamingSymbol().name());
    if (s->isGlobal())
      llvm::errs() << ", global";
    if (s->initialValueSymbol)
      llvm::errs() << ", initial value: {" << *s->initialValueSymbol << "}";
  } else {
    llvm_unreachable("not a Variable");
  }
  llvm::errs() << '\n';
}

void Fortran::lower::pft::dump(Fortran::lower::pft::VariableList &variableList,
                               std::string s) {
  llvm::errs() << (s.empty() ? "VariableList" : s) << " " << &variableList
               << " size=" << variableList.size() << "\n";
  for (auto var : variableList) {
    llvm::errs() << "  ";
    var.dump();
  }
}

void Fortran::lower::pft::FunctionLikeUnit::dump() const {
  PFTDumper{}.dumpFunctionLikeUnit(llvm::errs(), *this);
}

void Fortran::lower::pft::ModuleLikeUnit::dump() const {
  PFTDumper{}.dumpModuleLikeUnit(llvm::errs(), *this);
}

/// The BlockDataUnit dump is just the associated symbol table.
void Fortran::lower::pft::BlockDataUnit::dump() const {
  llvm::errs() << "block data {\n" << symTab << "\n}\n";
}

/// Find or create ordered records using this Program's storage selection.
const lower::pft::VariableList &
lower::pft::Program::getScopeVariableList(const semantics::Scope &scope) {
  LLVM_DEBUG(llvm::dbgs() << "\ngetScopeVariableList of scope <" << &scope
                          << "> " << scope.GetName() << "\n");
  auto iter = scopeVariableListMap.find(&scope);
  if (iter == scopeVariableListMap.end()) {
    SymbolDependenceAnalysis sda(scope, *this);
    iter = scopeVariableListMap.emplace(&scope, sda.getVariableList()).first;
  }
  return iter->second;
}

/// Create an ordered list of equivalences and variables in \p scope.
/// The result is not cached.
lower::pft::VariableList
lower::pft::getScopeVariableList(const semantics::Scope &scope,
                                 const Program &program) {
  LLVM_DEBUG(
      llvm::dbgs() << "\ngetScopeVariableList of [sub]program|block scope <"
                   << &scope << "> " << scope.GetName() << "\n");
  SymbolDependenceAnalysis sda(scope, program);
  return sda.getVariableList();
}

/// Create an ordered list of equivalences and variables that \p symbol
/// depends on (no caching). Include \p symbol at the end of the list.
lower::pft::VariableList
lower::pft::getDependentVariableList(const semantics::Symbol &symbol,
                                     const Program &program) {
  LLVM_DEBUG(llvm::dbgs() << "\ngetDependentVariableList of " << &symbol
                          << " - " << symbol << "\n");
  SymbolDependenceAnalysis sda(symbol, program);
  return sda.getVariableList();
}

static bool
isGenericHidingProcedurePointer(const Fortran::semantics::Symbol &sym) {
  if (const auto *generic = sym.detailsIf<Fortran::semantics::GenericDetails>())
    if (const Fortran::semantics::Symbol *specific = generic->specific())
      return Fortran::semantics::IsProcedurePointer(*specific);
  return false;
}

/// Collect the canonical list of host [sub]module variables referenced in \p
/// funit. A symbol is considered a host module variable if it is an
/// ObjectEntityDetails, a ProcedurePointer, or a NamelistDetails symbol whose
/// ultimate owning scope is a [sub]module scope containing \p funit's scope.
/// Namelist groups are expanded to the set of their objects. A COMMON block
/// name (e.g. in an OpenACC data clause) is expanded to the objects in the
/// block's storage, including those EQUIVALENCEd with its members; their
/// instantiation also gives the block an address in \p funit.
static void collectHostAssociatedModuleVariables(
    const Fortran::lower::pft::FunctionLikeUnit &funit,
    llvm::SetVector<const Fortran::semantics::Symbol *> &moduleVariables) {
  auto addIfHostModuleVariable = [&](const Fortran::semantics::Symbol &sym) {
    const Fortran::semantics::Symbol &ultimate = sym.GetUltimate();
    if (ultimate.has<Fortran::semantics::CommonBlockDetails>()) {
      if (ultimate.owner().kind() == Fortran::semantics::Scope::Kind::Module)
        for (const Fortran::semantics::Symbol *member :
             Fortran::lower::getCommonBlockStorageMembers(ultimate))
          moduleVariables.insert(&member->GetUltimate());
      return;
    }
    const auto *namelistDetails =
        ultimate.detailsIf<Fortran::semantics::NamelistDetails>();
    if (!ultimate.has<Fortran::semantics::ObjectEntityDetails>() &&
        !Fortran::semantics::IsProcedurePointer(ultimate) &&
        !isGenericHidingProcedurePointer(ultimate) && !namelistDetails)
      return;
    const Fortran::semantics::Scope &symbolScope =
        Fortran::semantics::FollowHostAssoc(sym).owner();
    if (symbolScope.kind() != Fortran::semantics::Scope::Kind::Module)
      return;
    if (namelistDetails) {
      // Namelist symbols are processed on the fly in IO lowering, which
      // needs to be able to access each of their objects. Capture the
      // objects rather than the namelist symbol itself.
      for (const auto &namelistObject : namelistDetails->objects())
        moduleVariables.insert(&namelistObject->GetUltimate());
    } else {
      moduleVariables.insert(&ultimate);
    }
  };
  Fortran::lower::pft::visitAllSymbols(funit, addIfHostModuleVariable);
}

/// Create an ordered list of equivalences and variables from host
/// [sub]modules of \p funit that are referenced in \p funit. The result is
/// not cached.
lower::pft::VariableList
lower::pft::getHostModuleVariableList(const FunctionLikeUnit &funit) {
  LLVM_DEBUG(llvm::dbgs() << "\ngetHostModuleVariableList of funit scope <"
                          << &funit.getScope() << "> "
                          << funit.getScope().GetName() << "\n");
  llvm::SetVector<const semantics::Symbol *> moduleVariables;
  collectHostAssociatedModuleVariables(funit, moduleVariables);
  const Program *program = getAncestor<Program>(funit);
  assert(program && "pft must have a root");
  SymbolDependenceAnalysis sda(moduleVariables, *program);
  return sda.getVariableList();
}

namespace {

/// Visit symbols in source syntax, analyzed expressions and their dependencies.
struct SymbolVisitor {
  /// Callbacks must remain valid during the walk. The hook may handle a node;
  /// returning false skips its default traversal.
  explicit SymbolVisitor(
      llvm::function_ref<void(const semantics::Symbol &)> callback,
      llvm::function_ref<bool(SymbolVisit)> preVisit = {})
      : callback{callback}, preVisit{preVisit} {}

  template <typename A>
  bool Pre(const A &x) {
    if constexpr (Fortran::parser::HasTypedExpr<A>::value) {
      // Some parse tree Expr may legitimately be un-analyzed after semantics
      // (for instance PDT component initial value in the PDT definition body).
      if (const auto *expr = Fortran::semantics::GetExpr(nullptr, x)) {
        if (!enter(expr))
          return false;
        visitExpr(*expr);
      }
    } else if constexpr (Fortran::parser::HasTypedAssignment<A>::value) {
      // Let the hook handle the analyzed assignment. If it does, skip
      // source operands, which may include names the hook excludes.
      if (preVisit && x.typedAssignment && x.typedAssignment->v &&
          !enter(&*x.typedAssignment->v))
        return false;
    }
    return true;
  }

  /// With a hook, offer the analyzed call or skip it if analysis is absent.
  bool Pre(const parser::CallStmt &call) {
    if (preVisit && (!call.typedCall || !enter(&*call.typedCall)))
      return false;
    return Pre<parser::CallStmt>(call);
  }

  /// Let the hook skip SHARED locality names, which need no value evaluation.
  bool Pre(const parser::LocalitySpec::Shared &shared) {
    return enter(SymbolVisitKind::SharedLocality) &&
           Pre<parser::LocalitySpec::Shared>(shared);
  }

  bool Pre(const Fortran::parser::Name &name) {
    if (const semantics::Symbol *symbol = name.symbol)
      visitSymbol(*symbol);
    return false;
  }

  bool Pre(const Fortran::parser::AccClause::UseDevice &useDevice) {
    // For use_device, each symbol's parser Name has been given a local copy
    // of the symbol with the DEVICE attribute. The original symbol will be
    // needed in lowering and may not appear in the parse tree of the function
    // anymore. Visit it now: it is not directly accessible from the construct
    // symbol, so the parent scope must be searched to find it.
    for (const auto &accObject : useDevice.v.v) {
      if (const semantics::Symbol *deviceSym =
              Fortran::parser::GetFirstName(accObject).symbol) {
        if (const semantics::Symbol *hostSym =
                deviceSym->owner().parent().FindSymbol(deviceSym->name()))
          visitSymbol(*hostSym);
      }
    }
    // Continue visiting the ACC construct symbol and any symbols used in
    // designator index expressions.
    return true;
  }

  template <typename T>
  void visitExpr(const Fortran::evaluate::Expr<T> &expr) {
    for (const semantics::Symbol &symbol :
         Fortran::evaluate::CollectSymbols(expr))
      visitSymbol(symbol);
  }

  void visitSymbol(const Fortran::semantics::Symbol &symbol) {
    callback(symbol);
    if (!enter(SymbolVisitKind::Dependencies))
      return;
    // - Visit statement function body since it will be inlined in lowering.
    // - Visit function results specification expressions because allocations
    //   happens on the caller side.
    if (const auto *subprogramDetails =
            symbol.detailsIf<Fortran::semantics::SubprogramDetails>()) {
      if (const auto &maybeExpr = subprogramDetails->stmtFunction()) {
        visitExpr(*maybeExpr);
      } else {
        if (subprogramDetails->isFunction()) {
          // Visit result extents expressions that are explicit.
          const Fortran::semantics::Symbol &result =
              subprogramDetails->result();
          if (const auto *objectDetails =
                  result.detailsIf<Fortran::semantics::ObjectEntityDetails>())
            if (objectDetails->shape().IsExplicitShape())
              for (const Fortran::semantics::ShapeSpec &shapeSpec :
                   objectDetails->shape()) {
                visitExpr(shapeSpec.lbound().GetExplicit().value());
                visitExpr(shapeSpec.ubound().GetExplicit().value());
              }
        }
      }
    }
    if (Fortran::semantics::IsProcedure(symbol)) {
      if (auto dynamicType = Fortran::evaluate::DynamicType::From(symbol)) {
        // Visit result length specification expressions that are explicit.
        if (dynamicType->category() ==
            Fortran::common::TypeCategory::Character) {
          if (std::optional<Fortran::evaluate::ExtentExpr> length =
                  dynamicType->GetCharLength())
            visitExpr(*length);
        } else if (const Fortran::semantics::DerivedTypeSpec *derivedTypeSpec =
                       Fortran::evaluate::GetDerivedTypeSpec(dynamicType)) {
          for (const auto &[_, param] : derivedTypeSpec->parameters())
            if (const Fortran::semantics::MaybeIntExpr &expr =
                    param.GetExplicit())
              visitExpr(expr.value());
        }
      }
    }
    // - CrayPointer needs to be available whenever a CrayPointee is used.
    if (symbol.GetUltimate().test(
            Fortran::semantics::Symbol::Flag::CrayPointee))
      visitSymbol(Fortran::semantics::GetCrayPointer(symbol));
  }

  template <typename A>
  constexpr void Post(const A &) {}

private:
  /// Allow default traversal unless the hook handles or rejects the node.
  bool enter(SymbolVisit node) const { return !preVisit || preVisit(node); }

  llvm::function_ref<void(const semantics::Symbol &)> callback;
  llvm::function_ref<bool(SymbolVisit)> preVisit;
};

template <typename A>
void visitSymbols(const A &node,
                  llvm::function_ref<void(const semantics::Symbol &)> callback,
                  llvm::function_ref<bool(SymbolVisit)> preVisit) {
  SymbolVisitor visitor{callback, preVisit};
  parser::Walk(node, visitor);
}

} // namespace

void Fortran::lower::pft::visitAllSymbols(
    const Fortran::lower::pft::FunctionLikeUnit &funit,
    const std::function<void(const Fortran::semantics::Symbol &)> callBack) {
  funit.visit([&](const auto &functionParserNode) {
    visitSymbols(functionParserNode, callBack);
  });
}

void Fortran::lower::pft::visitAllSymbols(
    const Fortran::lower::pft::Evaluation &eval,
    const std::function<void(const Fortran::semantics::Symbol &)> callBack) {
  eval.visit([&](const auto &functionParserNode) {
    visitSymbols(functionParserNode, callBack);
  });
}

/// True if \p target lies within \p construct. In `strict` mode, a null
/// target and the construct's own exit block count as *outside*; in
/// non-strict mode they count as *inside* (a natural fall-through that
/// doesn't leave the construct).
static bool isInsideConstruct(const Fortran::lower::pft::Evaluation *target,
                              const Fortran::lower::pft::Evaluation &construct,
                              bool strict) {
  if (!target)
    return !strict;

  if (target == construct.constructExit)
    return !strict;

  for (const Fortran::lower::pft::Evaluation *p = target; p;
       p = p->parentConstruct)
    if (p == &construct)
      return true;

  return false;
}

/// Single walk of \p construct's nested evaluations that combines every
/// wrappability check that inspects the construct's own body:
///
///   * branches whose target escapes \p construct — the wrap's
///     scf.execute_region can't have out-of-region successors;
///   * ReturnStmt — its lowering creates the function's final block in
///     the current region, which would mis-parent the func.return;
///   * infinite DoConstruct — its body can't reach the wrap's yield,
///     RegionDCE would then drop the entire scf.execute_region;
///   * listless assigned GO TO (`go to v`) — analyzeBranches only sees
///     ASSIGNs earlier in program order, so later ASSIGNs whose labels
///     escape \p construct would be invisible.
///
/// Multiway branches (computed GO TO, arithmetic IF) record only the
/// first target in controlSuccessor; the remaining targets live in
/// extraControlSuccessors and must be checked or an escaping branch
/// would silently slip through.
static bool
hasUnwrappableInternals(const Fortran::lower::pft::Evaluation &construct) {
  auto isInfiniteDo = [](const parser::DoConstruct *d) {
    return d && !d->GetLoopControl().has_value();
  };

  // The construct itself must not be an infinite DO.
  if (isInfiniteDo(construct.getIf<parser::DoConstruct>()))
    return true;

  // Preserve the prior branchesAreInternal semantics: a construct with no
  // evaluationList is treated as not wrappable.
  if (!construct.evaluationList)
    return true;

  auto targetIsInternal = [&](const Fortran::lower::pft::Evaluation *target) {
    return isInsideConstruct(target, construct, /*strict=*/false);
  };

  std::function<bool(const Fortran::lower::pft::EvaluationList &)> walk =
      [&](const Fortran::lower::pft::EvaluationList &list) -> bool {
    for (const Fortran::lower::pft::Evaluation &e : list) {
      if (e.isA<parser::ReturnStmt>())
        return true;

      if (isInfiniteDo(e.getIf<parser::DoConstruct>()))
        return true;

      if (const auto *s = e.getIf<parser::AssignedGotoStmt>())
        if (std::get<std::list<parser::Label>>(s->t).empty())
          return true;

      if (e.controlSuccessor && !targetIsInternal(e.controlSuccessor))
        return true;
      for (const Fortran::lower::pft::Evaluation *extra :
           e.extraControlSuccessors)
        if (!targetIsInternal(extra))
          return true;

      if (e.evaluationList && walk(*e.evaluationList))
        return true;
    }
    return false;
  };

  return walk(*construct.evaluationList);
}

/// True if any eval outside \p construct branches strictly inside it.
/// Such branches would cross the scf.execute_region boundary at lowering.
static bool
hasIncomingBranch(const Fortran::lower::pft::Evaluation &construct) {
  const Fortran::lower::pft::FunctionLikeUnit *funit =
      construct.getOwningProcedure();
  if (!funit)
    return false;

  auto targetIsStrictlyInside = [&](const Fortran::lower::pft::Evaluation *t) {
    return isInsideConstruct(t, construct, /*strict=*/true);
  };
  std::function<bool(const Fortran::lower::pft::EvaluationList &)> walk =
      [&](const Fortran::lower::pft::EvaluationList &list) -> bool {
    for (const Fortran::lower::pft::Evaluation &e : list) {
      if (!isInsideConstruct(&e, construct, /*strict=*/true)) {
        if (e.controlSuccessor && targetIsStrictlyInside(e.controlSuccessor))
          return true;
        for (const Fortran::lower::pft::Evaluation *extra :
             e.extraControlSuccessors)
          if (targetIsStrictlyInside(extra))
            return true;
      }

      if (e.evaluationList && walk(*e.evaluationList))
        return true;
    }

    return false;
  };

  // TODO: This is potentially expensive and we might need to prevent running
  // this walk more than once somehow.
  return walk(funit->evaluationList);
}

/// The DoConstructs enclosing (and including) a DO evaluation; index k holds
/// the one at depth k, so index 0 is the evaluation's own DO.
using DoConstructChain = llvm::SmallVector<const parser::DoConstruct *, 4>;

/// Value of \p intExpr, or INT64_MAX if it isn't a compile-time constant.
///
/// This is used for the loop count of the OpenACC `collapse(N)` clause, which
/// requires N to be a positive scalar integer constant expression. A constant
/// too large to be represented in an int64_t would be truncated by ToInt64
/// rather than reported, so a value that is not positive is treated like a
/// non-constant one rather than being used. INT64_MAX makes every enclosing
/// loop count as associated with the directive, which is the safe answer here
/// because it only prevents wrapping.
///
/// OpenMP uses semantics::omp::GetAffectedNestDepthWithReason instead, which
/// covers the loop transforming directives as well as the clauses.
static int64_t
constantValueOrMax(const parser::ScalarIntConstantExpr &intExpr) {
  if (const auto *expr = semantics::GetExpr(intExpr))
    if (auto v = evaluate::ToInt64(*expr))
      if (*v > 0)
        return *v;
  return common::numeric_limits<int64_t>::max();
}

/// Fill \p chain with the DoConstruct at each depth above (and including)
/// \p eval, and return the innermost enclosing evaluation that is not a
/// DoConstruct — the one a directive would be attached to. Returns null if
/// \p eval is not a DoConstruct or has no such enclosing evaluation.
static const Fortran::lower::pft::Evaluation *
collectEnclosingDoChain(const Fortran::lower::pft::Evaluation &eval,
                        DoConstructChain &chain) {
  const auto *doConstruct = eval.getIf<parser::DoConstruct>();
  if (!doConstruct)
    return nullptr;
  chain.push_back(doConstruct);

  for (const Fortran::lower::pft::Evaluation *p = eval.parentConstruct; p;
       p = p->parentConstruct) {
    if (const auto *d = p->getIf<parser::DoConstruct>()) {
      chain.push_back(d);
      continue;
    }
    return p;
  }
  return nullptr;
}

/// True if the DO at depth 0 of \p chain is one of the \p n loops a directive
/// associates with itself, given that the directive's body DO is \p body.
///
/// \p body is the outermost candidate, so the evaluation sits at depth
/// `index of body in chain` below it and is associated iff that depth < \p n.
/// A \p body outside \p chain is not an error: OpenMPLoopConstruct's body is
/// found by searching the construct's block (looking through a BLOCK
/// construct), so it can name a DO that is not on this ancestor chain.
static bool isAssociatedLoop(const DoConstructChain &chain,
                             const parser::DoConstruct *body, int64_t n) {
  if (!body)
    return false;
  auto it = llvm::find(chain, body);
  if (it == chain.end())
    return false;
  return std::distance(chain.begin(), it) < n;
}

/// True if \p eval is a DoConstruct sitting directly in the body of an
/// `!$acc kernels` region, i.e. attached to the directive itself rather than
/// nested inside another loop.
///
/// Such a loop is the one the directive parallelizes, so it must keep its
/// Fortran loop structure: wrapping its CFG in an scf.execute_region would
/// leave the kernels region with nothing to partition. Loops nested deeper in
/// the region are unaffected — hiding an inner loop's CFG still leaves the
/// enclosing loop available to the directive.
static bool isAccKernelsBody(const Fortran::lower::pft::Evaluation &eval) {
  if (!eval.isA<parser::DoConstruct>())
    return false;

  const Fortran::lower::pft::Evaluation *p = eval.parentConstruct;
  if (!p)
    return false;

  const auto *acc = p->getIf<parser::OpenACCConstruct>();
  if (!acc)
    return false;

  const auto *block = std::get_if<parser::OpenACCBlockConstruct>(&acc->u);
  if (!block)
    return false;

  const auto &beginDir = std::get<parser::AccBeginBlockDirective>(block->t);
  return std::get<parser::AccBlockDirective>(beginDir.t).v ==
         llvm::acc::Directive::ACCD_kernels;
}

/// True if \p eval is a DoConstruct attached to an enclosing OpenACC loop.
static bool isAccLoopBody(const Fortran::lower::pft::Evaluation &eval) {
  DoConstructChain chain;
  const Fortran::lower::pft::Evaluation *p =
      collectEnclosingDoChain(eval, chain);
  if (!p)
    return false;

  const auto *acc = p->getIf<parser::OpenACCConstruct>();
  if (!acc)
    return false;

  // N from `collapse(N)`, or 1 if no clause.
  auto collapseValue = [](const parser::AccClauseList &cl) -> int64_t {
    for (const parser::AccClause &c : cl.v)
      if (const auto *cc = std::get_if<parser::AccClause::Collapse>(&c.u))
        return constantValueOrMax(
            std::get<parser::ScalarIntConstantExpr>(cc->v.t));
    return 1;
  };

  const parser::DoConstruct *body = nullptr;
  int64_t n = 1;
  if (const auto *loop = std::get_if<parser::OpenACCLoopConstruct>(&acc->u)) {
    if (const auto &b = std::get<std::optional<parser::DoConstruct>>(loop->t))
      body = &b.value();
    n = collapseValue(std::get<parser::AccClauseList>(std::get<0>(loop->t).t));
  } else if (const auto *comb =
                 std::get_if<parser::OpenACCCombinedConstruct>(&acc->u)) {
    if (const auto &b = std::get<std::optional<parser::DoConstruct>>(comb->t))
      body = &b.value();
    n = collapseValue(std::get<parser::AccClauseList>(std::get<0>(comb->t).t));
  }

  return isAssociatedLoop(chain, body, n);
}

/// True if \p eval is a DoConstruct attached to an enclosing OpenMP loop.
static bool isOmpLoopBody(const Fortran::lower::pft::Evaluation &eval,
                          const semantics::SemanticsContext &semaCtx) {
  DoConstructChain chain;
  const Fortran::lower::pft::Evaluation *p =
      collectEnclosingDoChain(eval, chain);
  if (!p)
    return false;

  const auto *omp = p->getIf<parser::OpenMPConstruct>();
  if (!omp)
    return false;

  const auto *loop = std::get_if<parser::OpenMPLoopConstruct>(&omp->u);
  if (!loop)
    return false;

  llvm::omp::Version version = semaCtx.langOptions().getOpenMPVersion();
  auto [depth, _] =
      semantics::omp::GetAffectedNestDepthWithReason(loop->BeginDir(), version);
  int64_t n = depth.value.value_or(1);

  return isAssociatedLoop(chain, loop->GetNestedLoop(), n);
}

/// The evaluations forming a loop's body: everything between the loop control
/// statements, which bracket it and are lowered outside any body wrap.
static llvm::iterator_range<Fortran::lower::pft::EvaluationList::const_iterator>
loopBodyRange(const Fortran::lower::pft::Evaluation &loop) {
  const auto &list = *loop.evaluationList;
  return llvm::make_range(std::next(list.begin()), std::prev(list.end()));
}

/// True when \p eval lies in \p loop's body rather than in its loop control.
static bool isInLoopBody(const Fortran::lower::pft::Evaluation *eval,
                         const Fortran::lower::pft::Evaluation &loop) {
  if (!eval || !loop.evaluationList || loop.evaluationList->empty())
    return false;
  const Fortran::lower::pft::Evaluation *first = &loop.evaluationList->front();
  const Fortran::lower::pft::Evaluation *last = &loop.evaluationList->back();
  for (const Fortran::lower::pft::Evaluation *p = eval; p;
       p = p->parentConstruct)
    if (p->parentConstruct == &loop)
      return p != first && p != last;
  return false;
}

/// A loop that can be lowered structurally even though its body holds
/// unstructured control flow, because that control flow is confined to the body
/// and can be folded into an SESE region.
///
/// The loop qualifies when:
///   1. every branch leaving its body lands back inside that body, and
///   2. every branch into its body comes from inside that body,
/// and the body holds nothing a region cannot accommodate: an infinite DO
/// never reaches the region's yield so RegionDCE would drop it, a ReturnStmt
/// builds the function's final block in the current region, and a listless
/// assigned GO TO has targets that cannot be enumerated -- so condition 1
/// cannot be decided at all rather than merely failing.
///
/// A CYCLE is not an escape: its target is the EndDoStmt, which is where the
/// wrap's yield sits, so it lands on the boundary. An EXIT targets the
/// construct exit, beyond the loop entirely, and does escape.
/// Return true if control can get from where \p start branches back to \p
/// start itself, without leaving \p loop's body.
///
/// A branch closes a cycle with whatever carries control back to it, and that
/// return path is made of ordinary statements: the one branched to simply runs
/// on, through the constructs it meets, until it reaches the branch again.
/// Following a single path would lose the way back wherever control could go
/// more than one way, so every successor is followed.
///
/// A cycle may run forever, which disqualifies the loop holding it: its
/// structured form puts the body in an scf.execute_region carrying no memory
/// effects, and DCE deletes such a region outright. Whether the cycle can be
/// left is not checked, so a loop that does terminate is rejected as well.
///
/// The search stays inside the body. Beyond it lies the loop's own iteration
/// edge, from the EndDoStmt back to the DO statement, which would carry the
/// search back into the body and make every branch look like a cycle.
static bool startsBranchCycle(const Fortran::lower::pft::Evaluation &start,
                              const Fortran::lower::pft::Evaluation &loop) {
  // Only a GO TO starts the search. A loop reaches its own DO statement from
  // its EndDoStmt on every iteration, and asking of either would find that
  // edge and call the loop holding it non-terminating.
  if (!start.getIf<parser::GotoStmt>() &&
      !start.getIf<parser::AssignedGotoStmt>())
    return false;

  // Every way control may leave \p e: where it branches, and the statement
  // after it.
  // A loop reaches its own DO statement from its EndDoStmt on every iteration.
  // That edge would lead the search back through the loop's body and make any
  // branch inside it look like a cycle, so it is skipped: the loop terminates
  // through its own control.
  auto isOwnIterationEdge = [](const Fortran::lower::pft::Evaluation &e,
                               const Fortran::lower::pft::Evaluation *target) {
    const Fortran::lower::pft::Evaluation *parent = e.parentConstruct;
    return parent && parent->getIf<parser::DoConstruct>() &&
           parent->evaluationList && &parent->evaluationList->back() == &e &&
           &parent->evaluationList->front() == target;
  };

  auto successors =
      [&](const Fortran::lower::pft::Evaluation &e,
          llvm::SmallVectorImpl<const Fortran::lower::pft::Evaluation *> &out) {
        if (e.controlSuccessor && !isOwnIterationEdge(e, e.controlSuccessor))
          out.push_back(e.controlSuccessor);
        for (const Fortran::lower::pft::Evaluation *extra :
             e.extraControlSuccessors)
          out.push_back(extra);
        // A GO TO reaches only its target; the statement it precedes is not a
        // successor of it. An assigned GO TO reaches every label ASSIGNed to
        // its variable, which the successors already name.
        if (!e.getIf<parser::GotoStmt>() &&
            !e.getIf<parser::AssignedGotoStmt>() && e.lexicalSuccessor)
          out.push_back(e.lexicalSuccessor);
      };

  llvm::SmallVector<const Fortran::lower::pft::Evaluation *> worklist;
  successors(start, worklist);

  llvm::SmallPtrSet<const Fortran::lower::pft::Evaluation *, 16> seen;
  while (!worklist.empty()) {
    const Fortran::lower::pft::Evaluation *e = worklist.pop_back_val();
    if (e == &start)
      return true;
    if (!isInLoopBody(e, loop) || !seen.insert(e).second)
      continue;
    successors(*e, worklist);
  }
  return false;
}

static bool isStructurableWithUnstructuredInternals(
    const Fortran::lower::pft::Evaluation &loop,
    const Fortran::lower::pft::FunctionLikeUnit &unit) {

  if (!loop.isUnstructured() || !loop.evaluationList ||
      loop.evaluationList->size() < 3)
    return false;

  // Only an increment loop or a do concurrent keeps all of its control outside
  // the body. A DO WHILE or an infinite DO lowers through a header block and a
  // back edge, so the loop's own control flow runs through the body a wrap
  // would cover.
  const auto *doConstruct = loop.getIf<parser::DoConstruct>();
  if (!doConstruct)
    return false;

  const auto &loopControl = doConstruct->GetLoopControl();
  if (!loopControl)
    return false;

  // A do concurrent header puts no control flow in the body: its indices are
  // always integer, and its mask is a test inside the innermost loop. The body
  // checks below still apply.
  if (!std::holds_alternative<parser::LoopControl::Concurrent>(
          loopControl->u)) {
    const auto *bounds =
        std::get_if<parser::LoopControl::Bounds>(&loopControl->u);
    if (!bounds)
      return false;

    // A REAL control variable does not lower to fir.do_loop, whose induction
    // variable must be a signless integer or index, so such a loop is lowered
    // as unstructured whatever its body looks like.
    const semantics::Symbol *ctrlVar = bounds->Name().thing.symbol;
    if (!ctrlVar)
      return false;

    const semantics::DeclTypeSpec *ctrlType = ctrlVar->GetType();
    if (!ctrlType || ctrlType->category() != semantics::DeclTypeSpec::Numeric ||
        ctrlType->numericTypeSpec().category() != common::TypeCategory::Integer)
      return false;
  }

  const Fortran::lower::pft::Evaluation *endDoStmt =
      &loop.evaluationList->back();

  auto isInfiniteDo = [](const parser::DoConstruct *d) {
    return d && !d->GetLoopControl().has_value();
  };

  auto targetEscapes = [&](const Fortran::lower::pft::Evaluation *target) {
    return target != endDoStmt && !isInLoopBody(target, loop);
  };

  std::function<bool(const Fortran::lower::pft::Evaluation &)> check =
      [&](const Fortran::lower::pft::Evaluation &e) -> bool {
    // A body that cannot run to completion must stay unstructured. Its
    // structured form puts the body in an scf.execute_region carrying no
    // memory effects, and DCE deletes such a region outright -- discarding the
    // non-termination and letting execution fall past the loop. Branches
    // survive that, being terminators, so leave the loop unstructured.
    //
    // An infinite DO says so in its own syntax; a GO TO cycle has to be
    // followed to be recognized.
    if (e.isA<parser::ReturnStmt>() ||
        isInfiniteDo(e.getIf<parser::DoConstruct>()) ||
        startsBranchCycle(e, loop))
      return false;

    // Condition 1: nothing leaves the body, CYCLE excepted.
    if (e.controlSuccessor && targetEscapes(e.controlSuccessor))
      return false;

    for (const Fortran::lower::pft::Evaluation *extra :
         e.extraControlSuccessors)
      if (targetEscapes(extra))
        return false;

    // Condition 2: nothing enters the body from outside it. This is the
    // lookup the incoming-branch map exists for.
    auto it = unit.incomingBranches.find(&e);
    if (it != unit.incomingBranches.end())
      for (const Fortran::lower::pft::Evaluation *src : it->second)
        if (!isInLoopBody(src, loop))
          return false;

    if (e.evaluationList)
      for (const Fortran::lower::pft::Evaluation &nested : *e.evaluationList)
        if (!check(nested))
          return false;

    return true;
  };

  for (const Fortran::lower::pft::Evaluation &e : loopBodyRange(loop))
    if (!check(e))
      return false;

  // Condition 2 reaches the EndDoStmt too, with a wider notion of "outside". A
  // branch from the body to it is CYCLE-like and lands on the wrap's boundary,
  // which the structured form expresses. A branch from outside the loop is a
  // different matter: the EndDoStmt is emitted as the structured loop's
  // terminator, so no block is created for it and lowering has nothing to
  // branch to.
  if (auto it = unit.incomingBranches.find(&loop.evaluationList->back());
      it != unit.incomingBranches.end())
    for (const Fortran::lower::pft::Evaluation *src : it->second)
      if (!isInLoopBody(src, loop))
        return false;

  return true;
}

/// Return true if \p construct owes its classification entirely to the
/// evaluations it holds, none of which is Unstructured any more.
static bool
holdsNothingUnstructured(const Fortran::lower::pft::Evaluation &construct) {
  if (!construct.evaluationList)
    return false;
  for (const Fortran::lower::pft::Evaluation &nested :
       *construct.evaluationList)
    if (nested.isUnstructured())
      return false;
  return true;
}

/// Reclassify every qualifying loop in \p unit.
///
/// Runs after branch analysis, when the incoming-branch map is complete;
/// during analysis a branch later in the function would not yet be recorded
/// and condition 2 would read a partial map.
///
/// Ordinary ancestors are deliberately left alone. A loop reclassified here
/// lowers to a structured op, and a structured op is legal inside an
/// unstructured parent, so leaving the parent Unstructured is conservative but
/// correct.
///
/// A directive construct is the exception, because it does not merely contain
/// the loop: the directive owns it, and its lowering reads the construct's own
/// classification to decide whether the loop op carries its bounds. Left
/// Unstructured, the construct yields a bounds-free loop that nothing can
/// partition, and the reclassified loop inside it becomes a second, nested
/// one. Weaken such a construct once the loops it holds no longer need it.
static void detectStructuredWithUnstructuredInternals(
    Fortran::lower::pft::FunctionLikeUnit &unit) {
  // Such a loop is lowered with its body in an scf.execute_region: its
  // branching needs more than the one block fir.do_loop's region admits. With
  // the wrap disabled there is nowhere to put that CFG, so leave the loop
  // Unstructured and lower its branches as they are.
  if (!wrapUnstructuredConstructsInExecuteRegion)
    return;

  std::function<void(Fortran::lower::pft::EvaluationList &)> visit =
      [&](Fortran::lower::pft::EvaluationList &list) {
        for (Fortran::lower::pft::Evaluation &e : list) {
          if (e.evaluationList)
            visit(*e.evaluationList);

          if (e.isA<parser::DoConstruct>() &&
              isStructurableWithUnstructuredInternals(e, unit)) {
            // Detection has proven Unstructured unnecessary for this loop.
            e.weakenControlFlow(Fortran::lower::pft::Evaluation::ControlFlow::
                                    StructuredWithUnstructuredInternals);
            continue;
          }

          // Children are visited first, so the loops this construct owns have
          // already been reclassified by the time it is reached.
          if (e.isExecutableDirective() && holdsNothingUnstructured(e))
            e.weakenControlFlow(Fortran::lower::pft::Evaluation::ControlFlow::
                                    StructuredWithUnstructuredInternals);
        }
      };
  visit(unit.evaluationList);
}

bool Fortran::lower::pft::isWrappableConstruct(
    const Fortran::lower::pft::Evaluation &eval,
    const Fortran::semantics::SemanticsContext &semaCtx) {
  if (!wrapUnstructuredConstructsInExecuteRegion)
    return false;

  if (!eval.isUnstructured())
    return false;

  if (!(eval.isA<Fortran::parser::DoConstruct>() ||
        eval.isA<Fortran::parser::IfConstruct>()))
    return false;

  // Wrapping requires self-contained CFG.
  //
  // Note: Loops attached to OpenACC/OpenMP constructs are not wrappable since
  // the directive lowering (e.g. genOpenACCLoopFromDoConstruct) takes over
  // code-gen when a DoConstruct is attached to such a directive. The same
  // applies to a loop directly in an `!$acc kernels` body: it is the loop the
  // directive parallelizes. We might extend wrapping to such unstructured
  // loops later on if needed.
  return !hasUnwrappableInternals(eval) && !hasIncomingBranch(eval) &&
         !isAccLoopBody(eval) && !isAccKernelsBody(eval) &&
         !isOmpLoopBody(eval, semaCtx);
}
