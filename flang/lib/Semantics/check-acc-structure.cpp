//===-- lib/Semantics/check-acc-structure.cpp -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "check-acc-structure.h"
#include "resolve-names-utils.h"
#include "flang/Common/enum-set.h"
#include "flang/Evaluate/tools.h"
#include "flang/Parser/parse-tree.h"
#include "flang/Parser/tools.h"
#include "flang/Semantics/expression.h"
#include "flang/Semantics/symbol.h"
#include "flang/Semantics/tools.h"
#include "flang/Semantics/type.h"
#include "flang/Support/Fortran.h"
#include "llvm/Support/ErrorHandling.h"

#include <optional>

#define CHECK_SIMPLE_CLAUSE(X, Y) \
  void AccStructureChecker::Enter(const parser::AccClause::X &) { \
    CheckAllowed(llvm::acc::Clause::Y); \
  }

#define CHECK_REQ_SCALAR_INT_CONSTANT_CLAUSE(X, Y) \
  void AccStructureChecker::Enter(const parser::AccClause::X &c) { \
    CheckAllowed(llvm::acc::Clause::Y); \
    RequiresConstantPositiveParameter(llvm::acc::Clause::Y, c.v); \
  }

using ReductionOpsSet =
    Fortran::common::EnumSet<Fortran::parser::ReductionOperator::Operator,
        Fortran::parser::ReductionOperator::Operator_enumSize>;

static ReductionOpsSet reductionIntegerSet{
    Fortran::parser::ReductionOperator::Operator::Plus,
    Fortran::parser::ReductionOperator::Operator::Minus,
    Fortran::parser::ReductionOperator::Operator::Multiply,
    Fortran::parser::ReductionOperator::Operator::Max,
    Fortran::parser::ReductionOperator::Operator::Min,
    Fortran::parser::ReductionOperator::Operator::Iand,
    Fortran::parser::ReductionOperator::Operator::Ior,
    Fortran::parser::ReductionOperator::Operator::Ieor};

static ReductionOpsSet reductionRealSet{
    Fortran::parser::ReductionOperator::Operator::Plus,
    Fortran::parser::ReductionOperator::Operator::Minus,
    Fortran::parser::ReductionOperator::Operator::Multiply,
    Fortran::parser::ReductionOperator::Operator::Max,
    Fortran::parser::ReductionOperator::Operator::Min};

static ReductionOpsSet reductionComplexSet{
    Fortran::parser::ReductionOperator::Operator::Plus,
    Fortran::parser::ReductionOperator::Operator::Minus,
    Fortran::parser::ReductionOperator::Operator::Multiply};

static ReductionOpsSet reductionLogicalSet{
    Fortran::parser::ReductionOperator::Operator::And,
    Fortran::parser::ReductionOperator::Operator::Or,
    Fortran::parser::ReductionOperator::Operator::Eqv,
    Fortran::parser::ReductionOperator::Operator::Neqv};

namespace Fortran::semantics {

template <>
void IterateOverMembers(
    const AccClauseSet &set, std::function<void(llvm::acc::Clause)> visitor) {
  set.IterateOverMembers(visitor);
}

static constexpr inline AccClauseSet
    computeConstructOnlyAllowedAfterDeviceTypeClauses{
        llvm::acc::Clause::ACCC_async, llvm::acc::Clause::ACCC_wait,
        llvm::acc::Clause::ACCC_num_gangs, llvm::acc::Clause::ACCC_num_workers,
        llvm::acc::Clause::ACCC_vector_length};

static constexpr inline AccClauseSet loopOnlyAllowedAfterDeviceTypeClauses{
    llvm::acc::Clause::ACCC_auto, llvm::acc::Clause::ACCC_collapse,
    llvm::acc::Clause::ACCC_independent, llvm::acc::Clause::ACCC_gang,
    llvm::acc::Clause::ACCC_seq, llvm::acc::Clause::ACCC_tile,
    llvm::acc::Clause::ACCC_vector, llvm::acc::Clause::ACCC_worker};

static constexpr inline AccClauseSet updateOnlyAllowedAfterDeviceTypeClauses{
    llvm::acc::Clause::ACCC_async, llvm::acc::Clause::ACCC_wait};

static constexpr inline AccClauseSet routineOnlyAllowedAfterDeviceTypeClauses{
    llvm::acc::Clause::ACCC_bind, llvm::acc::Clause::ACCC_gang,
    llvm::acc::Clause::ACCC_vector, llvm::acc::Clause::ACCC_worker,
    llvm::acc::Clause::ACCC_seq};

static constexpr inline AccClauseSet routineMutuallyExclusiveClauses{
    llvm::acc::Clause::ACCC_gang, llvm::acc::Clause::ACCC_worker,
    llvm::acc::Clause::ACCC_vector, llvm::acc::Clause::ACCC_seq};

bool AccStructureChecker::CheckAllowedModifier(llvm::acc::Clause clause) {
  if (GetContext().directive == llvm::acc::ACCD_enter_data ||
      GetContext().directive == llvm::acc::ACCD_exit_data) {
    context_.Say(GetContext().clauseSource,
        "Modifier is not allowed for the %s clause "
        "on the %s directive"_err_en_US,
        parser::ToUpperCaseLetters(getClauseName(clause).str()),
        ContextDirectiveAsFortran());
    return true;
  }
  return false;
}

bool AccStructureChecker::IsComputeConstruct(
    llvm::acc::Directive directive) const {
  return directive == llvm::acc::ACCD_parallel ||
      directive == llvm::acc::ACCD_parallel_loop ||
      directive == llvm::acc::ACCD_serial ||
      directive == llvm::acc::ACCD_serial_loop ||
      directive == llvm::acc::ACCD_kernels ||
      directive == llvm::acc::ACCD_kernels_loop;
}

bool AccStructureChecker::IsLoopConstruct(
    llvm::acc::Directive directive) const {
  return directive == llvm::acc::Directive::ACCD_loop ||
      directive == llvm::acc::ACCD_parallel_loop ||
      directive == llvm::acc::ACCD_serial_loop ||
      directive == llvm::acc::ACCD_kernels_loop;
}

std::optional<llvm::acc::Directive>
AccStructureChecker::getParentComputeConstruct() const {
  // Check all nested context skipping the first one.
  for (std::size_t i = dirContext_.size() - 1; i > 0; --i)
    if (IsComputeConstruct(dirContext_[i - 1].directive))
      return dirContext_[i - 1].directive;
  return std::nullopt;
}

bool AccStructureChecker::IsInsideComputeConstruct() const {
  return getParentComputeConstruct().has_value();
}

void AccStructureChecker::CheckNotInComputeConstruct() {
  if (IsInsideComputeConstruct()) {
    context_.Say(GetContext().directiveSource,
        "Directive %s may not be called within a compute region"_err_en_US,
        ContextDirectiveAsFortran());
  }
}

bool AccStructureChecker::IsInsideKernelsConstruct() const {
  if (auto directive = getParentComputeConstruct())
    if (*directive == llvm::acc::ACCD_kernels ||
        *directive == llvm::acc::ACCD_kernels_loop)
      return true;
  return false;
}

void AccStructureChecker::Enter(const parser::AccClause &x) {
  SetContextClause(x);
}

// A static or unroll argument of a vector clause, or an unroll argument of a
// seq clause.
static bool AccClauseHasScheduleModifier(const parser::AccClause &clause) {
  if (const auto *seqClause{std::get_if<parser::AccClause::Seq>(&clause.u)}) {
    return seqClause->v.has_value();
  }
  const auto *vectorClause{std::get_if<parser::AccClause::Vector>(&clause.u)};
  if (!vectorClause || !vectorClause->v) {
    return false;
  }
  return llvm::any_of(vectorClause->v->v, [](const parser::AccVectorArg &arg) {
    return !std::holds_alternative<parser::AccVectorArg::Length>(arg.u);
  });
}

void AccStructureChecker::Leave(const parser::AccClauseList &list) {
  CheckLoopLevelClauseKernelsConflicts();
  WarnIfLoopClausesExceedRoutine(list);
  // A tile clause may not appear with a vector static or unroll argument, or
  // with a seq unroll argument.
  bool hasTile{false}, hasModifier{false};
  for (const parser::AccClause &clause : list.v) {
    hasTile |= std::holds_alternative<parser::AccClause::Tile>(clause.u);
    hasModifier |= AccClauseHasScheduleModifier(clause);
  }
  if (hasTile && hasModifier) {
    context_.Say(GetContext().directiveSource,
        "TILE clause may not appear with a STATIC or UNROLL argument on the %s directive"_err_en_US,
        ContextDirectiveAsFortran());
  }
}

void AccStructureChecker::Enter(const parser::OpenACCBlockConstruct &x) {
  const auto &beginBlockDir{std::get<parser::AccBeginBlockDirective>(x.t)};
  const auto &endBlockDir{std::get<parser::AccEndBlockDirective>(x.t)};
  const auto &beginAccBlockDir{
      std::get<parser::AccBlockDirective>(beginBlockDir.t)};

  CheckMatching(beginAccBlockDir, endBlockDir.v);
  PushContextAndClauseSets(beginAccBlockDir.source, beginAccBlockDir.v);
}

void AccStructureChecker::Leave(const parser::OpenACCBlockConstruct &x) {
  const auto &beginBlockDir{std::get<parser::AccBeginBlockDirective>(x.t)};
  const auto &blockDir{std::get<parser::AccBlockDirective>(beginBlockDir.t)};
  const parser::Block &block{std::get<parser::Block>(x.t)};
  switch (blockDir.v) {
  case llvm::acc::Directive::ACCD_kernels:
  case llvm::acc::Directive::ACCD_parallel:
  case llvm::acc::Directive::ACCD_serial:
    // Restriction - line 1004-1005
    CheckOnlyAllowedAfter(llvm::acc::Clause::ACCC_device_type,
        computeConstructOnlyAllowedAfterDeviceTypeClauses);
    // Restriction - line 1001
    CheckNoBranching(block, GetContext().directive, blockDir.source);
    break;
  case llvm::acc::Directive::ACCD_data:
    // Restriction - 2.6.5 pt 1
    // Only a warning is emitted here for portability reason.
    CheckRequireAtLeastOneOf(/*warnInsteadOfError=*/true);
    // Restriction is not formally in the specification but all compilers emit
    // an error and it is likely to be omitted from the spec.
    CheckNoBranching(block, GetContext().directive, blockDir.source);
    break;
  case llvm::acc::Directive::ACCD_host_data:
    // Restriction - line 1746
    CheckRequireAtLeastOneOf();
    break;
  default:
    break;
  }
  dirContext_.pop_back();
}

void AccStructureChecker::Enter(
    const parser::OpenACCStandaloneDeclarativeConstruct &x) {
  const auto &declarativeDir{std::get<parser::AccDeclarativeDirective>(x.t)};
  PushContextAndClauseSets(declarativeDir.source, declarativeDir.v);
}

void AccStructureChecker::Leave(
    const parser::OpenACCStandaloneDeclarativeConstruct &x) {
  // Restriction - line 2409
  CheckAtLeastOneClause();

  // Restriction - line 2417-2418 - In a Fortran module declaration section,
  // only create, copyin, device_resident, and link clauses are allowed.
  const auto &declarativeDir{std::get<parser::AccDeclarativeDirective>(x.t)};
  const auto &scope{context_.FindScope(declarativeDir.source)};
  const Scope &containingScope{GetProgramUnitContaining(scope)};
  if (containingScope.kind() == Scope::Kind::Module) {
    for (auto cl : GetContext().actualClauses) {
      if (cl != llvm::acc::Clause::ACCC_create &&
          cl != llvm::acc::Clause::ACCC_copyin &&
          cl != llvm::acc::Clause::ACCC_device_resident &&
          cl != llvm::acc::Clause::ACCC_link) {
        context_.Say(GetContext().directiveSource,
            "%s clause is not allowed on the %s directive in module "
            "declaration "
            "section"_err_en_US,
            parser::ToUpperCaseLetters(
                llvm::acc::getOpenACCClauseName(cl).str()),
            ContextDirectiveAsFortran());
      }
    }
  }
  dirContext_.pop_back();
}

void AccStructureChecker::Enter(const parser::OpenACCCombinedConstruct &x) {
  const auto &beginCombinedDir{
      std::get<parser::AccBeginCombinedDirective>(x.t)};
  const auto &combinedDir{
      std::get<parser::AccCombinedDirective>(beginCombinedDir.t)};

  // check matching, End directive is optional
  if (const auto &endCombinedDir{
          std::get<std::optional<parser::AccEndCombinedDirective>>(x.t)}) {
    CheckMatching<parser::AccCombinedDirective>(combinedDir, endCombinedDir->v);
  }

  PushContextAndClauseSets(combinedDir.source, combinedDir.v);
}

void AccStructureChecker::Leave(const parser::OpenACCCombinedConstruct &x) {
  const auto &beginBlockDir{std::get<parser::AccBeginCombinedDirective>(x.t)};
  const auto &combinedDir{
      std::get<parser::AccCombinedDirective>(beginBlockDir.t)};
  auto &doCons{std::get<std::optional<parser::DoConstruct>>(x.t)};
  switch (combinedDir.v) {
  case llvm::acc::Directive::ACCD_kernels_loop:
  case llvm::acc::Directive::ACCD_parallel_loop:
  case llvm::acc::Directive::ACCD_serial_loop:
    // Restriction - line 1004-1005
    CheckOnlyAllowedAfter(llvm::acc::Clause::ACCC_device_type,
        computeConstructOnlyAllowedAfterDeviceTypeClauses |
            loopOnlyAllowedAfterDeviceTypeClauses);
    if (doCons) {
      const parser::Block &block{std::get<parser::Block>(doCons->t)};
      CheckNoBranching(block, GetContext().directive, beginBlockDir.source);
    }
    break;
  default:
    break;
  }
  dirContext_.pop_back();
}

static std::optional<std::int64_t> getGangDimensionSize(
    SemanticsContext &context, const parser::AccClause::Gang &gangClause) {
  if (gangClause.v) {
    for (const parser::AccGangArg &gangArg : gangClause.v->v) {
      if (const auto *dim{
              std::get_if<Fortran::parser::AccGangArg::Dim>(&gangArg.u)}) {
        if (const auto value{EvaluateInt64(context, dim->v)}) {
          return *value;
        }
      }
    }
  }
  return std::nullopt;
}

template <typename ClauseMap>
static std::optional<std::int64_t> getGangDimensionSize(
    SemanticsContext &context, const ClauseMap &clauseInfo) {
  for (const auto &[_, clause] : clauseInfo) {
    if (const auto *gangClause{
            std::get_if<parser::AccClause::Gang>(&clause->u)}) {
      if (auto dim{getGangDimensionSize(context, *gangClause)}) {
        return dim;
      }
    }
  }
  return std::nullopt;
}

void AccStructureChecker::CheckLoopLevelClauseValue(
    llvm::StringRef clauseName) {
  if (GetContext().directive == llvm::acc::ACCD_kernels_loop ||
      IsInsideKernelsConstruct())
    return;

  if (GetContext().directive == llvm::acc::ACCD_routine ||
      HasOpenACCRoutineDirective(
          &context_.FindScope(GetContext().clauseSource))) {
    context_.Say(GetContext().clauseSource,
        "'%s(value)' not allowed in subprogram compiled with ROUTINE directive"_err_en_US,
        clauseName);
    return;
  }

  llvm::acc::Directive dir{GetContext().directive};
  if (dir == llvm::acc::ACCD_loop) {
    if (std::optional<llvm::acc::Directive> parent{
            getParentComputeConstruct()}) {
      if (*parent == llvm::acc::ACCD_parallel)
        dir = llvm::acc::ACCD_parallel_loop;
      else if (*parent == llvm::acc::ACCD_serial)
        dir = llvm::acc::ACCD_serial_loop;
    }
  }
  context_.Say(GetContext().clauseSource,
      "'%s(value)' not allowed in %s directive"_err_en_US, clauseName,
      parser::ToUpperCaseLetters(getDirectiveName(dir).str()));
}

static bool AccClauseHasVectorValue(const parser::AccClause &clause) {
  const auto *vectorClause{std::get_if<parser::AccClause::Vector>(&clause.u)};
  if (!vectorClause || !vectorClause->v) {
    return false;
  }
  return llvm::any_of(vectorClause->v->v, [](const parser::AccVectorArg &arg) {
    return std::holds_alternative<parser::AccVectorArg::Length>(arg.u);
  });
}

static bool AccClauseHasWorkerValue(const parser::AccClause &clause) {
  const auto *workerClause{std::get_if<parser::AccClause::Worker>(&clause.u)};
  return workerClause && workerClause->v.has_value();
}

static bool AccClauseHasGangNum(const parser::AccClause &clause) {
  const auto *gangClause{std::get_if<parser::AccClause::Gang>(&clause.u)};
  if (!gangClause || !gangClause->v)
    return false;
  for (const parser::AccGangArg &gangArg : gangClause->v->v)
    if (std::get_if<parser::AccGangArg::Num>(&gangArg.u))
      return true;
  return false;
}

void AccStructureChecker::CheckLoopLevelClauseKernelsConflicts() {
  if (dirContext_.empty())
    return;
  if (GetContext().directive != llvm::acc::ACCD_kernels_loop &&
      !IsInsideKernelsConstruct())
    return;

  auto hasKernelsSizeClause{[&](llvm::acc::Clause sizeClause) {
    for (DirectiveContext &ctx : dirContext_) {
      if ((ctx.directive == llvm::acc::ACCD_kernels ||
              ctx.directive == llvm::acc::ACCD_kernels_loop) &&
          FindClause(ctx, sizeClause))
        return true;
    }
    return false;
  }};

  llvm::acc::Directive kernelsDir{
      GetContext().directive == llvm::acc::ACCD_kernels_loop
          ? llvm::acc::ACCD_kernels_loop
          : llvm::acc::ACCD_kernels};
  std::string dirName{
      parser::ToUpperCaseLetters(getDirectiveName(kernelsDir).str())};

  auto emitConflicts{[&](llvm::acc::Clause loopClause,
                         llvm::acc::Clause sizeClause,
                         bool (*isValued)(const parser::AccClause &)) {
    if (!hasKernelsSizeClause(sizeClause))
      return;
    for (const auto &entry : FindClauses(loopClause)) {
      const parser::AccClause *clause{entry.second};
      if (clause && isValued(*clause)) {
        context_.Say(clause->source,
            "'%s(value)' not allowed in %s region that has a %s clause"_err_en_US,
            parser::ToUpperCaseLetters(getClauseName(loopClause).str()),
            dirName,
            parser::ToUpperCaseLetters(getClauseName(sizeClause).str()));
      }
    }
  }};

  emitConflicts(llvm::acc::Clause::ACCC_vector,
      llvm::acc::Clause::ACCC_vector_length, AccClauseHasVectorValue);
  emitConflicts(llvm::acc::Clause::ACCC_worker,
      llvm::acc::Clause::ACCC_num_workers, AccClauseHasWorkerValue);
  emitConflicts(llvm::acc::Clause::ACCC_gang, llvm::acc::Clause::ACCC_num_gangs,
      AccClauseHasGangNum);
}

void AccStructureChecker::CheckNotInSameOrSubLevelLoopConstruct() {
  for (std::size_t i = dirContext_.size() - 1; i > 0; --i) {
    auto &parent{dirContext_[i - 1]};
    if (IsLoopConstruct(parent.directive)) {
      for (auto parentClause : parent.actualClauses) {
        for (auto cl : GetContext().actualClauses) {
          bool invalid{false};
          if (parentClause == llvm::acc::Clause::ACCC_gang &&
              cl == llvm::acc::Clause::ACCC_gang) {
            if (IsInsideKernelsConstruct()) {
              context_.Say(GetContext().clauseSource,
                  "Nested GANG loops are not allowed in the region of a KERNELS construct"_err_en_US);
            } else {
              auto parentDim =
                  getGangDimensionSize(context_, parent.clauseInfo);
              auto currentDim =
                  getGangDimensionSize(context_, GetContext().clauseInfo);
              std::int64_t parentDimNum = 1, currentDimNum = 1;
              if (parentDim)
                parentDimNum = *parentDim;
              if (currentDim)
                currentDimNum = *currentDim;
              if (parentDimNum <= currentDimNum) {
                std::string parentDimStr, currentDimStr;
                if (parentDim)
                  parentDimStr = "(dim:" + std::to_string(parentDimNum) + ")";
                if (currentDim)
                  currentDimStr = "(dim:" + std::to_string(currentDimNum) + ")";
                context_.Say(GetContext().clauseSource,
                    "%s%s clause is not allowed in the region of a loop with the %s%s clause"_err_en_US,
                    parser::ToUpperCaseLetters(
                        llvm::acc::getOpenACCClauseName(cl).str()),
                    currentDimStr,
                    parser::ToUpperCaseLetters(
                        llvm::acc::getOpenACCClauseName(parentClause).str()),
                    parentDimStr);
                continue;
              }
            }
          } else if (parentClause == llvm::acc::Clause::ACCC_worker &&
              (cl == llvm::acc::Clause::ACCC_gang ||
                  cl == llvm::acc::Clause::ACCC_worker)) {
            invalid = true;
          } else if (parentClause == llvm::acc::Clause::ACCC_vector &&
              (cl == llvm::acc::Clause::ACCC_gang ||
                  cl == llvm::acc::Clause::ACCC_worker ||
                  cl == llvm::acc::Clause::ACCC_vector)) {
            invalid = true;
          }
          if (invalid)
            context_.Say(GetContext().clauseSource,
                "%s clause is not allowed in the region of a loop with the %s clause"_err_en_US,
                parser::ToUpperCaseLetters(
                    llvm::acc::getOpenACCClauseName(cl).str()),
                parser::ToUpperCaseLetters(
                    llvm::acc::getOpenACCClauseName(parentClause).str()));
        }
      }
    }
    if (IsComputeConstruct(parent.directive))
      break;
  }
}

struct RoutineParallelism {
  bool isGang{false};
  bool isWorker{false};
  bool isVector{false};
  bool isSeq{false};
  // Set only for a gang routine. An omitted dim is dimension 1.
  unsigned gangDim{0};
  std::string name;
  Fortran::common::OpenACCDeviceType deviceType{
      Fortran::common::OpenACCDeviceType::None};
};

static const std::vector<OpenACCRoutineInfo> *getRoutineInfos(
    const Symbol &sym) {
  if (const auto *subp{sym.detailsIf<SubprogramDetails>()}) {
    return &subp->openACCRoutineInfos();
  }
  if (const auto *proc{sym.detailsIf<ProcEntityDetails>()}) {
    return &proc->openACCRoutineInfos();
  }
  return nullptr;
}

static RoutineParallelism parallelismFromDeviceInfo(
    const OpenACCRoutineDeviceTypeInfo &info) {
  RoutineParallelism result;
  result.deviceType = info.dType();
  if (info.isGang()) {
    result.isGang = true;
    if (unsigned gangDim{info.gangDim()}) {
      result.gangDim = gangDim;
      result.name = "GANG(" + std::to_string(gangDim) + ")";
    } else {
      result.gangDim = 1;
      result.name = "GANG";
    }
  } else if (info.isWorker()) {
    result.isWorker = true;
    result.name = "WORKER";
  } else if (info.isVector()) {
    result.isVector = true;
    result.name = "VECTOR";
  } else if (info.isSeq()) {
    result.isSeq = true;
    result.name = "SEQ";
  }
  return result;
}

// Default clauses only. A later routine directive replaces an earlier one.
static RoutineParallelism routineParallelismFromInfos(
    const std::vector<OpenACCRoutineInfo> &infos) {
  RoutineParallelism result;
  for (const OpenACCRoutineInfo &ri : infos) {
    RoutineParallelism next{parallelismFromDeviceInfo(ri)};
    if (!next.name.empty()) {
      result = std::move(next);
    }
  }
  return result;
}

// The default level plus every device-specific level.
static void collectRoutineParallelism(
    const std::vector<OpenACCRoutineInfo> &infos,
    std::vector<RoutineParallelism> &levels) {
  for (const OpenACCRoutineInfo &ri : infos) {
    RoutineParallelism base{parallelismFromDeviceInfo(ri)};
    if (!base.name.empty()) {
      levels.push_back(std::move(base));
    }
    for (const OpenACCRoutineDeviceTypeInfo &dinfo : ri.deviceTypeInfos()) {
      RoutineParallelism specific{parallelismFromDeviceInfo(dinfo)};
      if (!specific.name.empty()) {
        levels.push_back(std::move(specific));
      }
    }
  }
}

static void collectEnclosingRoutineParallelism(SemanticsContext &context,
    const parser::CharBlock &source, std::vector<RoutineParallelism> &levels) {
  const Scope &progUnit{GetProgramUnitContaining(context.FindScope(source))};
  const Symbol *symbol{progUnit.symbol()};
  if (!symbol) {
    return;
  }
  const std::vector<OpenACCRoutineInfo> *infos{getRoutineInfos(*symbol)};
  if (!infos || infos->empty()) {
    return;
  }
  collectRoutineParallelism(*infos, levels);
}

static const RoutineParallelism *findRoutineParallelism(
    const std::vector<RoutineParallelism> &levels,
    Fortran::common::OpenACCDeviceType deviceType) {
  const RoutineParallelism *defaultLevel{nullptr};
  const RoutineParallelism *starLevel{nullptr};
  const RoutineParallelism *specificLevel{nullptr};
  for (const RoutineParallelism &level : levels) {
    if (level.deviceType == Fortran::common::OpenACCDeviceType::None) {
      defaultLevel = &level;
    } else if (level.deviceType == Fortran::common::OpenACCDeviceType::Star) {
      starLevel = &level;
    } else if (level.deviceType == deviceType) {
      specificLevel = &level;
    }
  }
  // device_type(*) is the routine level for devices that are not named.
  // A named device type is more specific and replaces it.
  if (deviceType == Fortran::common::OpenACCDeviceType::Star) {
    return starLevel ? starLevel : defaultLevel;
  }
  if (specificLevel) {
    return specificLevel;
  }
  if (starLevel) {
    return starLevel;
  }
  return defaultLevel;
}

// True when `clause` is above `routine` in the OpenACC parallelism order.
static bool clauseExceedsRoutine(llvm::acc::Clause clause,
    std::optional<std::int64_t> gangDim, const RoutineParallelism &routine) {
  const bool isGangClause{clause == llvm::acc::Clause::ACCC_gang};
  const bool isWorkerClause{clause == llvm::acc::Clause::ACCC_worker};
  if (routine.isSeq) {
    return true;
  }
  if (routine.isVector) {
    return isGangClause || isWorkerClause;
  }
  if (routine.isWorker) {
    return isGangClause;
  }
  if (routine.isGang && isGangClause) {
    const std::int64_t loopDim{gangDim.value_or(1)};
    return loopDim > static_cast<std::int64_t>(routine.gangDim);
  }
  return false;
}

void AccStructureChecker::CheckRoutineCallInLoop(const Symbol &symbol) {
  if (dirContext_.empty()) {
    return;
  }
  const Symbol &ult{symbol.GetUltimate()};
  const std::vector<OpenACCRoutineInfo> *infos{getRoutineInfos(ult)};
  // For a call made through a procedure pointer or binding whose routine level
  // is declared on its interface rather than on the pointer itself, follow the
  // interface to pick up the routine information.
  if (!infos || infos->empty()) {
    if (const Symbol *subpSym{FindSubprogram(ult)}) {
      infos = getRoutineInfos(*subpSym);
    }
  }
  if (!infos || infos->empty()) {
    return;
  }
  const RoutineParallelism routine{routineParallelismFromInfos(*infos)};
  const std::string &routineParDim{routine.name};
  const unsigned routineGangDim{routine.gangDim};

  DirectiveContext &inner{dirContext_.back()};
  for (llvm::acc::Clause cl : inner.actualClauses) {
    if (cl == llvm::acc::Clause::ACCC_vector) {
      if (!routineParDim.empty() && routineParDim != "SEQ") {
        context_.Say(GetContext().clauseSource,
            "Calling %s routine inside VECTOR loop is not allowed"_err_en_US,
            routineParDim);
      }
    }
    if (cl == llvm::acc::Clause::ACCC_worker) {
      if (!routineParDim.empty() &&
          (routineParDim != "SEQ" && routineParDim != "VECTOR")) {
        context_.Say(GetContext().clauseSource,
            "Calling %s routine inside WORKER loop is not allowed"_err_en_US,
            routineParDim);
      }
    }
    if (cl == llvm::acc::Clause::ACCC_gang) {
      const std::optional<std::int64_t> loopGangDim{
          getGangDimensionSize(context_, inner.clauseInfo)};
      const std::int64_t loopDimNum{loopGangDim.value_or(1)};
      if (routineGangDim && routineGangDim >= loopDimNum) {
        if (loopGangDim) {
          context_.Say(GetContext().clauseSource,
              "Calling %s routine inside GANG(%s) loop is not allowed"_err_en_US,
              routineParDim, std::to_string(*loopGangDim));
        } else {
          context_.Say(GetContext().clauseSource,
              "Calling %s routine inside GANG loop is not allowed"_err_en_US,
              routineParDim);
        }
      }
    }
  }
}

void AccStructureChecker::Enter(const parser::CallStmt &call) {
  if (!call.typedCall) {
    return;
  }
  const Symbol *sym{call.typedCall->proc().GetSymbol()};
  if (!sym) {
    return;
  }
  CheckRoutineCallInLoop(*sym);
}

void AccStructureChecker::Enter(const parser::FunctionReference &ref) {
  auto &proc{std::get<parser::ProcedureDesignator>(ref.v.t)};
  const Symbol *sym{common::visit(
      common::visitors{
          [](const parser::Name &x) { return x.symbol; },
          [](const parser::ProcComponentRef &x) {
            return parser::UnwrapRef<parser::StructureComponent>(x.v)
                .Component()
                .symbol;
          },
      },
      proc.u)};
  if (!sym) {
    return;
  }
  CheckRoutineCallInLoop(*sym);
}

void AccStructureChecker::Enter(const parser::OpenACCLoopConstruct &x) {
  const auto &beginDir{std::get<parser::AccBeginLoopDirective>(x.t)};
  const auto &loopDir{std::get<parser::AccLoopDirective>(beginDir.t)};
  PushContextAndClauseSets(loopDir.source, loopDir.v);
}

void AccStructureChecker::Leave(const parser::OpenACCLoopConstruct &x) {
  const auto &beginDir{std::get<parser::AccBeginLoopDirective>(x.t)};
  const auto &loopDir{std::get<parser::AccLoopDirective>(beginDir.t)};
  if (loopDir.v == llvm::acc::Directive::ACCD_loop) {
    // Restriction - line 1818-1819
    CheckOnlyAllowedAfter(llvm::acc::Clause::ACCC_device_type,
        loopOnlyAllowedAfterDeviceTypeClauses);
    // Restriction - line 1834
    CheckNotAllowedIfClause(llvm::acc::Clause::ACCC_seq,
        {llvm::acc::Clause::ACCC_gang, llvm::acc::Clause::ACCC_vector,
            llvm::acc::Clause::ACCC_worker});
    // Restriction - 2.9.2, 2.9.3, 2.9.4
    CheckNotInSameOrSubLevelLoopConstruct();
  }
  dirContext_.pop_back();
}

void AccStructureChecker::Enter(const parser::OpenACCStandaloneConstruct &x) {
  const auto &standaloneDir{std::get<parser::AccStandaloneDirective>(x.t)};
  PushContextAndClauseSets(standaloneDir.source, standaloneDir.v);
}

void AccStructureChecker::Leave(const parser::OpenACCStandaloneConstruct &x) {
  const auto &standaloneDir{std::get<parser::AccStandaloneDirective>(x.t)};
  switch (standaloneDir.v) {
  case llvm::acc::Directive::ACCD_enter_data:
  case llvm::acc::Directive::ACCD_exit_data:
    // Restriction - line 1310-1311 (ENTER DATA)
    // Restriction - line 1312-1313 (EXIT DATA)
    CheckRequireAtLeastOneOf();
    break;
  case llvm::acc::Directive::ACCD_set:
    // Restriction - line 2610
    CheckRequireAtLeastOneOf();
    // Restriction - line 2602
    CheckNotInComputeConstruct();
    break;
  case llvm::acc::Directive::ACCD_update:
    // Restriction - line 2636
    CheckRequireAtLeastOneOf();
    // Restriction - line 2669
    CheckOnlyAllowedAfter(llvm::acc::Clause::ACCC_device_type,
        updateOnlyAllowedAfterDeviceTypeClauses);
    // An update directive may not appear within a compute construct.
    CheckNotInComputeConstruct();
    break;
  case llvm::acc::Directive::ACCD_init:
  case llvm::acc::Directive::ACCD_shutdown:
    // Restriction - line 2525 (INIT)
    // Restriction - line 2561 (SHUTDOWN)
    CheckNotInComputeConstruct();
    break;
  default:
    break;
  }
  dirContext_.pop_back();
}

void AccStructureChecker::Enter(const parser::OpenACCRoutineConstruct &x) {
  PushContextAndClauseSets(x.source, llvm::acc::Directive::ACCD_routine);
  const auto &names{std::get<std::list<parser::Name>>(x.t)};
  if (names.empty()) {
    const auto &verbatim{std::get<parser::Verbatim>(x.t)};
    const auto &scope{context_.FindScope(verbatim.source)};
    const Scope &containingScope{GetProgramUnitContaining(scope)};
    if (containingScope.kind() == Scope::Kind::Module) {
      context_.Say(GetContext().directiveSource,
          "ROUTINE directive without name must appear within the specification "
          "part of a subroutine or function definition, or within an interface "
          "body for a subroutine or function in an interface block"_err_en_US);
    }
  }
}
void AccStructureChecker::Leave(const parser::OpenACCRoutineConstruct &) {
  // Restriction - line 2790
  CheckRequireAtLeastOneOf();
  // Restriction - line 2788-2789
  CheckOnlyAllowedAfter(llvm::acc::Clause::ACCC_device_type,
      routineOnlyAllowedAfterDeviceTypeClauses);
  dirContext_.pop_back();
}

void AccStructureChecker::Enter(const parser::OpenACCWaitConstruct &x) {
  const auto &verbatim{std::get<parser::Verbatim>(x.t)};
  PushContextAndClauseSets(verbatim.source, llvm::acc::Directive::ACCD_wait);
}
void AccStructureChecker::Leave(const parser::OpenACCWaitConstruct &x) {
  dirContext_.pop_back();
}

void AccStructureChecker::Enter(const parser::OpenACCAtomicConstruct &x) {
  PushContextAndClauseSets(x.source, llvm::acc::Directive::ACCD_atomic);
}
void AccStructureChecker::Leave(const parser::OpenACCAtomicConstruct &x) {
  dirContext_.pop_back();
}

void AccStructureChecker::CheckAtomicStmt(
    const parser::AssignmentStmt &assign, const std::string &construct) {
  const auto &var{std::get<parser::Variable>(assign.t)};
  const auto &expr{std::get<parser::Expr>(assign.t)};
  const auto *rhs{GetExpr(context_, expr)};
  const auto *lhs{GetExpr(context_, var)};

  const auto isIntrinsicType{
      [](const std::optional<evaluate::DynamicType> &type) {
        if (!type) {
          return true; // Unknown type: nothing to diagnose.
        }
        switch (type->category()) {
        case TypeCategory::Integer:
        case TypeCategory::Unsigned:
        case TypeCategory::Real:
        case TypeCategory::Complex:
        case TypeCategory::Logical:
        case TypeCategory::Character:
          return true;
        case TypeCategory::Derived:
          return false;
        }
        llvm_unreachable("unknown TypeCategory");
      }};

  if (lhs) {
    if (lhs->Rank() != 0) {
      context_.Say(var.GetSource(),
          "LHS of atomic %s statement must be scalar"_err_en_US, construct);
    }
    if (!isIntrinsicType(lhs->GetType())) {
      context_.Say(var.GetSource(),
          "LHS of atomic %s statement must be of intrinsic type"_err_en_US,
          construct);
    }
  }
  if (rhs) {
    if (rhs->Rank() != 0) {
      context_.Say(expr.source,
          "RHS of atomic %s statement must be scalar"_err_en_US, construct);
    }
    if (!isIntrinsicType(rhs->GetType())) {
      context_.Say(expr.source,
          "RHS of atomic %s statement must be of intrinsic type"_err_en_US,
          construct);
    }
  }
}

static constexpr evaluate::operation::OperatorSet validAccAtomicUpdateOperators{
    evaluate::operation::Operator::Add, evaluate::operation::Operator::Mul,
    evaluate::operation::Operator::Sub, evaluate::operation::Operator::Div,
    evaluate::operation::Operator::And, evaluate::operation::Operator::Or,
    evaluate::operation::Operator::Eqv, evaluate::operation::Operator::Neqv,
    evaluate::operation::Operator::Max, evaluate::operation::Operator::Min};

static bool IsValidAtomicUpdateOperation(
    const evaluate::operation::Operator &op) {
  return validAccAtomicUpdateOperators.test(op);
}

// Couldn't reproduce this behavior with evaluate::UnwrapConvertedExpr which
// is similar but only works within a single type category.
static SomeExpr GetExprModuloConversion(const SomeExpr &expr) {
  const auto [op, args]{evaluate::GetTopLevelOperation(expr)};
  // Check: if it is a conversion then it must have at least one argument.
  CHECK(((op != evaluate::operation::Operator::Convert &&
             op != evaluate::operation::Operator::Resize) ||
            args.size() >= 1) &&
      "Invalid conversion operation");
  if ((op == evaluate::operation::Operator::Convert ||
          op == evaluate::operation::Operator::Resize) &&
      args.size() >= 1) {
    return args[0];
  }
  return expr;
}

void AccStructureChecker::CheckAtomicUpdateStmt(
    const parser::AssignmentStmt &assign, const SomeExpr &updateVar,
    const SomeExpr *captureVar) {
  CheckAtomicStmt(assign, "update");
  const auto &expr{std::get<parser::Expr>(assign.t)};
  const auto *rhs{GetExpr(context_, expr)};
  if (rhs) {
    const auto [op, args]{
        evaluate::GetTopLevelOperation(GetExprModuloConversion(*rhs))};
    if (!IsValidAtomicUpdateOperation(op)) {
      context_.Say(expr.source,
          "Invalid atomic update operation, can only use: *, +, -, *, /, and, or, eqv, neqv, max, min, iand, ior, ieor"_err_en_US);
    } else {
      bool foundUpdateVar{false};
      for (const auto &arg : args) {
        if (updateVar == GetExprModuloConversion(arg)) {
          if (foundUpdateVar) {
            context_.Say(expr.source,
                "The updated variable, %s, cannot appear more than once in the atomic update operation"_err_en_US,
                updateVar.AsFortran());
          } else {
            foundUpdateVar = true;
          }
        } else if (evaluate::IsVarSubexpressionOf(updateVar, arg)) {
          // TODO: Get the source location of arg and point to the individual
          // argument.
          context_.Say(expr.source,
              "Arguments to the atomic update operation cannot reference the updated variable, %s, as a subexpression"_err_en_US,
              updateVar.AsFortran());
        }
      }
      if (!foundUpdateVar) {
        context_.Say(expr.source,
            "The RHS of this atomic update statement must reference the updated variable: %s"_err_en_US,
            updateVar.AsFortran());
      }
    }
  }
}

void AccStructureChecker::CheckAtomicWriteStmt(
    const parser::AssignmentStmt &assign, const SomeExpr &updateVar,
    const SomeExpr *captureVar) {
  CheckAtomicStmt(assign, "write");
  const auto &expr{std::get<parser::Expr>(assign.t)};
  const auto *rhs{GetExpr(context_, expr)};
  if (rhs) {
    if (evaluate::IsVarSubexpressionOf(updateVar, *rhs)) {
      context_.Say(expr.source,
          "The RHS of this atomic write statement cannot reference the atomic variable: %s"_err_en_US,
          updateVar.AsFortran());
    }
  }
}

void AccStructureChecker::CheckAtomicCaptureStmt(
    const parser::AssignmentStmt &assign, const SomeExpr *updateVar,
    const SomeExpr &captureVar) {
  CheckAtomicStmt(assign, "capture");
}

void AccStructureChecker::Enter(const parser::AccAtomicCapture &capture) {
  const Fortran::parser::AssignmentStmt &stmt1{
      std::get<Fortran::parser::AccAtomicCapture::Stmt1>(capture.t)
          .v.statement};
  const Fortran::parser::AssignmentStmt &stmt2{
      std::get<Fortran::parser::AccAtomicCapture::Stmt2>(capture.t)
          .v.statement};
  const auto &var1{std::get<parser::Variable>(stmt1.t)};
  const auto &var2{std::get<parser::Variable>(stmt2.t)};
  const auto *lhs1{GetExpr(context_, var1)};
  const auto *lhs2{GetExpr(context_, var2)};
  if (!lhs1 || !lhs2) {
    // Not enough information to check.
    return;
  }
  if (*lhs1 == *lhs2) {
    context_.Say(std::get<parser::Verbatim>(capture.t).source,
        "The variables assigned in this atomic capture construct must be distinct"_err_en_US);
    return;
  }
  const auto &expr1{std::get<parser::Expr>(stmt1.t)};
  const auto &expr2{std::get<parser::Expr>(stmt2.t)};
  const auto *rhs1{GetExpr(context_, expr1)};
  const auto *rhs2{GetExpr(context_, expr2)};
  if (!rhs1 || !rhs2) {
    return;
  }
  bool stmt1CapturesLhs2{*lhs2 == GetExprModuloConversion(*rhs1)};
  bool stmt2CapturesLhs1{*lhs1 == GetExprModuloConversion(*rhs2)};
  if (stmt1CapturesLhs2 && !stmt2CapturesLhs1) {
    if (*lhs2 == GetExprModuloConversion(*rhs2)) {
      // a = b; b = b: Doesn't fit the spec.
      context_.Say(std::get<parser::Verbatim>(capture.t).source,
          "The assignments in this atomic capture construct do not update a variable and capture either its initial or final value"_err_en_US);
      // TODO: Add attatchment that a = b seems to be a capture,
      // but b = b is not a valid update or write.
    } else if (evaluate::IsVarSubexpressionOf(*lhs2, *rhs2)) {
      // Take v = x; x = <expr w/ x> as capture; update
      const auto &updateVar{*lhs2};
      const auto &captureVar{*lhs1};
      CheckAtomicCaptureStmt(stmt1, &updateVar, captureVar);
      CheckAtomicUpdateStmt(stmt2, updateVar, &captureVar);
    } else {
      // Take v = x; x = <expr w/o x> as capture; write
      const auto &updateVar{*lhs2};
      const auto &captureVar{*lhs1};
      CheckAtomicCaptureStmt(stmt1, &updateVar, captureVar);
      CheckAtomicWriteStmt(stmt2, updateVar, &captureVar);
    }
  } else if (stmt2CapturesLhs1 && !stmt1CapturesLhs2) {
    if (*lhs1 == GetExprModuloConversion(*rhs1)) {
      // Error a = a; b = a;
      context_.Say(var1.GetSource(),
          "The first assignment in this atomic capture construct doesn't perform a valid update"_err_en_US);
      // Add attatchment that a = a is not considered an update,
      // but b = a seems to be a capture.
    } else {
      // Take x = <expr>; v = x: as update; capture
      const auto &updateVar{*lhs1};
      const auto &captureVar{*lhs2};
      CheckAtomicUpdateStmt(stmt1, updateVar, &captureVar);
      CheckAtomicCaptureStmt(stmt2, &updateVar, captureVar);
    }
  } else if (stmt1CapturesLhs2 && stmt2CapturesLhs1) {
    // x1 = x2; x2 = x1; Doesn't fit the spec.
    context_.Say(std::get<parser::Verbatim>(capture.t).source,
        "The assignments in this atomic capture construct do not update a variable and capture either its initial or final value"_err_en_US);
    // TODO: Add attatchment that both assignments seem to be captures.
  } else { // !stmt1CapturesLhs2 && !stmt2CapturesLhs1
    // a = <expr != b>; b = <expr != a>; Doesn't fit the spec
    context_.Say(std::get<parser::Verbatim>(capture.t).source,
        "The assignments in this atomic capture construct do not update a variable and capture either its initial or final value"_err_en_US);
    // TODO: Add attatchment that neither assignment seems to be a capture.
  }
}

void AccStructureChecker::Enter(const parser::AccAtomicUpdate &x) {
  const auto &assign{
      std::get<parser::Statement<parser::AssignmentStmt>>(x.t).statement};
  const auto &var{std::get<parser::Variable>(assign.t)};
  if (const auto *updateVar{GetExpr(context_, var)}) {
    CheckAtomicUpdateStmt(assign, *updateVar, /*captureVar=*/nullptr);
  }
}

void AccStructureChecker::Enter(const parser::AccAtomicWrite &x) {
  const auto &assign{
      std::get<parser::Statement<parser::AssignmentStmt>>(x.t).statement};
  const auto &var{std::get<parser::Variable>(assign.t)};
  if (const auto *updateVar{GetExpr(context_, var)}) {
    CheckAtomicWriteStmt(assign, *updateVar, /*captureVar=*/nullptr);
  }
}

void AccStructureChecker::Enter(const parser::AccAtomicRead &x) {
  const auto &assign{
      std::get<parser::Statement<parser::AssignmentStmt>>(x.t).statement};
  const auto &var{std::get<parser::Variable>(assign.t)};
  if (const auto *captureVar{GetExpr(context_, var)}) {
    CheckAtomicCaptureStmt(assign, /*updateVar=*/nullptr, *captureVar);
  }
}

void AccStructureChecker::Enter(const parser::OpenACCCacheConstruct &x) {
  const auto &verbatim = std::get<parser::Verbatim>(x.t);
  PushContextAndClauseSets(verbatim.source, llvm::acc::Directive::ACCD_cache);
  SetContextDirectiveSource(verbatim.source);
  // Check cache directive array section constraints
  const auto &objectListWithModifier =
      std::get<parser::AccObjectListWithModifier>(x.t);
  const auto &objectList =
      std::get<parser::AccObjectList>(objectListWithModifier.t);

  for (const auto &accObject : objectList.v) {
    common::visit(
        common::visitors{
            [&](const parser::Designator &designator) {
              if (const auto *dataRef =
                      std::get_if<parser::DataRef>(&designator.u)) {
                if (const auto *arrayElem =
                        std::get_if<common::Indirection<parser::ArrayElement>>(
                            &dataRef->u)) {
                  for (const auto &subscript :
                      arrayElem->value().Subscripts()) {
                    if (const auto *triplet =
                            std::get_if<parser::SubscriptTriplet>(
                                &subscript.u)) {
                      const auto &stride{std::get<2>(triplet->t)};
                      if (stride) {
                        if (auto strideVal{GetIntValue(*stride)}) {
                          if (*strideVal != 1) {
                            context_.Say(designator.source,
                                "The CACHE directive does not support strided array sections"_err_en_US);
                          }
                        }
                      }
                    }
                  }
                }
              }
            },
            [&](const parser::Name &) {
              // Common block names are not expected in cache directive
            }},
        accObject.u);
  }
}
void AccStructureChecker::Leave(const parser::OpenACCCacheConstruct &x) {
  dirContext_.pop_back();
}

void AccStructureChecker::Enter(const parser::OpenACCPrefetchConstruct &x) {
  const auto &verbatim{std::get<parser::Verbatim>(x.t)};
  PushContextAndClauseSets(
      verbatim.source, llvm::acc::Directive::ACCD_prefetch);
  SetContextDirectiveSource(verbatim.source);

  if (!IsInsideComputeConstruct() &&
      !HasOpenACCRoutineDirective(&context_.FindScope(verbatim.source))) {
    context_.Say(verbatim.source,
        "PREFETCH directive must appear within a compute construct or an accelerator routine"_err_en_US);
  }

  for (const auto &accObject : std::get<parser::AccObjectList>(x.t).v) {
    common::visit(
        common::visitors{
            [&](const parser::Designator &designator) {
              CheckPrefetchObject(designator);
            },
            [&](const parser::Name &name) {
              context_.Say(name.source,
                  "Common block name '/%s/' is not allowed in PREFETCH directive"_err_en_US,
                  name.ToString());
            },
        },
        accObject.u);
  }
}

void AccStructureChecker::Leave(const parser::OpenACCPrefetchConstruct &) {
  dirContext_.pop_back();
}

void AccStructureChecker::CheckPrefetchObject(
    const parser::Designator &designator) {
  // Object list designators are not otherwise analyzed; analyze them here so
  // that malformed references are diagnosed.
  evaluate::ExpressionAnalyzer analyzer{context_};
  MaybeExpr expr{analyzer.Analyze(designator)};
  if (!expr) {
    return;
  }
  std::optional<evaluate::DataRef> dataRef{evaluate::ExtractDataRef(*expr)};
  const evaluate::ArrayRef *arrayRef{
      dataRef ? std::get_if<evaluate::ArrayRef>(&dataRef->u) : nullptr};
  bool isValid{dataRef && (expr->Rank() > 0 || arrayRef)};
  if (isValid && arrayRef) {
    for (const evaluate::Subscript &subscript : arrayRef->subscript()) {
      if (const auto *triplet{std::get_if<evaluate::Triplet>(&subscript.u)}) {
        if (evaluate::ToInt64(triplet->GetStride()) != 1) {
          isValid = false;
        }
      }
    }
  }
  if (!isValid) {
    context_.Say(designator.source,
        "Only whole arrays, array elements, or subarrays are allowed in PREFETCH directive"_err_en_US);
  }
}

// Clause checkers
CHECK_SIMPLE_CLAUSE(Auto, ACCC_auto)
CHECK_SIMPLE_CLAUSE(Attach, ACCC_attach)
CHECK_SIMPLE_CLAUSE(Bind, ACCC_bind)
CHECK_SIMPLE_CLAUSE(Capture, ACCC_capture)
CHECK_SIMPLE_CLAUSE(Default, ACCC_default)
CHECK_SIMPLE_CLAUSE(DefaultAsync, ACCC_default_async)
CHECK_SIMPLE_CLAUSE(Delete, ACCC_delete)
CHECK_SIMPLE_CLAUSE(Detach, ACCC_detach)
CHECK_SIMPLE_CLAUSE(Device, ACCC_device)
CHECK_SIMPLE_CLAUSE(DeviceNum, ACCC_device_num)
CHECK_SIMPLE_CLAUSE(Finalize, ACCC_finalize)
CHECK_SIMPLE_CLAUSE(Firstprivate, ACCC_firstprivate)
CHECK_SIMPLE_CLAUSE(Host, ACCC_host)
CHECK_SIMPLE_CLAUSE(IfPresent, ACCC_if_present)
CHECK_SIMPLE_CLAUSE(Independent, ACCC_independent)
CHECK_SIMPLE_CLAUSE(NoCreate, ACCC_no_create)
CHECK_SIMPLE_CLAUSE(Nohost, ACCC_nohost)
CHECK_SIMPLE_CLAUSE(Private, ACCC_private)
CHECK_SIMPLE_CLAUSE(Read, ACCC_read)
CHECK_SIMPLE_CLAUSE(UseDevice, ACCC_use_device)
CHECK_SIMPLE_CLAUSE(Wait, ACCC_wait)
CHECK_SIMPLE_CLAUSE(Write, ACCC_write)
CHECK_SIMPLE_CLAUSE(Unknown, ACCC_unknown)

void AccStructureChecker::CheckMultipleOccurrenceInDeclare(
    const parser::AccObjectList &list, llvm::acc::Clause clause) {
  if (GetContext().directive != llvm::acc::Directive::ACCD_declare)
    return;
  for (const auto &object : list.v) {
    common::visit(
        common::visitors{
            [&](const parser::Designator &designator) {
              if (const auto *name =
                      parser::GetDesignatorNameIfDataRef(designator)) {
                if (!name->symbol) {
                  // Name resolution has already reported the unresolved name.
                  return;
                }
                if (declareSymbols.contains(&name->symbol->GetUltimate())) {
                  if (declareSymbols[&name->symbol->GetUltimate()] == clause) {
                    context_.Warn(common::UsageWarning::OpenAccUsage,
                        GetContext().clauseSource,
                        "'%s' in the %s clause is already present in the same clause in this module"_warn_en_US,
                        name->symbol->name(),
                        parser::ToUpperCaseLetters(
                            llvm::acc::getOpenACCClauseName(clause).str()));
                  } else {
                    context_.Say(GetContext().clauseSource,
                        "'%s' in the %s clause is already present in another "
                        "%s clause in this module"_err_en_US,
                        name->symbol->name(),
                        parser::ToUpperCaseLetters(
                            llvm::acc::getOpenACCClauseName(clause).str()),
                        parser::ToUpperCaseLetters(
                            llvm::acc::getOpenACCClauseName(
                                declareSymbols[&name->symbol->GetUltimate()])
                                .str()));
                  }
                }
                declareSymbols.insert({&name->symbol->GetUltimate(), clause});
              }
            },
            [&](const parser::Name &name) {
              // TODO: check common block
            }},
        object.u);
  }
}

void AccStructureChecker::CheckMultipleOccurrenceInDeclare(
    const parser::AccObjectListWithModifier &list, llvm::acc::Clause clause) {
  const auto &objectList = std::get<Fortran::parser::AccObjectList>(list.t);
  CheckMultipleOccurrenceInDeclare(objectList, clause);
}

void AccStructureChecker::Enter(const parser::AccClause::Async &c) {
  llvm::acc::Clause crtClause = llvm::acc::Clause::ACCC_async;
  CheckAllowed(crtClause);
  CheckAllowedOncePerGroup(crtClause, llvm::acc::Clause::ACCC_device_type);
}

void AccStructureChecker::Enter(const parser::AccClause::Create &c) {
  CheckAllowed(llvm::acc::Clause::ACCC_create);
  const auto &modifierClause{c.v};
  if (const auto &modifier{
          std::get<std::optional<parser::AccDataModifier>>(modifierClause.t)}) {
    if (modifier->v != parser::AccDataModifier::Modifier::Zero) {
      context_.Say(GetContext().clauseSource,
          "Only the ZERO modifier is allowed for the %s clause "
          "on the %s directive"_err_en_US,
          parser::ToUpperCaseLetters(
              llvm::acc::getOpenACCClauseName(llvm::acc::Clause::ACCC_create)
                  .str()),
          ContextDirectiveAsFortran());
    }
    if (GetContext().directive == llvm::acc::Directive::ACCD_declare) {
      context_.Say(GetContext().clauseSource,
          "The ZERO modifier is not allowed for the %s clause "
          "on the %s directive"_err_en_US,
          parser::ToUpperCaseLetters(
              llvm::acc::getOpenACCClauseName(llvm::acc::Clause::ACCC_create)
                  .str()),
          ContextDirectiveAsFortran());
    }
  }
  CheckMultipleOccurrenceInDeclare(
      modifierClause, llvm::acc::Clause::ACCC_create);
}

void AccStructureChecker::Enter(const parser::AccClause::Copyin &c) {
  CheckAllowed(llvm::acc::Clause::ACCC_copyin);
  const auto &modifierClause{c.v};
  if (const auto &modifier{
          std::get<std::optional<parser::AccDataModifier>>(modifierClause.t)}) {
    if (CheckAllowedModifier(llvm::acc::Clause::ACCC_copyin)) {
      return;
    }
    if (modifier->v != parser::AccDataModifier::Modifier::ReadOnly) {
      context_.Say(GetContext().clauseSource,
          "Only the READONLY modifier is allowed for the %s clause "
          "on the %s directive"_err_en_US,
          parser::ToUpperCaseLetters(
              llvm::acc::getOpenACCClauseName(llvm::acc::Clause::ACCC_copyin)
                  .str()),
          ContextDirectiveAsFortran());
    }
  }
  CheckMultipleOccurrenceInDeclare(
      modifierClause, llvm::acc::Clause::ACCC_copyin);
}

void AccStructureChecker::Enter(const parser::AccClause::Copyout &c) {
  CheckAllowed(llvm::acc::Clause::ACCC_copyout);
  const auto &modifierClause{c.v};
  if (const auto &modifier{
          std::get<std::optional<parser::AccDataModifier>>(modifierClause.t)}) {
    if (CheckAllowedModifier(llvm::acc::Clause::ACCC_copyout)) {
      return;
    }
    if (modifier->v != parser::AccDataModifier::Modifier::Zero) {
      context_.Say(GetContext().clauseSource,
          "Only the ZERO modifier is allowed for the %s clause "
          "on the %s directive"_err_en_US,
          parser::ToUpperCaseLetters(
              llvm::acc::getOpenACCClauseName(llvm::acc::Clause::ACCC_copyout)
                  .str()),
          ContextDirectiveAsFortran());
    }
    if (GetContext().directive == llvm::acc::Directive::ACCD_declare) {
      context_.Say(GetContext().clauseSource,
          "The ZERO modifier is not allowed for the %s clause "
          "on the %s directive"_err_en_US,
          parser::ToUpperCaseLetters(
              llvm::acc::getOpenACCClauseName(llvm::acc::Clause::ACCC_copyout)
                  .str()),
          ContextDirectiveAsFortran());
    }
  }
  CheckMultipleOccurrenceInDeclare(
      modifierClause, llvm::acc::Clause::ACCC_copyout);
}

void AccStructureChecker::Enter(const parser::AccClause::DeviceType &d) {
  CheckAllowed(llvm::acc::Clause::ACCC_device_type);
  if (GetContext().directive == llvm::acc::Directive::ACCD_set &&
      d.v.v.size() > 1) {
    context_.Say(GetContext().clauseSource,
        "The %s clause on the %s directive accepts only one value"_err_en_US,
        parser::ToUpperCaseLetters(
            llvm::acc::getOpenACCClauseName(llvm::acc::Clause::ACCC_device_type)
                .str()),
        ContextDirectiveAsFortran());
  }
  ResetCrtGroup();
}

void AccStructureChecker::Enter(const parser::AccClause::Seq &g) {
  llvm::acc::Clause crtClause = llvm::acc::Clause::ACCC_seq;
  if (GetContext().directive == llvm::acc::Directive::ACCD_routine) {
    CheckMutuallyExclusivePerGroup(crtClause,
        llvm::acc::Clause::ACCC_device_type, routineMutuallyExclusiveClauses);
  }
  CheckAllowed(crtClause);
  if (g.v) {
    CheckScheduleModifier(crtClause, "UNROLL", g.v->v);
  }
}

void AccStructureChecker::CheckScheduleModifier(llvm::acc::Clause clause,
    llvm::StringRef modifier, const parser::AccSizeExpr &size) {
  std::string clauseName{
      parser::ToUpperCaseLetters(getClauseName(clause).str())};
  if (GetContext().directive == llvm::acc::Directive::ACCD_routine) {
    context_.Say(GetContext().clauseSource,
        "The %s argument is not allowed on the %s clause on the %s directive"_err_en_US,
        modifier.str(), clauseName, ContextDirectiveAsFortran());
    return;
  }
  // `*` is represented as an empty size.
  if (!size.v) {
    return;
  }
  std::optional<std::int64_t> value{EvaluateInt64(context_, *size.v)};
  if (!value || *value <= 0) {
    context_.Say(GetContext().clauseSource,
        "The %s argument of the %s clause must be a positive integer constant expression or '*'"_err_en_US,
        modifier.str(), clauseName);
  }
}

void AccStructureChecker::Enter(const parser::AccClause::Vector &g) {
  llvm::acc::Clause crtClause = llvm::acc::Clause::ACCC_vector;
  if (GetContext().directive == llvm::acc::Directive::ACCD_routine) {
    CheckMutuallyExclusivePerGroup(crtClause,
        llvm::acc::Clause::ACCC_device_type, routineMutuallyExclusiveClauses);
  }
  CheckAllowed(crtClause);
  if (GetContext().directive != llvm::acc::Directive::ACCD_routine) {
    CheckAllowedOncePerGroup(crtClause, llvm::acc::Clause::ACCC_device_type);
  }
  if (g.v) {
    bool hasLength{false};
    int numModifiers{0};
    for (const parser::AccVectorArg &arg : g.v->v) {
      common::visit(
          common::visitors{
              [&](const parser::AccVectorArg::Length &) {
                if (hasLength) {
                  context_.Say(arg.source,
                      "At most one length argument may appear on the VECTOR clause"_err_en_US);
                }
                hasLength = true;
              },
              [&](const parser::AccVectorArg::Static &x) {
                ++numModifiers;
                CheckScheduleModifier(crtClause, "STATIC", x.v);
              },
              [&](const parser::AccVectorArg::Unroll &x) {
                ++numModifiers;
                CheckScheduleModifier(crtClause, "UNROLL", x.v);
              },
          },
          arg.u);
    }
    if (numModifiers > 1) {
      context_.Say(GetContext().clauseSource,
          "At most one STATIC or UNROLL argument may appear on the VECTOR clause"_err_en_US);
    }
    if (hasLength) {
      CheckLoopLevelClauseValue(
          parser::ToUpperCaseLetters(getClauseName(crtClause).str()));
    }
  }
}

void AccStructureChecker::Enter(const parser::AccClause::Worker &g) {
  llvm::acc::Clause crtClause = llvm::acc::Clause::ACCC_worker;
  if (GetContext().directive == llvm::acc::Directive::ACCD_routine) {
    CheckMutuallyExclusivePerGroup(crtClause,
        llvm::acc::Clause::ACCC_device_type, routineMutuallyExclusiveClauses);
  }
  CheckAllowed(crtClause);
  if (GetContext().directive != llvm::acc::Directive::ACCD_routine) {
    CheckAllowedOncePerGroup(crtClause, llvm::acc::Clause::ACCC_device_type);
  }
  if (g.v) {
    CheckLoopLevelClauseValue(
        parser::ToUpperCaseLetters(getClauseName(crtClause).str()));
  }
}

void AccStructureChecker::Enter(const parser::AccClause::Tile &g) {
  CheckAllowed(llvm::acc::Clause::ACCC_tile);
  CheckAllowedOncePerGroup(
      llvm::acc::Clause::ACCC_tile, llvm::acc::Clause::ACCC_device_type);
}

namespace {
struct LoopParallelClause {
  bool isDefault{false};
  bool isStar{false};
  std::vector<common::OpenACCDeviceType> devices;
  llvm::acc::Clause kind;
  const parser::AccClause *clause{nullptr};
  std::optional<std::int64_t> gangDim;
};

static std::optional<llvm::acc::Clause> parallelismClauseKind(
    const parser::AccClause &clause) {
  if (std::holds_alternative<parser::AccClause::Gang>(clause.u)) {
    return llvm::acc::Clause::ACCC_gang;
  }
  if (std::holds_alternative<parser::AccClause::Worker>(clause.u)) {
    return llvm::acc::Clause::ACCC_worker;
  }
  if (std::holds_alternative<parser::AccClause::Vector>(clause.u)) {
    return llvm::acc::Clause::ACCC_vector;
  }
  return std::nullopt;
}

static bool starGroupHasClause(
    llvm::acc::Clause kind, const std::vector<LoopParallelClause> &clauses) {
  for (const LoopParallelClause &other : clauses) {
    if (!other.isDefault && other.isStar && other.kind == kind) {
      return true;
    }
  }
  return false;
}

// OpenACC 3.4 2.4: a default clause does not apply to a device that has a
// like-named device-specific clause. device_type(*) covers every device that
// the directive does not name.
static bool likeNamedCoversDevice(llvm::acc::Clause kind,
    common::OpenACCDeviceType device,
    const std::vector<LoopParallelClause> &clauses,
    const std::vector<common::OpenACCDeviceType> &namedDevices) {
  const bool named{llvm::is_contained(namedDevices, device)};
  for (const LoopParallelClause &other : clauses) {
    if (other.kind != kind || other.isDefault) {
      continue;
    }
    if (llvm::is_contained(other.devices, device)) {
      return true;
    }
    if (!named && other.isStar) {
      return true;
    }
  }
  return false;
}
} // namespace

void AccStructureChecker::WarnIfLoopClausesExceedRoutine(
    const parser::AccClauseList &list) {
  if (dirContext_.empty() || !IsLoopConstruct(GetContext().directive)) {
    return;
  }
  std::vector<RoutineParallelism> levels;
  const parser::CharBlock source{
      list.source.empty() ? GetContext().directiveSource : list.source};
  collectEnclosingRoutineParallelism(context_, source, levels);
  if (levels.empty()) {
    return;
  }

  std::vector<LoopParallelClause> clauses;
  std::vector<common::OpenACCDeviceType> namedDevices;
  LoopParallelClause current;
  current.isDefault = true;
  for (const parser::AccClause &clause : list.v) {
    if (const auto *deviceType{
            std::get_if<parser::AccClause::DeviceType>(&clause.u)}) {
      current = {};
      for (const parser::AccDeviceTypeExpr &expr : deviceType->v.v) {
        if (expr.v == common::OpenACCDeviceType::Star) {
          current.isStar = true;
        } else {
          current.devices.push_back(expr.v);
          namedDevices.push_back(expr.v);
        }
      }
      continue;
    }
    const std::optional<llvm::acc::Clause> kind{parallelismClauseKind(clause)};
    if (!kind) {
      continue;
    }
    LoopParallelClause info{current};
    info.kind = *kind;
    info.clause = &clause;
    if (const auto *gang{std::get_if<parser::AccClause::Gang>(&clause.u)}) {
      info.gangDim = getGangDimensionSize(context_, *gang);
    }
    clauses.push_back(std::move(info));
  }

  for (const LoopParallelClause &info : clauses) {
    const RoutineParallelism *routine{nullptr};
    if (info.isDefault) {
      // A default clause still applies to a device that has no like-named
      // device-specific clause. device_type(*) is that clause for every
      // device the directive does not name.
      const bool starOverrides{starGroupHasClause(info.kind, clauses)};
      for (const RoutineParallelism &level : levels) {
        const bool applies{
            level.deviceType == Fortran::common::OpenACCDeviceType::None ||
                    level.deviceType == Fortran::common::OpenACCDeviceType::Star
                ? !starOverrides
                : !likeNamedCoversDevice(
                      info.kind, level.deviceType, clauses, namedDevices)};
        if (applies && clauseExceedsRoutine(info.kind, info.gangDim, level)) {
          routine = &level;
          break;
        }
      }
    } else if (info.isStar) {
      // device_type(*) applies to every device this directive does not name,
      // including a device named only on the routine.
      for (const RoutineParallelism &level : levels) {
        if (level.deviceType != Fortran::common::OpenACCDeviceType::None &&
            level.deviceType != Fortran::common::OpenACCDeviceType::Star &&
            llvm::is_contained(namedDevices, level.deviceType)) {
          continue;
        }
        const Fortran::common::OpenACCDeviceType lookup{
            level.deviceType == Fortran::common::OpenACCDeviceType::None
                ? Fortran::common::OpenACCDeviceType::Star
                : level.deviceType};
        if (const RoutineParallelism *effective{
                findRoutineParallelism(levels, lookup)}) {
          if (clauseExceedsRoutine(info.kind, info.gangDim, *effective)) {
            routine = effective;
            break;
          }
        }
      }
    }
    if (!routine) {
      for (common::OpenACCDeviceType deviceType : info.devices) {
        const RoutineParallelism *level{
            findRoutineParallelism(levels, deviceType)};
        if (level && clauseExceedsRoutine(info.kind, info.gangDim, *level)) {
          routine = level;
          break;
        }
      }
    }
    if (!routine) {
      continue;
    }
    std::string clauseName{
        parser::ToUpperCaseLetters(getClauseName(info.kind).str())};
    if (info.kind == llvm::acc::Clause::ACCC_gang && info.gangDim) {
      clauseName += "(" + std::to_string(*info.gangDim) + ")";
    }
    if (routine->deviceType == Fortran::common::OpenACCDeviceType::None) {
      context_.Warn(common::UsageWarning::OpenAccUsage, info.clause->source,
          "%s clause on the %s directive is not permitted and may be ignored in ACC ROUTINE %s procedure"_warn_en_US,
          clauseName, ContextDirectiveAsFortran(), routine->name);
      continue;
    }
    const std::string deviceName{
        routine->deviceType == Fortran::common::OpenACCDeviceType::Star
            ? std::string{"*"}
            : parser::ToUpperCaseLetters(
                  common::EnumToString(routine->deviceType))};
    context_.Warn(common::UsageWarning::OpenAccUsage, info.clause->source,
        "%s clause on the %s directive is not permitted and may be ignored in ACC ROUTINE %s procedure for DEVICE_TYPE(%s)"_warn_en_US,
        clauseName, ContextDirectiveAsFortran(), routine->name, deviceName);
  }
}

void AccStructureChecker::Enter(const parser::AccClause::Gang &g) {
  llvm::acc::Clause crtClause = llvm::acc::Clause::ACCC_gang;
  if (GetContext().directive == llvm::acc::Directive::ACCD_routine) {
    CheckMutuallyExclusivePerGroup(crtClause,
        llvm::acc::Clause::ACCC_device_type, routineMutuallyExclusiveClauses);
  }
  CheckAllowed(crtClause);
  if (GetContext().directive != llvm::acc::Directive::ACCD_routine) {
    CheckAllowedOncePerGroup(crtClause, llvm::acc::Clause::ACCC_device_type);
  }

  if (g.v) {
    bool hasNum = false;
    bool hasDim = false;
    bool hasStatic = false;
    const Fortran::parser::AccGangArgList &x = *g.v;
    for (const Fortran::parser::AccGangArg &gangArg : x.v) {
      if (std::get_if<Fortran::parser::AccGangArg::Num>(&gangArg.u)) {
        hasNum = true;
      } else if (std::get_if<Fortran::parser::AccGangArg::Dim>(&gangArg.u)) {
        hasDim = true;
      } else if (std::get_if<Fortran::parser::AccGangArg::Static>(&gangArg.u)) {
        hasStatic = true;
      }
    }

    if (GetContext().directive == llvm::acc::Directive::ACCD_routine &&
        (hasStatic || hasNum)) {
      context_.Say(GetContext().clauseSource,
          "Only the dim argument is allowed on the %s clause on the %s directive"_err_en_US,
          parser::ToUpperCaseLetters(
              llvm::acc::getOpenACCClauseName(llvm::acc::Clause::ACCC_gang)
                  .str()),
          ContextDirectiveAsFortran());
    }

    if (hasDim && hasNum) {
      context_.Say(GetContext().clauseSource,
          "The num argument is not allowed when dim is specified"_err_en_US);
    }

    // Only the num argument is restricted to kernels. The static and dim
    // arguments are allowed on any loop. On ROUTINE, num is already diagnosed
    // above as only dim being allowed.
    if (hasNum &&
        GetContext().directive != llvm::acc::Directive::ACCD_routine) {
      CheckLoopLevelClauseValue(
          parser::ToUpperCaseLetters(getClauseName(crtClause).str()));
    }
  }
}

void AccStructureChecker::Enter(const parser::AccClause::NumGangs &n) {
  CheckAllowed(llvm::acc::Clause::ACCC_num_gangs,
      /*warnInsteadOfError=*/GetContext().directive ==
              llvm::acc::Directive::ACCD_serial ||
          GetContext().directive == llvm::acc::Directive::ACCD_serial_loop);
  CheckAllowedOncePerGroup(
      llvm::acc::Clause::ACCC_num_gangs, llvm::acc::Clause::ACCC_device_type);

  if (n.v.size() > 3)
    context_.Say(GetContext().clauseSource,
        "NUM_GANGS clause accepts a maximum of 3 arguments"_err_en_US);
}

void AccStructureChecker::Enter(const parser::AccClause::NumWorkers &n) {
  CheckAllowed(llvm::acc::Clause::ACCC_num_workers,
      /*warnInsteadOfError=*/GetContext().directive ==
              llvm::acc::Directive::ACCD_serial ||
          GetContext().directive == llvm::acc::Directive::ACCD_serial_loop);
  CheckAllowedOncePerGroup(
      llvm::acc::Clause::ACCC_num_workers, llvm::acc::Clause::ACCC_device_type);
}

void AccStructureChecker::Enter(const parser::AccClause::VectorLength &n) {
  CheckAllowed(llvm::acc::Clause::ACCC_vector_length,
      /*warnInsteadOfError=*/GetContext().directive ==
              llvm::acc::Directive::ACCD_serial ||
          GetContext().directive == llvm::acc::Directive::ACCD_serial_loop);
  CheckAllowedOncePerGroup(llvm::acc::Clause::ACCC_vector_length,
      llvm::acc::Clause::ACCC_device_type);
}

void AccStructureChecker::Enter(const parser::AccClause::Reduction &reduction) {
  CheckAllowed(llvm::acc::Clause::ACCC_reduction);

  // From OpenACC 3.3
  // At a minimum, the supported data types include Fortran logical as well as
  // the numerical data types (e.g. integer, real, double precision, complex).
  // However, for each reduction operator, the supported data types include only
  // the types permitted as operands to the corresponding operator in the base
  // language where (1) for max and min, the corresponding operator is less-than
  // and (2) for other operators, the operands and the result are the same type.
  //
  // The following check that the reduction operator is supported with the given
  // type.
  const parser::AccObjectListWithReduction &list{reduction.v};
  const auto &op{std::get<parser::ReductionOperator>(list.t)};
  const auto &objects{std::get<parser::AccObjectList>(list.t)};

  if (op.v == parser::ReductionOperator::Operator::Minus) {
    context_.Warn(common::UsageWarning::OpenAccUsage, GetContext().clauseSource,
        "The minus '-' reduction operator is non-standard and is treated as '+'"_warn_en_US);
  }

  for (const auto &object : objects.v) {
    common::visit(
        common::visitors{
            [&](const parser::Designator &designator) {
              if (const auto *name =
                      parser::GetDesignatorNameIfDataRef(designator)) {
                if (name->symbol) {
                  if (const auto *type{name->symbol->GetType()}) {
                    if (type->IsNumeric(TypeCategory::Integer) &&
                        !reductionIntegerSet.test(op.v)) {
                      context_.Say(GetContext().clauseSource,
                          "reduction operator not supported for integer type"_err_en_US);
                    } else if (type->IsNumeric(TypeCategory::Real) &&
                        !reductionRealSet.test(op.v)) {
                      context_.Say(GetContext().clauseSource,
                          "reduction operator not supported for real type"_err_en_US);
                    } else if (type->IsNumeric(TypeCategory::Complex) &&
                        !reductionComplexSet.test(op.v)) {
                      context_.Say(GetContext().clauseSource,
                          "reduction operator not supported for complex type"_err_en_US);
                    } else if (type->category() ==
                            Fortran::semantics::DeclTypeSpec::Category::
                                Logical &&
                        !reductionLogicalSet.test(op.v)) {
                      context_.Say(GetContext().clauseSource,
                          "reduction operator not supported for logical type"_err_en_US);
                    }
                  }
                  // TODO: check composite type.
                }
              }
            },
            [&](const Fortran::parser::Name &name) {
              // TODO: check common block
            }},
        object.u);
  }
}

void AccStructureChecker::Enter(const parser::AccClause::Self &x) {
  CheckAllowed(llvm::acc::Clause::ACCC_self);
  const std::optional<parser::AccSelfClause> &accSelfClause = x.v;
  if (GetContext().directive == llvm::acc::Directive::ACCD_update &&
      ((accSelfClause &&
           std::holds_alternative<std::optional<parser::ScalarLogicalExpr>>(
               (*accSelfClause).u)) ||
          !accSelfClause)) {
    context_.Say(GetContext().clauseSource,
        "SELF clause on the %s directive must have a var-list"_err_en_US,
        ContextDirectiveAsFortran());
  } else if (GetContext().directive != llvm::acc::Directive::ACCD_update &&
      accSelfClause &&
      std::holds_alternative<parser::AccObjectList>((*accSelfClause).u)) {
    const auto &accObjectList =
        std::get<parser::AccObjectList>((*accSelfClause).u);
    if (accObjectList.v.size() != 1) {
      context_.Say(GetContext().clauseSource,
          "SELF clause on the %s directive only accepts optional scalar logical"
          " expression"_err_en_US,
          ContextDirectiveAsFortran());
    }
  }
}

void AccStructureChecker::Enter(const parser::AccClause::Collapse &x) {
  CheckAllowed(llvm::acc::Clause::ACCC_collapse);
  CheckAllowedOncePerGroup(
      llvm::acc::Clause::ACCC_collapse, llvm::acc::Clause::ACCC_device_type);
  const parser::AccCollapseArg &accCollapseArg = x.v;
  const auto &collapseValue{
      std::get<parser::ScalarIntConstantExpr>(accCollapseArg.t)};
  RequiresConstantPositiveParameter(
      llvm::acc::Clause::ACCC_collapse, collapseValue);
}

void AccStructureChecker::Enter(const parser::AccClause::Present &x) {
  CheckAllowed(llvm::acc::Clause::ACCC_present);
  CheckMultipleOccurrenceInDeclare(x.v, llvm::acc::Clause::ACCC_present);
}

void AccStructureChecker::Enter(const parser::AccClause::Copy &x) {
  CheckAllowed(llvm::acc::Clause::ACCC_copy);
  CheckMultipleOccurrenceInDeclare(x.v, llvm::acc::Clause::ACCC_copy);
}

void AccStructureChecker::Enter(const parser::AccClause::Deviceptr &x) {
  CheckAllowed(llvm::acc::Clause::ACCC_deviceptr);
  CheckMultipleOccurrenceInDeclare(x.v, llvm::acc::Clause::ACCC_deviceptr);
}

void AccStructureChecker::Enter(const parser::AccClause::DeviceResident &x) {
  CheckAllowed(llvm::acc::Clause::ACCC_device_resident);
  CheckMultipleOccurrenceInDeclare(
      x.v, llvm::acc::Clause::ACCC_device_resident);
}

void AccStructureChecker::Enter(const parser::AccClause::Link &x) {
  CheckAllowed(llvm::acc::Clause::ACCC_link);
  CheckMultipleOccurrenceInDeclare(x.v, llvm::acc::Clause::ACCC_link);
}

void AccStructureChecker::Enter(const parser::AccClause::Shortloop &x) {
  if (CheckAllowed(llvm::acc::Clause::ACCC_shortloop)) {
    context_.Warn(common::UsageWarning::OpenAccUsage, GetContext().clauseSource,
        "Non-standard shortloop clause ignored"_warn_en_US);
  }
}

void AccStructureChecker::Enter(const parser::AccClause::If &x) {
  CheckAllowed(llvm::acc::Clause::ACCC_if);
  if (const auto *expr{GetExpr(x.v)}) {
    if (auto type{expr->GetType()}) {
      if (type->category() == TypeCategory::Integer ||
          type->category() == TypeCategory::Logical) {
        return; // LOGICAL and INTEGER type supported for the if clause.
      }
    }
  }
  context_.Say(
      GetContext().clauseSource, "Must have LOGICAL or INTEGER type"_err_en_US);
}

void AccStructureChecker::Enter(const parser::OpenACCEndConstruct &x) {
  context_.Warn(common::UsageWarning::OpenAccUsage, x.source,
      "Misplaced OpenACC end directive"_warn_en_US);
}

void AccStructureChecker::Enter(const parser::Module &) {
  declareSymbols.clear();
}

void AccStructureChecker::Enter(const parser::FunctionSubprogram &x) {
  declareSymbols.clear();
}

void AccStructureChecker::Enter(const parser::SubroutineSubprogram &) {
  declareSymbols.clear();
}

void AccStructureChecker::Enter(const parser::SeparateModuleSubprogram &) {
  declareSymbols.clear();
}

void AccStructureChecker::Enter(const parser::DoConstruct &) {
  ++loopNestLevel;
}

void AccStructureChecker::Leave(const parser::DoConstruct &) {
  --loopNestLevel;
}

llvm::StringRef AccStructureChecker::getDirectiveName(
    llvm::acc::Directive directive) {
  return llvm::acc::getOpenACCDirectiveName(directive);
}

llvm::StringRef AccStructureChecker::getClauseName(llvm::acc::Clause clause) {
  return llvm::acc::getOpenACCClauseName(clause);
}

} // namespace Fortran::semantics
