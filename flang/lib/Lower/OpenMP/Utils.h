//===-- Lower/OpenMP/Utils.h ------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_LOWER_OPENMPUTILS_H
#define FORTRAN_LOWER_OPENMPUTILS_H

#include "flang/Lower/OpenMP/Clauses.h"
#include "flang/Optimizer/Builder/HLFIRTools.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/StateStack.h"
#include "llvm/Frontend/OpenMP/OMPContext.h"
#include "llvm/Support/CommandLine.h"
#include <cstdint>
#include <optional>

extern llvm::cl::opt<bool> treatIndexAsSection;

namespace fir {
class FirOpBuilder;
class RecordType;
} // namespace fir
namespace Fortran {

namespace semantics {
class SemanticsContext;
class Symbol;
namespace omp {
class OmpVariantMatchContext;
} // namespace omp
} // namespace semantics

namespace parser {
struct OmpObject;
struct OmpObjectList;
} // namespace parser

namespace lower {
class StatementContext;
namespace pft {
struct Evaluation;
}

class AbstractConverter;

namespace omp {

class OpenMPContextFrame
    : public mlir::StateStackFrameBase<OpenMPContextFrame> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OpenMPContextFrame)

  /// Tag for a frame that starts an empty context, for code that belongs to a
  /// declaration outside any construct but is lowered elsewhere.
  struct Reset {};

  OpenMPContextFrame(const pft::Evaluation &evaluation,
                     llvm::omp::Directive directive, bool isReplacement = false)
      : evaluation{&evaluation}, directive{directive},
        isReplacement{isReplacement} {}
  explicit OpenMPContextFrame(Reset) {}

  bool isReset() const { return !evaluation; }

  const pft::Evaluation *evaluation = nullptr;
  llvm::omp::Directive directive = llvm::omp::Directive::OMPD_unknown;
  // A replacement records the selected directive for nested evaluations.
  // Other frames record constructs whose regions have already been entered.
  bool isReplacement = false;
};

struct DeclareTargetCaptureInfo {
  mlir::omp::DeclareTargetCaptureClause clause;
  bool automap = false;
  const semantics::Symbol &symbol;

  DeclareTargetCaptureInfo(mlir::omp::DeclareTargetCaptureClause c,
                           const semantics::Symbol &s, bool a = false)
      : clause(c), automap(a), symbol(s) {}
};

// A small helper structure for keeping track of a component members MapInfoOp
// and index data when lowering OpenMP map clauses. Keeps track of the
// placement of the component in the derived type hierarchy it rests within,
// alongside the generated mlir::omp::MapInfoOp for the mapped component.
//
// As an example of what the contents of this data structure may be like,
// when provided the following derived type and map of that type:
//
// type :: bottom_layer
//   real(8) :: i2
//   real(4) :: array_i2(10)
//   real(4) :: array_j2(10)
// end type bottom_layer
//
// type :: top_layer
//   real(4) :: i
//   integer(4) :: array_i(10)
//   real(4) :: j
//   type(bottom_layer) :: nested
//   integer, allocatable :: array_j(:)
//   integer(4) :: k
// end type top_layer
//
// type(top_layer) :: top_dtype
//
// map(tofrom: top_dtype%nested%i2, top_dtype%k, top_dtype%nested%array_i2)
//
// We would end up with an OmpMapParentAndMemberData populated like below:
//
// memberPlacementIndices:
//  Vector 1: 3, 0
//  Vector 2: 5
//  Vector 3: 3, 1
//
// memberMap:
// Entry 1: omp.map.info for "top_dtype%nested%i2"
// Entry 2: omp.map.info for "top_dtype%k"
// Entry 3: omp.map.info for "top_dtype%nested%array_i2"
//
// And this OmpMapParentAndMemberData would be accessed via the parent
// symbol for top_dtype. Other parent derived type instances that have
// members mapped would have there own OmpMapParentAndMemberData entry
// accessed via their own symbol.
struct OmpMapParentAndMemberData {
  // The indices representing the component members placement in its derived
  // type parents hierarchy.
  llvm::SmallVector<llvm::SmallVector<int64_t>> memberPlacementIndices;

  // Placement of the member in the member vector.
  llvm::SmallVector<mlir::omp::MapInfoOp> memberMap;

  bool isDuplicateMemberMapInfo(llvm::SmallVectorImpl<int64_t> &memberIndices) {
    return llvm::find_if(memberPlacementIndices, [&](auto &memberData) {
             return llvm::equal(memberIndices, memberData);
           }) != memberPlacementIndices.end();
  }

  void addChildIndexAndMapToParent(const omp::Object &object,
                                   mlir::omp::MapInfoOp &mapOp,
                                   semantics::SemanticsContext &semaCtx);
};

void insertChildMapInfoIntoParent(
    Fortran::lower::AbstractConverter &converter,
    Fortran::semantics::SemanticsContext &semaCtx,
    Fortran::lower::StatementContext &stmtCtx,
    std::map<Object, OmpMapParentAndMemberData> &parentMemberIndices,
    llvm::SmallVectorImpl<mlir::Value> &mapOperands,
    llvm::SmallVectorImpl<Object> &mapObjects);

void generateMemberPlacementIndices(
    const Object &object, llvm::SmallVectorImpl<int64_t> &indices,
    Fortran::semantics::SemanticsContext &semaCtx);

bool isMemberOrParentAllocatableOrPointer(
    const Object &object, Fortran::semantics::SemanticsContext &semaCtx);

mlir::Value createParentSymAndGenIntermediateMaps(
    mlir::Location clauseLocation, Fortran::lower::AbstractConverter &converter,
    semantics::SemanticsContext &semaCtx, lower::StatementContext &stmtCtx,
    omp::ObjectList &objectList, llvm::SmallVectorImpl<int64_t> &indices,
    OmpMapParentAndMemberData &parentMemberIndices, llvm::StringRef asFortran,
    mlir::omp::ClauseMapFlags mapTypeBits);

bool requiresImplicitDefaultDeclareMapper(
    lower::AbstractConverter &converter, fir::FirOpBuilder &firOpBuilder,
    const semantics::DerivedTypeSpec &typeSpec,
    bool enableImplicitDefaultMapperAllocatableMembers);

omp::ObjectList gatherObjectsOf(omp::Object derivedTypeMember,
                                semantics::SemanticsContext &semaCtx);

mlir::Type getLoopVarType(lower::AbstractConverter &converter,
                          std::size_t loopVarTypeSize);

std::size_t getLoopVarSize(const semantics::Symbol &sym);

semantics::Symbol *
getIterationVariableSymbol(const lower::pft::Evaluation &eval);

void gatherFuncAndVarSyms(
    const ObjectList &objects, mlir::omp::DeclareTargetCaptureClause clause,
    llvm::SmallVectorImpl<DeclareTargetCaptureInfo> &symbolAndClause,
    bool automap = false);

int64_t getCollapseValue(const List<Clause> &clauses);

void genObjectList(const ObjectList &objects,
                   lower::AbstractConverter &converter,
                   llvm::SmallVectorImpl<mlir::Value> &operands);

void lastprivateModifierNotSupported(const omp::clause::Lastprivate &lastp,
                                     mlir::Location loc);

pft::Evaluation *tryGetNestedDoConstruct(pft::Evaluation &eval);

pft::Evaluation *getNestedDoConstruct(pft::Evaluation &eval);

int64_t collectLoopRelatedInfo(
    lower::AbstractConverter &converter, mlir::Location currentLocation,
    lower::pft::Evaluation &eval, lower::pft::Evaluation *nestedEval,
    const omp::List<omp::Clause> &clauses,
    mlir::omp::LoopRelatedClauseOps &result,
    llvm::SmallVectorImpl<const semantics::Symbol *> &iv);

void collectLoopRelatedInfo(
    lower::AbstractConverter &converter, mlir::Location currentLocation,
    lower::pft::Evaluation &eval, lower::pft::Evaluation *nestedEval,
    std::int64_t collapseValue,
    // const omp::List<omp::Clause> &clauses,
    mlir::omp::LoopRelatedClauseOps &result,
    llvm::SmallVectorImpl<const semantics::Symbol *> &iv);

void collectTileSizesFromOpenMPConstruct(
    const parser::OpenMPConstruct *ompCons,
    llvm::SmallVectorImpl<int64_t> &tileSizes,
    Fortran::semantics::SemanticsContext &semaCtx);

mlir::Value genElementSizeInBytes(fir::FirOpBuilder &builder,
                                  mlir::Location loc,
                                  const mlir::DataLayout &dl,
                                  hlfir::Entity entity);

mlir::Value genAffinityAddr(Fortran::lower::AbstractConverter &converter,
                            const omp::Object &object,
                            Fortran::lower::StatementContext &stmtCtx,
                            mlir::Location loc);

mlir::Value genAffinityLen(fir::FirOpBuilder &builder, mlir::Location loc,
                           const mlir::DataLayout &dl, hlfir::Entity entity,
                           llvm::ArrayRef<mlir::Value> bounds);

struct IteratorRange {
  mlir::Value lb;
  mlir::Value ub;
  mlir::Value step;
  Fortran::semantics::Symbol *ivSym = nullptr;
};

/// Select ranges referenced in the locator source, even if folding removes
/// their occurrences from the analyzed expression. Preserve declaration order.
/// An empty result means the locator is not iterator-dependent.
llvm::SmallVector<IteratorRange>
getIteratorRangesForObject(const omp::Object &object,
                           llvm::ArrayRef<IteratorRange> ranges);

/// Default name mangler for implicit default mappers.
///
/// \param converter The converter to use for name mangling.
/// \param mapperIdName The name of the mapper to mangle.
/// \param memberName The name of the member to mangle.
void defaultMangler(Fortran::lower::AbstractConverter &converter,
                    std::string &mapperIdName, llvm::StringRef memberName);

/// Resolve the declare mapper symbol to attach to a mapped object.
///
/// The default mapper path first looks for a user-defined mapper. If none
/// exists, it may synthesize a compiler-generated mapper.
///
/// \param converter The converter used to query and generate mapper symbols.
/// \param loc The location to use when generating an implicit mapper.
/// \param object The mapped object whose type controls mapper resolution.
/// \param mapperIdName An explicit mapper name, `__implicit_mapper`, or an
///        empty name.
/// \param mapTypeBits The map flags used when deciding whether an implicit
///        mapper should be generated.
/// \return A symbol reference to the resolved mapper, or a null attribute when
///         no mapper applies.
mlir::FlatSymbolRefAttr
resolveMapperId(Fortran::lower::AbstractConverter &converter,
                mlir::Location loc, const omp::Object &object,
                llvm::StringRef mapperIdName,
                mlir::omp::ClauseMapFlags mapTypeBits);

std::optional<llvm::SmallVector<mlir::Value>> getIteratorElementIndices(
    Fortran::lower::AbstractConverter &converter, const omp::Object &object,
    Fortran::lower::StatementContext &stmtCtx, mlir::Location loc);

struct IteratorMapInfo {
  hlfir::Entity entity;
  llvm::SmallVector<mlir::Value> bounds;
  /// Address of the descriptor (!fir.ref<!fir.box<...>>) when the locator's
  /// array is an ALLOCATABLE or POINTER; null otherwise.
  mlir::Value descriptorAddr;
};

/// Properties needed to validate an iterator map locator without lowering it.
/// Unsupported DataRef forms are classified without evaluating their bases.
struct IteratorMapObjectAnalysis {
  const semantics::Symbol *rootSym = nullptr;
  bool isDerivedTypeMember = false;
  bool hasArrayValuedParent = false;
  // Own the validated reference so lowering can reuse it after analysis.
  std::optional<evaluate::ArrayRef> arrayRef;
};

/// Classify a locator and retain its array reference if supported.
IteratorMapObjectAnalysis analyzeIteratorMapObject(const omp::Object &object);

/// Lower a locator's array base (v%a for v%a(i)) to its address: the
/// descriptor address (!fir.ref<!fir.box<...>>) for an ALLOCATABLE or POINTER
/// base, the data address otherwise. \p arrayRef must be the supported
/// reference returned by locator analysis.
mlir::Value genIteratorMapBaseAddr(
    Fortran::lower::AbstractConverter &converter, fir::FirOpBuilder &builder,
    Fortran::semantics::SemanticsContext &semaCtx,
    Fortran::lower::StatementContext &stmtCtx, const omp::Object &object,
    const evaluate::ArrayRef &arrayRef, mlir::Location loc);

/// Lower a locator to its array base and iterator-dependent map bounds.
/// \p arrayRef must be the supported reference returned by locator analysis.
IteratorMapInfo genIteratorMapInfo(
    Fortran::lower::AbstractConverter &converter, fir::FirOpBuilder &builder,
    Fortran::semantics::SemanticsContext &semaCtx,
    Fortran::lower::StatementContext &stmtCtx, const omp::Object &object,
    const evaluate::ArrayRef &arrayRef, mlir::Location loc);

/// Collect the source OpenMP constructs enclosing \p evaluation in
/// outermost-to-innermost order. Active metadirective replacements substitute
/// for their METADIRECTIVE source constructs. A null evaluation uses only
/// active context frames. While a reset frame is active, only the frames pushed
/// after it contribute.
void collectEnclosingConstructTraits(
    AbstractConverter &converter, const pft::Evaluation *evaluation,
    llvm::SmallVectorImpl<llvm::omp::TraitProperty> &constructTraits);

/// Return true when \p module is being compiled for an AMDGPU device or all of
/// its offload targets are AMDGPU devices.
bool hasOnlyAMDGCNTargets(mlir::ModuleOp module);

/// Return true when \p module is the host side of an offload compilation, i.e.
/// the compilation that emits mapper functions.
bool isHostOffloadCompilation(mlir::ModuleOp module);

/// In host offload compilation, report not yet implemented if the implicit
/// default mapper for \p typeSpec would skip a component type's default mapper
/// that has iterator map entries.
void checkImplicitMapperComponents(lower::AbstractConverter &converter,
                                   mlir::Location loc,
                                   const semantics::DerivedTypeSpec &typeSpec);

/// Return true when unified shared memory is required by either the OpenMP
/// module attributes or a source-level `requires` directive.
bool requiresUnifiedSharedMemory(mlir::ModuleOp module,
                                 semantics::SemanticsContext &semaCtx);

/// Build the OpenMP variant-matching context for \p module. The device flag,
/// host triple, offload triple, and target features are read from the module;
/// \p constructTraits seeds the enclosing-construct traits.
semantics::omp::OmpVariantMatchContext makeVariantMatchContext(
    mlir::ModuleOp module,
    llvm::ArrayRef<llvm::omp::TraitProperty> constructTraits);

} // namespace omp
} // namespace lower
} // namespace Fortran

#endif // FORTRAN_LOWER_OPENMPUTILS_H
