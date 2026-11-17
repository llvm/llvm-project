//===- ScheduleOptimizer.cpp - Calculate an optimized schedule ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass generates an entirely new schedule tree from the data dependences
// and iteration domains. The new schedule tree is computed in two steps:
//
// 1) The isl scheduling optimizer is run
//
// The isl scheduling optimizer creates a new schedule tree that maximizes
// parallelism and tileability and minimizes data-dependence distances. The
// algorithm used is a modified version of the ``Pluto'' algorithm:
//
//   U. Bondhugula, A. Hartono, J. Ramanujam, and P. Sadayappan.
//   A Practical Automatic Polyhedral Parallelizer and Locality Optimizer.
//   In Proceedings of the 2008 ACM SIGPLAN Conference On Programming Language
//   Design and Implementation, PLDI ’08, pages 101–113. ACM, 2008.
//
// 2) A set of post-scheduling transformations is applied on the schedule tree.
//
// These optimizations include:
//
//  - Tiling of the innermost tilable bands
//  - Prevectorization - The choice of a possible outer loop that is strip-mined
//                       to the innermost level to enable inner-loop
//                       vectorization.
//  - Some optimizations for spatial locality are also planned.
//
// For a detailed description of the schedule tree itself please see section 6
// of:
//
// Polyhedral AST generation is more than scanning polyhedra
// Tobias Grosser, Sven Verdoolaege, Albert Cohen
// ACM Transactions on Programming Languages and Systems (TOPLAS),
// 37(4), July 2015
// http://www.grosser.es/#pub-polyhedral-AST-generation
//
// This publication also contains a detailed discussion of the different options
// for polyhedral loop unrolling, full/partial tile separation and other uses
// of the schedule tree.
//
//===----------------------------------------------------------------------===//

#include "polly/ScheduleOptimizer.h"
#include "polly/CodeGen/CodeGeneration.h"
#include "polly/DependenceInfo.h"
#include "polly/ManualOptimizer.h"
#include "polly/MatmulOptimizer.h"
#include "polly/Options.h"
#include "polly/ScheduleTreeTransform.h"
#include "polly/ScopInfo.h"
#include "polly/Support/ISLOStream.h"
#include "polly/Support/ISLTools.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/OptimizationRemarkEmitter.h"
#include "llvm/Support/CommandLine.h"
#include "isl/options.h"

using namespace llvm;
using namespace polly;

namespace llvm {
class Loop;
class Module;
} // namespace llvm

#include "polly/Support/PollyDebug.h"
#define DEBUG_TYPE "polly-opt-isl"

static cl::opt<std::string>
    OptimizeDeps("polly-opt-optimize-only",
                 cl::desc("Only a certain kind of dependences (all/raw)"),
                 cl::Hidden, cl::init("all"), cl::cat(PollyCategory));

static cl::opt<std::string>
    SimplifyDeps("polly-opt-simplify-deps",
                 cl::desc("Dependences should be simplified (yes/no)"),
                 cl::Hidden, cl::init("yes"), cl::cat(PollyCategory));

static cl::opt<int> MaxConstantTerm(
    "polly-opt-max-constant-term",
    cl::desc("The maximal constant term allowed (-1 is unlimited)"), cl::Hidden,
    cl::init(20), cl::cat(PollyCategory));

static cl::opt<int> MaxCoefficient(
    "polly-opt-max-coefficient",
    cl::desc("The maximal coefficient allowed (-1 is unlimited)"), cl::Hidden,
    cl::init(20), cl::cat(PollyCategory));

static cl::opt<std::string>
    MaximizeBandDepth("polly-opt-maximize-bands",
                      cl::desc("Maximize the band depth (yes/no)"), cl::Hidden,
                      cl::init("yes"), cl::cat(PollyCategory));

static cl::opt<int>
    ScheduleComputeOut("polly-schedule-computeout",
                       cl::desc("Bound the scheduler by maximal amount"
                                "of computational steps. "),
                       cl::Hidden, cl::init(300000), cl::cat(PollyCategory));

static cl::opt<bool>
    GreedyFusion("polly-loopfusion-greedy",
                 cl::desc("Aggressively try to fuse everything"), cl::Hidden,
                 cl::cat(PollyCategory));

static cl::opt<std::string> OuterCoincidence(
    "polly-opt-outer-coincidence",
    cl::desc("Try to construct schedules where the outer member of each band "
             "satisfies the coincidence constraints (yes/no)"),
    cl::Hidden, cl::init("no"), cl::cat(PollyCategory));

static cl::opt<int> PrevectorWidth(
    "polly-prevect-width",
    cl::desc(
        "The number of loop iterations to strip-mine for pre-vectorization"),
    cl::Hidden, cl::init(4), cl::cat(PollyCategory));

static cl::opt<bool> FirstLevelTiling("polly-tiling",
                                      cl::desc("Enable loop tiling"),
                                      cl::init(true), cl::cat(PollyCategory));

static cl::opt<bool> TileOuterBands(
    "polly-tile-outer-bands",
    cl::desc("Also tile permutable bands that contain other loops"),
    cl::init(true), cl::cat(PollyCategory));

static cl::opt<int> FirstLevelDefaultTileSize(
    "polly-default-tile-size",
    cl::desc("The default tile size (if not enough were provided by"
             " --polly-tile-sizes)"),
    cl::Hidden, cl::init(32), cl::cat(PollyCategory));

static cl::list<int>
    FirstLevelTileSizes("polly-tile-sizes",
                        cl::desc("A tile size for each loop dimension, filled "
                                 "with --polly-default-tile-size"),
                        cl::Hidden, cl::CommaSeparated, cl::cat(PollyCategory));

static cl::opt<bool>
    SecondLevelTiling("polly-2nd-level-tiling",
                      cl::desc("Enable a 2nd level loop of loop tiling"),
                      cl::cat(PollyCategory));

static cl::opt<int> SecondLevelDefaultTileSize(
    "polly-2nd-level-default-tile-size",
    cl::desc("The default 2nd-level tile size (if not enough were provided by"
             " --polly-2nd-level-tile-sizes)"),
    cl::Hidden, cl::init(16), cl::cat(PollyCategory));

static cl::list<int>
    SecondLevelTileSizes("polly-2nd-level-tile-sizes",
                         cl::desc("A tile size for each loop dimension, filled "
                                  "with --polly-default-tile-size"),
                         cl::Hidden, cl::CommaSeparated,
                         cl::cat(PollyCategory));

static cl::opt<bool> RegisterTiling("polly-register-tiling",
                                    cl::desc("Enable register tiling"),
                                    cl::cat(PollyCategory));

static cl::opt<bool> DistributePointLoops(
    "polly-distribute-point-loops",
    cl::desc("Distribute the innermost point loop of a tile over its "
             "statements if this makes the loop of every statement parallel"),
    cl::init(true), cl::cat(PollyCategory));

static cl::opt<int> RegisterDefaultTileSize(
    "polly-register-tiling-default-tile-size",
    cl::desc("The default register tile size (if not enough were provided by"
             " --polly-register-tile-sizes)"),
    cl::Hidden, cl::init(2), cl::cat(PollyCategory));

static cl::list<int>
    RegisterTileSizes("polly-register-tile-sizes",
                      cl::desc("A tile size for each loop dimension, filled "
                               "with --polly-register-tile-size"),
                      cl::Hidden, cl::CommaSeparated, cl::cat(PollyCategory));

static cl::opt<bool> IsolateCompleteTiles(
    "polly-isolate-complete-tiles",
    cl::desc("Separate the complete tiles of a tiled band from the partial "
             "ones, so that the point loops of the complete tiles have "
             "constant bounds"),
    cl::Hidden, cl::init(false), cl::cat(PollyCategory));

static cl::opt<int> IsolateCompleteTileDims(
    "polly-isolate-complete-tile-dims",
    cl::desc("Number of innermost tile dimensions that have to be complete for "
             "a tile to be isolated (0: all of them). Requiring fewer of them "
             "generates less code, but also gives fewer point loops a constant "
             "bound"),
    cl::Hidden, cl::init(0), cl::cat(PollyCategory));

static cl::opt<bool> IsolateCompleteTiles2ndLevel(
    "polly-isolate-complete-tiles-2nd-level",
    cl::desc("Separate the complete tiles of the second level of tiling from "
             "the partial ones"),
    cl::Hidden, cl::init(false), cl::cat(PollyCategory));

static cl::opt<bool> IsolateCompleteRegisterTiles(
    "polly-isolate-complete-register-tiles",
    cl::desc("Separate the complete register tiles from the partial ones, so "
             "that their unrolled point loops need no guards"),
    cl::Hidden, cl::init(false), cl::cat(PollyCategory));

static cl::opt<bool> PragmaBasedOpts(
    "polly-pragma-based-opts",
    cl::desc("Apply user-directed transformation from metadata"),
    cl::init(true), cl::cat(PollyCategory));

static cl::opt<bool> EnableReschedule("polly-reschedule",
                                      cl::desc("Optimize SCoPs using ISL"),
                                      cl::init(true), cl::cat(PollyCategory));

static cl::opt<bool>
    PMBasedOpts("polly-pattern-matching-based-opts",
                cl::desc("Perform optimizations based on pattern matching"),
                cl::init(true), cl::cat(PollyCategory));

static cl::opt<bool>
    EnablePostopts("polly-postopts",
                   cl::desc("Apply post-rescheduling optimizations such as "
                            "tiling (requires -polly-reschedule)"),
                   cl::init(true), cl::cat(PollyCategory));

static cl::opt<bool> OptimizedScops(
    "polly-optimized-scops",
    cl::desc("Polly - Dump polyhedral description of Scops optimized with "
             "the isl scheduling optimizer and the set of post-scheduling "
             "transformations is applied on the schedule tree"),
    cl::cat(PollyCategory));

static cl::opt<bool> PollyPrintOptIsl("polly-print-opt-isl",
                                      cl::desc("A polly pass"),
                                      cl::cat(PollyCategory));

STATISTIC(ScopsProcessed, "Number of scops processed");
STATISTIC(ScopsRescheduled, "Number of scops rescheduled");
STATISTIC(ScopsOptimized, "Number of scops optimized");

STATISTIC(NumAffineLoopsOptimized, "Number of affine loops optimized");
STATISTIC(NumBoxedLoopsOptimized, "Number of boxed loops optimized");

#define THREE_STATISTICS(VARNAME, DESC)                                        \
  static Statistic VARNAME[3] = {                                              \
      {DEBUG_TYPE, #VARNAME "0", DESC " (original)"},                          \
      {DEBUG_TYPE, #VARNAME "1", DESC " (after scheduler)"},                   \
      {DEBUG_TYPE, #VARNAME "2", DESC " (after optimizer)"}}

THREE_STATISTICS(NumBands, "Number of bands");
THREE_STATISTICS(NumBandMembers, "Number of band members");
THREE_STATISTICS(NumCoincident, "Number of coincident band members");
THREE_STATISTICS(NumPermutable, "Number of permutable bands");
THREE_STATISTICS(NumFilters, "Number of filter nodes");
THREE_STATISTICS(NumExtension, "Number of extension nodes");

STATISTIC(FirstLevelTileOpts, "Number of first level tiling applied");
STATISTIC(SecondLevelTileOpts, "Number of second level tiling applied");
STATISTIC(RegisterTileOpts, "Number of register tiling applied");
STATISTIC(PrevectOpts, "Number of strip-mining for prevectorization applied");
STATISTIC(PointLoopDistributions,
          "Number of innermost point loops distributed over statements");
STATISTIC(MatMulOpts,
          "Number of matrix multiplication patterns detected and optimized");

namespace {
/// Additional parameters of the schedule optimizer.
///
/// Target Transform Info and the SCoP dependencies used by the schedule
/// optimizer.
struct OptimizerAdditionalInfoTy {
  const llvm::TargetTransformInfo *TTI;
  const Dependences *D;
  const Scop &S;
  bool PatternOpts;
  bool Postopts;
  bool Prevect;
  bool &DepsChanged;
  IslMaxOperationsGuard &MaxOpGuard;
};

class ScheduleTreeOptimizer final {
public:
  /// Apply schedule tree transformations.
  ///
  /// This function takes an (possibly already optimized) schedule tree and
  /// applies a set of additional optimizations on the schedule tree. The
  /// transformations applied include:
  ///
  ///   - Pattern-based optimizations
  ///   - Tiling
  ///   - Prevectorization
  ///
  /// @param Schedule The schedule object the transformations will be applied
  ///                 to.
  /// @param OAI      Target Transform Info and the SCoP dependencies.
  /// @returns        The transformed schedule.
  static isl::schedule
  optimizeSchedule(isl::schedule Schedule,
                   const OptimizerAdditionalInfoTy *OAI = nullptr);

  /// Apply schedule tree transformations.
  ///
  /// This function takes a node in an (possibly already optimized) schedule
  /// tree and applies a set of additional optimizations on this schedule tree
  /// node and its descendants. The transformations applied include:
  ///
  ///   - Pattern-based optimizations
  ///   - Tiling
  ///   - Prevectorization
  ///
  /// @param Node The schedule object post-transformations will be applied to.
  /// @param OAI  Target Transform Info and the SCoP dependencies.
  /// @returns    The transformed schedule.
  static isl::schedule_node
  optimizeScheduleNode(isl::schedule_node Node,
                       const OptimizerAdditionalInfoTy *OAI = nullptr);

  /// Decide if the @p NewSchedule is profitable for @p S.
  ///
  /// @param S           The SCoP we optimize.
  /// @param NewSchedule The new schedule we computed.
  ///
  /// @return True, if we believe @p NewSchedule is an improvement for @p S.
  static bool isProfitableSchedule(polly::Scop &S, isl::schedule NewSchedule);

  /// Isolate a set of partial tile prefixes.
  ///
  /// This set should ensure that it contains only partial tile prefixes that
  /// have exactly VectorWidth iterations.
  ///
  /// @param Node A schedule node band, which is a parent of a band node,
  ///             that contains a vector loop.
  /// @return Modified isl_schedule_node.
  static isl::schedule_node isolateFullPartialTiles(isl::schedule_node Node,
                                                    int VectorWidth);

private:
  /// Check if this node is a band node we want to tile.
  ///
  /// We look for innermost band nodes where individual dimensions are marked as
  /// permutable.
  ///
  /// @param Node The node to check.
  static bool isTileableBandNode(isl::schedule_node Node);

  /// Check if this node is a band node we want to transform using pattern
  /// matching.
  ///
  /// We look for innermost band nodes where individual dimensions are marked as
  /// permutable. There is no restriction on the number of individual
  /// dimensions.
  ///
  /// @param Node The node to check.
  static bool isPMOptimizableBandNode(isl::schedule_node Node);

  /// Pre-vectorizes one scheduling dimension of a schedule band.
  ///
  /// prevectSchedBand splits out the dimension DimToVectorize, tiles it and
  /// sinks the resulting point loop.
  ///
  /// Example (DimToVectorize=0, VectorWidth=4):
  ///
  /// | Before transformation:
  /// |
  /// | A[i,j] -> [i,j]
  /// |
  /// | for (i = 0; i < 128; i++)
  /// |    for (j = 0; j < 128; j++)
  /// |      A(i,j);
  ///
  /// | After transformation:
  /// |
  /// | for (it = 0; it < 32; it+=1)
  /// |    for (j = 0; j < 128; j++)
  /// |      for (ip = 0; ip <= 3; ip++)
  /// |        A(4 * it + ip,j);
  ///
  /// The goal of this transformation is to create a trivially vectorizable
  /// loop.  This means a parallel loop at the innermost level that has a
  /// constant number of iterations corresponding to the target vector width.
  ///
  /// This transformation creates a loop at the innermost level. The loop has
  /// a constant number of iterations, if the number of loop iterations at
  /// DimToVectorize can be divided by VectorWidth. The default VectorWidth is
  /// currently constant and not yet target specific. This function does not
  /// reason about parallelism.
  static isl::schedule_node prevectSchedBand(isl::schedule_node Node,
                                             unsigned DimToVectorize,
                                             int VectorWidth);

  /// Apply additional optimizations on the bands in the schedule tree.
  ///
  /// We are looking for an innermost band node and apply the following
  /// transformations:
  ///
  ///  - Tile the band
  ///      - if the band is tileable
  ///      - if the band has more than one loop dimension
  ///
  ///  - Prevectorize the schedule of the band (or the point loop in case of
  ///    tiling).
  ///      - if vectorization is enabled
  ///
  /// @param Node The schedule node to (possibly) optimize.
  /// @param User A pointer to forward some use information
  ///        (currently unused).
  static isl_schedule_node *optimizeBand(isl_schedule_node *Node, void *User);

  /// Apply tiling optimizations on the bands in the schedule tree.
  ///
  /// @param Node        The schedule node to (possibly) optimize.
  /// @param IsInnermost Whether @p Node contains no other loops.
  static isl::schedule_node applyTileBandOpt(isl::schedule_node Node,
                                             bool IsInnermost);

  /// Distribute the innermost loop of a band over its statements.
  ///
  /// Time tiling of a stencil shifts the statements of a time step against
  /// each other and fuses them in the innermost point loop. The loop then runs
  /// each statement under a condition and carries the dependences between
  /// them, which keeps it from being vectorized. Run the innermost loop once
  /// for each group of statements instead, where statements that depend on
  /// each other form a group, if the groups can be ordered and none of them
  /// carries a dependence in the innermost loop. A loop that is parallel
  /// already is only distributed over statements that do not exchange any
  /// data within it.
  ///
  /// @param Node The innermost band to distribute, typically the point band of
  ///             a tiling.
  /// @param S    The SCoP.
  /// @param D    The dependences of the SCoP.
  /// @return The node at the position of @p Node.
  static isl::schedule_node distributeInnermostLoop(isl::schedule_node Node,
                                                    const Scop &S,
                                                    const Dependences *D);

  /// Apply prevectorization on the bands in the schedule tree.
  ///
  /// @param Node The schedule node to (possibly) prevectorize.
  static isl::schedule_node applyPrevectBandOpt(isl::schedule_node Node);
};

isl::schedule_node
ScheduleTreeOptimizer::isolateFullPartialTiles(isl::schedule_node Node,
                                               int VectorWidth) {
  if (Node.is_null())
    return {};
  assert(isl_schedule_node_get_type(Node.get()) == isl_schedule_node_band);
  Node = Node.child(0).child(0);
  isl::union_map SchedRelUMap = Node.get_prefix_schedule_relation();
  isl::union_set ScheduleRangeUSet = SchedRelUMap.range();
  isl::set ScheduleRange{ScheduleRangeUSet};
  isl::set IsolateDomain = getPartialTilePrefixes(ScheduleRange, VectorWidth);
  auto AtomicOption = getDimOptions(IsolateDomain.ctx(), "atomic");
  isl::union_set IsolateOption = getIsolateOptions(IsolateDomain, 1);
  Node = Node.parent().parent();
  isl::union_set Options = IsolateOption.unite(AtomicOption);
  if (Node.is_null())
    return {};
  isl::schedule_node_band Result =
      Node.as<isl::schedule_node_band>().set_ast_build_options(Options);
  return Result;
}

/// Separate the complete tiles of a tiled band from the partial ones.
///
/// The point loops of a complete tile run over the whole tile, so isolating
/// those tiles gives them constant loop bounds instead of the min() expressions
/// that a tiling of an iteration space which is not a multiple of the tile size
/// produces. The partial tiles are left to a single atomic copy of the loop
/// nest to keep the code growth bounded.
///
/// @param Node      The point band of the tiling, as returned by tileNode.
/// @param TileSizes The tile size of each tiled dimension.
/// @return          The point band of the modified tree.
static isl::schedule_node isolateCompleteTiles(isl::schedule_node Node,
                                               ArrayRef<int> TileSizes) {
  assert(isl_schedule_node_get_type(Node.get()) == isl_schedule_node_band &&
         "Expecting the point band that tileNode returned");

  // Below the point band, the prefix schedule covers the outer dimensions
  // followed by the tile and the point dimensions of this tiling.
  isl::union_set ScheduleRangeUSet =
      Node.child(0).get_prefix_schedule_relation().range();
  isl::set ScheduleRange{ScheduleRangeUSet};
  if (ScheduleRange.is_null())
    return Node;

  unsigned NumCompleteDims = TileSizes.size();
  if (IsolateCompleteTileDims > 0)
    NumCompleteDims =
        std::min<unsigned>(IsolateCompleteTileDims, TileSizes.size());

  isl::set CompleteTilePrefixes =
      getCompleteTilePrefixes(ScheduleRange, TileSizes, NumCompleteDims);
  if (CompleteTilePrefixes.is_null())
    return Node;

  isl::union_set Options =
      getIsolateOptions(CompleteTilePrefixes, TileSizes.size())
          .unite(getDimOptions(Node.ctx(), "atomic"));

  // The option describes the tile dimensions, so it belongs to the tile band,
  // which sits above the marker separating it from the point band.
  isl::schedule_node TileBand = Node.parent().parent();
  if (!TileBand.isa<isl::schedule_node_band>())
    return Node;

  TileBand =
      TileBand.as<isl::schedule_node_band>().set_ast_build_options(Options);
  if (TileBand.is_null())
    return Node;

  return TileBand.child(0).child(0);
}

struct InsertSimdMarkers final : ScheduleNodeRewriter<InsertSimdMarkers> {
  isl::schedule_node visitBand(isl::schedule_node_band Band) {
    isl::schedule_node Node = visitChildren(Band);

    // Only add SIMD markers to innermost bands.
    if (!Node.first_child().isa<isl::schedule_node_leaf>())
      return Node;

    isl::id LoopMarker = isl::id::alloc(Band.ctx(), "SIMD", nullptr);
    return Band.insert_mark(LoopMarker);
  }
};

isl::schedule_node ScheduleTreeOptimizer::prevectSchedBand(
    isl::schedule_node Node, unsigned DimToVectorize, int VectorWidth) {
  if (Node.is_null())
    return {};
  assert(isl_schedule_node_get_type(Node.get()) == isl_schedule_node_band);

  auto Space = isl::manage(isl_schedule_node_band_get_space(Node.get()));
  if (Space.is_null())
    return {};
  unsigned ScheduleDimensions = unsignedFromIslSize(Space.dim(isl::dim::set));
  assert(DimToVectorize < ScheduleDimensions);

  if (DimToVectorize > 0) {
    Node = isl::manage(
        isl_schedule_node_band_split(Node.release(), DimToVectorize));
    Node = Node.child(0);
  }
  if (DimToVectorize < ScheduleDimensions - 1)
    Node = isl::manage(isl_schedule_node_band_split(Node.release(), 1));
  Space = isl::manage(isl_schedule_node_band_get_space(Node.get()));
  auto Sizes = isl::multi_val::zero(Space);
  Sizes = Sizes.set_val(0, isl::val(Node.ctx(), VectorWidth));
  Node =
      isl::manage(isl_schedule_node_band_tile(Node.release(), Sizes.release()));
  Node = isolateFullPartialTiles(Node, VectorWidth);
  Node = Node.child(0);
  // Make sure the "trivially vectorizable loop" is not unrolled. Otherwise,
  // we will have troubles to match it in the backend.
  Node = Node.as<isl::schedule_node_band>().set_ast_build_options(
      isl::union_set(Node.ctx(), "{ unroll[x]: 1 = 0 }"));

  // Sink the inner loop into the smallest possible statements to make them
  // represent a single vector instruction if possible.
  Node = isl::manage(isl_schedule_node_band_sink(Node.release()));
  if (Node.is_null())
    return {};

  // Add SIMD markers to those vector statements.
  InsertSimdMarkers SimdMarkerInserter;
  Node = SimdMarkerInserter.visit(Node);

  if (!Node.is_null())
    PrevectOpts++;
  return Node.parent();
}

static bool isSimpleInnermostBand(const isl::schedule_node &Node) {
  assert(isl_schedule_node_get_type(Node.get()) == isl_schedule_node_band);
  assert(isl_schedule_node_n_children(Node.get()) == 1);

  auto ChildType = isl_schedule_node_get_type(Node.child(0).get());

  if (ChildType == isl_schedule_node_leaf)
    return true;

  if (ChildType != isl_schedule_node_sequence)
    return false;

  auto Sequence = Node.child(0);

  for (int c = 0, nc = isl_schedule_node_n_children(Sequence.get()); c < nc;
       ++c) {
    auto Child = Sequence.child(c);
    if (isl_schedule_node_get_type(Child.get()) != isl_schedule_node_filter)
      return false;
    if (isl_schedule_node_get_type(Child.child(0).get()) !=
        isl_schedule_node_leaf)
      return false;
  }
  return true;
}

/// Check if this node is a band node, which has only one child.
///
/// @param Node The node to check.
static bool isOneTimeParentBandNode(isl::schedule_node Node) {
  if (isl_schedule_node_get_type(Node.get()) != isl_schedule_node_band)
    return false;

  if (isl_schedule_node_n_children(Node.get()) != 1)
    return false;

  return true;
}

/// Check whether an outer band has a tileable child and a parameter-independent
/// schedule over a subtree without anchored nodes.
static bool isTileableOuterBand(isl::schedule_node Node) {
  auto Child = Node.child(0);
  if (Child.isa<isl::schedule_node_mark>()) {
    std::string Name = Child.as<isl::schedule_node_mark>().get_id().get_name();
    // Tile markers wrap an already tiled inner band. Point markers are not
    // accepted, so the tile band inserted by tileNode is not tiled again.
    if (Name != "1st level tiling - Tiles" &&
        Name != "2nd level tiling - Tiles" && Name != "Register tiling - Tiles")
      return false;
    Child = Child.child(0);
  }
  if (!Child.isa<isl::schedule_node_sequence>() &&
      !Child.isa<isl::schedule_node_set>() &&
      !Child.isa<isl::schedule_node_band>())
    return false;

  // isl cannot tile a band above an extension node, as inserted by the
  // optimization of matrix multiplications.
  if (isl_schedule_node_is_subtree_anchored(Node.get()) != isl_bool_false)
    return false;

  // If the schedule of the band depends on parameters, the statements in it are
  // typically shifted against each other by parametric offsets. The tile
  // boundaries of each statement then depend on the parameters modulo the tile
  // size, and the AST generator has to distinguish all these cases for every
  // loop nested in the band, which blows up the generated code.
  isl::union_map Partial = isl::union_map::from(
      Node.as<isl::schedule_node_band>().get_partial_schedule());
  isl::map_list Maps = Partial.get_map_list();
  isl::size NumMaps = Maps.size();
  if (NumMaps.is_error())
    return false;
  for (auto [i, Map] : llvm::enumerate(Maps)) {
    isl::size NumParams = Map.dim(isl::dim::param);
    if (NumParams.is_error() ||
        !Map.involves_dims(isl::dim::param, 0, unsignedFromIslSize(NumParams))
             .is_false())
      return false;
  }

  return true;
}

bool ScheduleTreeOptimizer::isTileableBandNode(isl::schedule_node Node) {
  if (!isOneTimeParentBandNode(Node))
    return false;

  if (!isl_schedule_node_band_get_permutable(Node.get()))
    return false;

  auto Space = isl::manage(isl_schedule_node_band_get_space(Node.get()));

  if (unsignedFromIslSize(Space.dim(isl::dim::set)) <= 1u)
    return false;

  if (isSimpleInnermostBand(Node))
    return true;

  return TileOuterBands && isTileableOuterBand(Node);
}

bool ScheduleTreeOptimizer::isPMOptimizableBandNode(isl::schedule_node Node) {
  if (!isOneTimeParentBandNode(Node))
    return false;

  return Node.child(0).isa<isl::schedule_node_leaf>();
}

/// Resolve the tile size of every dimension of the band @p Node.
static SmallVector<int, 4> resolveTileSizes(isl::schedule_node Node,
                                            ArrayRef<int> TileSizes,
                                            int DefaultTileSize) {
  SmallVector<int, 4> Sizes;
  isl::space Space = isl::manage(isl_schedule_node_band_get_space(Node.get()));
  for (unsigned i : rangeIslSize(0, Space.dim(isl::dim::set)))
    Sizes.push_back(i < TileSizes.size() ? TileSizes[i] : DefaultTileSize);
  return Sizes;
}

__isl_give isl::schedule_node
ScheduleTreeOptimizer::applyTileBandOpt(isl::schedule_node Node,
                                        bool IsInnermost) {
  if (FirstLevelTiling) {
    // Resolve the tile size of every dimension before tiling splits the band.
    SmallVector<int, 4> Sizes;
    if (IsolateCompleteTiles)
      Sizes = resolveTileSizes(Node, FirstLevelTileSizes,
                               FirstLevelDefaultTileSize);

    Node = tileNode(Node, "1st level tiling", FirstLevelTileSizes,
                    FirstLevelDefaultTileSize);
    FirstLevelTileOpts++;

    if (IsolateCompleteTiles)
      Node = isolateCompleteTiles(Node, Sizes);
  }

  if (SecondLevelTiling) {
    SmallVector<int, 4> Sizes;
    if (IsolateCompleteTiles2ndLevel)
      Sizes = resolveTileSizes(Node, SecondLevelTileSizes,
                               SecondLevelDefaultTileSize);
    Node = tileNode(Node, "2nd level tiling", SecondLevelTileSizes,
                    SecondLevelDefaultTileSize);
    SecondLevelTileOpts++;
    if (IsolateCompleteTiles2ndLevel)
      Node = isolateCompleteTiles(Node, Sizes);
  }

  // Register tiling unrolls the point loops, which would duplicate the loops
  // nested in them.
  if (RegisterTiling && IsInnermost) {
    SmallVector<int, 4> Sizes;
    if (IsolateCompleteRegisterTiles)
      Sizes =
          resolveTileSizes(Node, RegisterTileSizes, RegisterDefaultTileSize);
    Node =
        applyRegisterTiling(Node, RegisterTileSizes, RegisterDefaultTileSize);
    RegisterTileOpts++;
    if (IsolateCompleteRegisterTiles)
      Node = isolateCompleteTiles(Node, Sizes);
  }

  return Node;
}

isl::schedule_node ScheduleTreeOptimizer::distributeInnermostLoop(
    isl::schedule_node Node, const Scop &S, const Dependences *D) {
  // This runs within a quota of isl operations. A failed isl operation returns
  // a null object, which the following isl operations propagate; it is checked
  // where a result is used in a condition, iterated over or dereferenced, and
  // the band is left as it is then.
  if (Node.is_null() || !isSimpleInnermostBand(Node))
    return Node;

  isl::union_set Domain = Node.get_domain();
  isl::set_list DomainList = Domain.get_set_list();
  if (DomainList.is_null())
    return Node;
  DenseMap<const ScopStmt *, isl::set> StmtDomains;
  for (isl::set Set : DomainList) {
    auto *Stmt = static_cast<const ScopStmt *>(Set.get_tuple_id().get_user());
    if (!Stmt)
      return Node;
    StmtDomains[Stmt] = Set;
  }
  if (StmtDomains.size() < 2)
    return Node;

  // Number the statements of the band in the order of Scop::Stmts, so that the
  // result does not depend on the order in which isl lists them.
  SmallVector<isl::set, 8> Stmts;
  DenseMap<const ScopStmt *, unsigned> StmtIndex;
  for (const ScopStmt &Stmt : S) {
    auto It = StmtDomains.find(&Stmt);
    if (It == StmtDomains.end())
      continue;
    StmtIndex[&Stmt] = Stmts.size();
    Stmts.push_back(It->second);
  }
  unsigned NumStmts = Stmts.size();
  if (NumStmts != StmtDomains.size())
    return Node;

  isl::schedule_node_band Band = Node.as<isl::schedule_node_band>();
  isl::size NumMembers = Band.n_member();
  if (NumMembers.is_error())
    return Node;
  isl::schedule_node_band Inner = Band;
  if (unsigned(NumMembers) > 1)
    Inner = Band.split(unsigned(NumMembers) - 1)
                .child(0)
                .as<isl::schedule_node_band>();

  // The dependences between the instances that share the iterations of all
  // loops around the innermost one, split into those that the innermost loop
  // carries and those within one of its iterations.
  isl::union_map Deps = D->getDependences(
      Dependences::TYPE_RAW | Dependences::TYPE_WAR | Dependences::TYPE_WAW);
  Deps = Deps.intersect_domain(Domain).intersect_range(Domain);
  Deps = Deps.eq_at(Inner.get_prefix_schedule_multi_union_pw_aff());
  isl::union_map SameIteration = Deps.eq_at(Inner.get_partial_schedule());
  isl::union_map Carried = Deps.subtract(SameIteration);

  // The pairs of the indices of the source and target statements of the
  // dependences in UMap; false if an isl operation failed.
  using EdgeList = SmallVector<std::pair<unsigned, unsigned>, 16>;
  auto collectEdges = [&](const isl::union_map &UMap, EdgeList &Edges) {
    isl::map_list List = UMap.get_map_list();
    if (List.is_null())
      return false;
    for (isl::map Dep : List) {
      isl::boolean IsEmpty = Dep.is_empty();
      if (IsEmpty.is_error())
        return false;
      if (IsEmpty.is_true())
        continue;
      auto SrcIt = StmtIndex.find(static_cast<const ScopStmt *>(
          Dep.get_tuple_id(isl::dim::in).get_user()));
      auto DstIt = StmtIndex.find(static_cast<const ScopStmt *>(
          Dep.get_tuple_id(isl::dim::out).get_user()));
      if (SrcIt == StmtIndex.end() || DstIt == StmtIndex.end())
        return false;
      Edges.push_back({SrcIt->second, DstIt->second});
    }
    return true;
  };
  EdgeList DepEdges, CarriedEdges;
  if (!collectEdges(Deps, DepEdges) || !collectEdges(Carried, CarriedEdges))
    return Node;

  // If the fused loop is parallel already, only separate statements that do
  // not exchange any data within it, to keep the reuse between the others.
  if (CarriedEdges.empty() &&
      any_of(DepEdges, [](auto Edge) { return Edge.first != Edge.second; }))
    return Node;

  // Reaches[I][J] is set if statement J depends on statement I, possibly
  // through other statements. Statements that depend on each other form a
  // group.
  SmallVector<BitVector, 8> Reaches(NumStmts, BitVector(NumStmts));
  for (auto [Src, Dst] : DepEdges)
    Reaches[Src].set(Dst);
  for (unsigned K : seq(NumStmts))
    for (unsigned I : seq(NumStmts))
      if (Reaches[I][K])
        Reaches[I] |= Reaches[K];

  // The loop of every group must be parallel.
  for (auto [Src, Dst] : CarriedEdges)
    if (Reaches[Dst][Src])
      return Node;

  SmallVector<unsigned, 8> GroupOf(NumStmts);
  unsigned NumGroups = 0;
  for (unsigned I : seq(NumStmts)) {
    auto Earlier = find_if(
        seq(I), [&](unsigned J) { return Reaches[I][J] && Reaches[J][I]; });
    GroupOf[I] = Earlier != seq(I).end() ? GroupOf[*Earlier] : NumGroups++;
  }
  if (NumGroups < 2)
    return Node;

  // A group depends on more statements than every group it depends on, so
  // ordering by this number respects the dependences.
  SmallVector<unsigned, 8> Leader(NumGroups);
  for (unsigned Stmt : reverse(seq(NumStmts)))
    Leader[GroupOf[Stmt]] = Stmt;
  auto NumPredecessors = [&](unsigned Group) {
    return count_if(seq(NumStmts), [&](unsigned Pred) {
      return GroupOf[Pred] != Group && Reaches[Pred][Leader[Group]];
    });
  };
  SmallVector<unsigned, 8> Order = to_vector<8>(seq(NumGroups));
  stable_sort(Order, [&](unsigned A, unsigned B) {
    return NumPredecessors(A) < NumPredecessors(B);
  });

  isl::union_set_list Filters(Node.ctx(), NumGroups);
  for (unsigned Group : Order) {
    isl::union_set Filter = isl::union_set::empty(Node.ctx());
    for (unsigned Stmt : seq(NumStmts))
      if (GroupOf[Stmt] == Group)
        Filter = Filter.unite(Stmts[Stmt]);
    Filters = Filters.add(Filter);
  }

  isl::schedule_node Sequence = Inner.insert_sequence(Filters);
  if (Sequence.is_null())
    return Node;
  PointLoopDistributions++;
  return unsigned(NumMembers) > 1 ? Sequence.parent() : Sequence;
}

isl::schedule_node
ScheduleTreeOptimizer::applyPrevectBandOpt(isl::schedule_node Node) {
  auto Space = isl::manage(isl_schedule_node_band_get_space(Node.get()));
  if (Space.is_null())
    return {};
  int Dims = unsignedFromIslSize(Space.dim(isl::dim::set));

  for (int i = Dims - 1; i >= 0; i--)
    if (Node.as<isl::schedule_node_band>().member_get_coincident(i)) {
      Node = prevectSchedBand(Node, i, PrevectorWidth);
      break;
    }

  return Node;
}

__isl_give isl_schedule_node *
ScheduleTreeOptimizer::optimizeBand(__isl_take isl_schedule_node *NodeArg,
                                    void *User) {
  const OptimizerAdditionalInfoTy *OAI =
      static_cast<const OptimizerAdditionalInfoTy *>(User);
  assert(OAI && "Expecting optimization options");

  isl::schedule_node Node = isl::manage(NodeArg);

  if (OAI->PatternOpts && isPMOptimizableBandNode(Node)) {
    isl::schedule_node PatternOptimizedSchedule =
        tryOptimizeMatMulPattern(Node, OAI->TTI, OAI->D);
    if (!PatternOptimizedSchedule.is_null()) {
      MatMulOpts++;
      OAI->DepsChanged = true;
      return PatternOptimizedSchedule.release();
    }
  }

  if (!isTileableBandNode(Node))
    return Node.release();

  bool IsInnermost = isSimpleInnermostBand(Node);
  if (OAI->Postopts)
    Node = applyTileBandOpt(Node, IsInnermost);

  // Prevectorization strip-mines a parallel point loop and register tiling
  // unrolls the point loops, leave those to them.
  if (OAI->Postopts && DistributePointLoops && !OAI->Prevect &&
      !RegisterTiling) {
    isl::schedule_node Distributed;
    {
      IslQuotaScope MaxScope = OAI->MaxOpGuard.enter();
      Distributed = distributeInnermostLoop(Node, OAI->S, OAI->D);
      // Leave the band as it is if the analysis exceeds the quota. Also reset
      // the error: if no other quota scope follows, runIslScheduleOptimizer
      // would otherwise see it and discard all optimizations of the SCoP.
      if (OAI->MaxOpGuard.hasQuotaExceeded()) {
        Distributed = {};
        isl_ctx_reset_error(Node.ctx().get());
      }
    }
    if (!Distributed.is_null())
      Node = Distributed;
  }

  if (OAI->Prevect && IsInnermost) {
    IslQuotaScope MaxScope = OAI->MaxOpGuard.enter();

    // FIXME: Prevectorization requirements are different from those checked by
    // isTileableBandNode.
    Node = applyPrevectBandOpt(Node);

    if (OAI->MaxOpGuard.hasQuotaExceeded() || Node.is_null())
      return (isl::schedule_node()).release();
  }

  return Node.release();
}

isl::schedule
ScheduleTreeOptimizer::optimizeSchedule(isl::schedule Schedule,
                                        const OptimizerAdditionalInfoTy *OAI) {
  auto Root = Schedule.get_root();
  Root = optimizeScheduleNode(Root, OAI);
  return Root.get_schedule();
}

isl::schedule_node ScheduleTreeOptimizer::optimizeScheduleNode(
    isl::schedule_node Node, const OptimizerAdditionalInfoTy *OAI) {
  Node = isl::manage(isl_schedule_node_map_descendant_bottom_up(
      Node.release(), optimizeBand,
      const_cast<void *>(static_cast<const void *>(OAI))));
  return Node;
}

bool ScheduleTreeOptimizer::isProfitableSchedule(Scop &S,
                                                 isl::schedule NewSchedule) {
  // To understand if the schedule has been optimized we check if the schedule
  // has changed at all.
  // TODO: We can improve this by tracking if any necessarily beneficial
  // transformations have been performed. This can e.g. be tiling, loop
  // interchange, or ...) We can track this either at the place where the
  // transformation has been performed or, in case of automatic ILP based
  // optimizations, by comparing (yet to be defined) performance metrics
  // before/after the scheduling optimizer
  // (e.g., #stride-one accesses)
  // FIXME: A schedule tree whose union_map-conversion is identical to the
  // original schedule map may still allow for parallelization, i.e. can still
  // be profitable.
  auto NewScheduleMap = NewSchedule.get_map();
  auto OldSchedule = S.getSchedule();
  assert(!OldSchedule.is_null() &&
         "Only IslScheduleOptimizer can insert extension nodes "
         "that make Scop::getSchedule() return nullptr.");
  bool changed = !OldSchedule.is_equal(NewScheduleMap);
  return changed;
}

#ifndef NDEBUG
static void printSchedule(llvm::raw_ostream &OS, const isl::schedule &Schedule,
                          StringRef Desc) {
  isl::ctx Ctx = Schedule.ctx();
  isl_printer *P = isl_printer_to_str(Ctx.get());
  P = isl_printer_set_yaml_style(P, ISL_YAML_STYLE_BLOCK);
  P = isl_printer_print_schedule(P, Schedule.get());
  char *Str = isl_printer_get_str(P);
  OS << Desc << ": \n" << Str << "\n";
  free(Str);
  isl_printer_free(P);
}
#endif

/// Return whether the dependence distances of @p Map, which relates instances
/// of the same statement, are bounded.
static bool hasBoundedDistances(const isl::map &Map) {
  isl::set Deltas = Map.deltas();
  return !Deltas.is_null() && Deltas.is_bounded().is_true();
}

/// Undo the simplification of the proximity dependences of a statement on
/// itself where it made their distances unbounded.
///
/// The scheduler looks for schedule rows that bound the distance of every
/// proximity dependence. If the simplification drops the constraints of the
/// domain that bound the distance of a dependence, such as a value that is
/// read by all later iterations of a loop, then every row that advances along
/// that loop has an unbounded distance, and the scheduler falls back to
/// carrying dependences one row at a time instead of forming a permutable
/// band.
///
/// @param Simplified The simplified proximity dependences.
/// @param Exact      The proximity dependences before simplification.
static isl::union_map keepBoundedDistances(const isl::union_map &Simplified,
                                           const isl::union_map &Exact) {
  isl::union_map Result = isl::union_map::empty(Simplified.ctx());
  for (isl::map Map : Simplified.get_map_list()) {
    isl::space Space = Map.get_space();
    if (Space.domain().is_equal(Space.range()) && !hasBoundedDistances(Map)) {
      // Only add the constraints that bound the distances before the
      // simplification rather than restoring all constraints of the exact
      // dependence: preferably the hull of the exact distances, which is a
      // single convex set, otherwise the exact distances themselves.
      isl::set ExactDeltas = Exact.extract_map(Space).deltas();
      isl::map Bounded = Map.intersect(ExactDeltas.simple_hull().translation());
      if (!hasBoundedDistances(Bounded))
        Bounded = Map.intersect(ExactDeltas.translation());
      if (hasBoundedDistances(Bounded))
        Map = Bounded;
    }
    Result = Result.unite(isl::union_map(Map));
  }
  return Result;
}

/// Collect statistics for the schedule tree.
///
/// @param Schedule The schedule tree to analyze. If not a schedule tree it is
/// ignored.
/// @param Version  The version of the schedule tree that is analyzed.
///                 0 for the original schedule tree before any transformation.
///                 1 for the schedule tree after isl's rescheduling.
///                 2 for the schedule tree after optimizations are applied
///                 (tiling, pattern matching)
static void walkScheduleTreeForStatistics(isl::schedule Schedule, int Version) {
  auto Root = Schedule.get_root();
  if (Root.is_null())
    return;

  isl_schedule_node_foreach_descendant_top_down(
      Root.get(),
      [](__isl_keep isl_schedule_node *nodeptr, void *user) -> isl_bool {
        isl::schedule_node Node = isl::manage_copy(nodeptr);
        int Version = *static_cast<int *>(user);

        switch (isl_schedule_node_get_type(Node.get())) {
        case isl_schedule_node_band: {
          NumBands[Version]++;
          if (isl_schedule_node_band_get_permutable(Node.get()) ==
              isl_bool_true)
            NumPermutable[Version]++;

          int CountMembers = isl_schedule_node_band_n_member(Node.get());
          NumBandMembers[Version] += CountMembers;
          for (int i = 0; i < CountMembers; i += 1) {
            if (Node.as<isl::schedule_node_band>().member_get_coincident(i))
              NumCoincident[Version]++;
          }
          break;
        }

        case isl_schedule_node_filter:
          NumFilters[Version]++;
          break;

        case isl_schedule_node_extension:
          NumExtension[Version]++;
          break;

        default:
          break;
        }

        return isl_bool_true;
      },
      &Version);
}

static void runIslScheduleOptimizerImpl(
    Scop &S,
    function_ref<const Dependences &(Dependences::AnalysisLevel)> GetDeps,
    TargetTransformInfo *TTI, OptimizationRemarkEmitter *ORE,
    isl::schedule &LastSchedule, bool &DepsChanged) {
  // Skip empty SCoPs but still allow code generation as it will delete the
  // loops present but not needed.
  if (S.getSize() == 0) {
    S.markAsOptimized();
    return;
  }

  ScopsProcessed++;

  // Schedule without optimizations.
  isl::schedule Schedule = S.getScheduleTree();
  walkScheduleTreeForStatistics(S.getScheduleTree(), 0);
  POLLY_DEBUG(printSchedule(dbgs(), Schedule, "Original schedule tree"));

  bool HasUserTransformation = false;
  if (PragmaBasedOpts) {
    isl::schedule ManuallyTransformed = applyManualTransformations(
        &S, Schedule, GetDeps(Dependences::AL_Statement), ORE);
    if (ManuallyTransformed.is_null()) {
      POLLY_DEBUG(dbgs() << "Error during manual optimization\n");
      return;
    }

    if (ManuallyTransformed.get() != Schedule.get()) {
      // User transformations have precedence over other transformations.
      HasUserTransformation = true;
      Schedule = std::move(ManuallyTransformed);
      POLLY_DEBUG(
          printSchedule(dbgs(), Schedule, "After manual transformations"));
    }
  }

  // Only continue if either manual transformations have been applied or we are
  // allowed to apply heuristics.
  // TODO: Detect disabled heuristics and no user-directed transformation
  // metadata earlier in ScopDetection.
  if (!HasUserTransformation && S.hasDisableHeuristicsHint()) {
    POLLY_DEBUG(dbgs() << "Heuristic optimizations disabled by metadata\n");
    return;
  }

  // Get dependency analysis.
  const Dependences &D = GetDeps(Dependences::AL_Statement);
  if (D.getSharedIslCtx() != S.getSharedIslCtx()) {
    POLLY_DEBUG(dbgs() << "DependenceInfo for another SCoP/isl_ctx\n");
    return;
  }
  if (!D.hasValidDependences()) {
    POLLY_DEBUG(dbgs() << "Dependency information not available\n");
    return;
  }

  isl_ctx *Ctx = S.getIslCtx().get();
  IslMaxOperationsGuard MaxOpGuard(Ctx, ScheduleComputeOut,
                                   /*AutoEnter=*/false);

  // Apply ISL's algorithm only if not overridden by the user. Note that
  // post-rescheduling optimizations (tiling, pattern-based, prevectorization)
  // rely on the coincidence/permutable annotations on schedule tree bands that
  // are added by the rescheduling analyzer. Therefore, disabling the
  // rescheduler implicitly also disables these optimizations.
  if (!EnableReschedule) {
    POLLY_DEBUG(dbgs() << "Skipping rescheduling due to command line option\n");
  } else if (HasUserTransformation) {
    POLLY_DEBUG(
        dbgs() << "Skipping rescheduling due to manual transformation\n");
  } else {
    // Build input data.
    int ValidityKinds =
        Dependences::TYPE_RAW | Dependences::TYPE_WAR | Dependences::TYPE_WAW;
    int ProximityKinds;

    if (OptimizeDeps == "all")
      ProximityKinds =
          Dependences::TYPE_RAW | Dependences::TYPE_WAR | Dependences::TYPE_WAW;
    else if (OptimizeDeps == "raw")
      ProximityKinds = Dependences::TYPE_RAW;
    else {
      errs() << "Do not know how to optimize for '" << OptimizeDeps << "'"
             << " Falling back to optimizing all dependences.\n";
      ProximityKinds =
          Dependences::TYPE_RAW | Dependences::TYPE_WAR | Dependences::TYPE_WAW;
    }

    isl::union_set Domain = S.getDomains();

    if (Domain.is_null())
      return;

    isl::union_map Validity = D.getDependences(ValidityKinds);
    isl::union_map Proximity = D.getDependences(ProximityKinds);

    // Simplify the dependences by removing the constraints introduced by the
    // domains. This can speed up the scheduling time significantly, as large
    // constant coefficients will be removed from the dependences. The
    // introduction of some additional dependences reduces the possible
    // transformations, but in most cases, such transformation do not seem to be
    // interesting anyway. In some cases this option may stop the scheduler to
    // find any schedule.
    if (SimplifyDeps == "yes") {
      isl::union_map ExactProximity = Proximity;
      Validity = Validity.gist_domain(Domain);
      Validity = Validity.gist_range(Domain);
      Proximity = Proximity.gist_domain(Domain);
      Proximity = Proximity.gist_range(Domain);
      Proximity = keepBoundedDistances(Proximity, ExactProximity);
    } else if (SimplifyDeps != "no") {
      errs()
          << "warning: Option -polly-opt-simplify-deps should either be 'yes' "
             "or 'no'. Falling back to default: 'yes'\n";
    }

    POLLY_DEBUG(dbgs() << "\n\nCompute schedule from: ");
    POLLY_DEBUG(dbgs() << "Domain := " << Domain << ";\n");
    POLLY_DEBUG(dbgs() << "Proximity := " << Proximity << ";\n");
    POLLY_DEBUG(dbgs() << "Validity := " << Validity << ";\n");

    int IslMaximizeBands;
    if (MaximizeBandDepth == "yes") {
      IslMaximizeBands = 1;
    } else if (MaximizeBandDepth == "no") {
      IslMaximizeBands = 0;
    } else {
      errs()
          << "warning: Option -polly-opt-maximize-bands should either be 'yes'"
             " or 'no'. Falling back to default: 'yes'\n";
      IslMaximizeBands = 1;
    }

    int IslOuterCoincidence;
    if (OuterCoincidence == "yes") {
      IslOuterCoincidence = 1;
    } else if (OuterCoincidence == "no") {
      IslOuterCoincidence = 0;
    } else {
      errs() << "warning: Option -polly-opt-outer-coincidence should either be "
                "'yes' or 'no'. Falling back to default: 'no'\n";
      IslOuterCoincidence = 0;
    }

    isl_options_set_schedule_outer_coincidence(Ctx, IslOuterCoincidence);
    isl_options_set_schedule_maximize_band_depth(Ctx, IslMaximizeBands);
    isl_options_set_schedule_max_constant_term(Ctx, MaxConstantTerm);
    isl_options_set_schedule_max_coefficient(Ctx, MaxCoefficient);
    isl_options_set_tile_scale_tile_loops(Ctx, 0);

    auto OnErrorStatus = isl_options_get_on_error(Ctx);
    isl_options_set_on_error(Ctx, ISL_ON_ERROR_CONTINUE);

    auto SC = isl::schedule_constraints::on_domain(Domain);
    SC = SC.set_proximity(Proximity);
    SC = SC.set_validity(Validity);
    SC = SC.set_coincidence(Validity);

    {
      IslQuotaScope MaxOpScope = MaxOpGuard.enter();
      Schedule = SC.compute_schedule();
    }

    isl_options_set_on_error(Ctx, OnErrorStatus);

    if (!Schedule.is_null())
      ScopsRescheduled++;
    POLLY_DEBUG(printSchedule(dbgs(), Schedule, "After rescheduling"));
  }

  walkScheduleTreeForStatistics(Schedule, 1);

  if (GreedyFusion && !Schedule.is_null()) {
    isl::union_map Validity = D.getDependences(
        Dependences::TYPE_RAW | Dependences::TYPE_WAR | Dependences::TYPE_WAW);
    Schedule = applyGreedyFusion(Schedule, Validity);
    assert(!Schedule.is_null());
  }

  // Apply post-rescheduling optimizations (if enabled) and/or prevectorization.
  const OptimizerAdditionalInfoTy OAI = {
      TTI,
      const_cast<Dependences *>(&D),
      S,
      /*PatternOpts=*/!HasUserTransformation && PMBasedOpts,
      /*Postopts=*/!HasUserTransformation && EnablePostopts,
      /*Prevect=*/PollyVectorizerChoice != VECTORIZER_NONE,
      DepsChanged,
      MaxOpGuard};
  if (!Schedule.is_null() && (OAI.PatternOpts || OAI.Postopts || OAI.Prevect)) {
    Schedule = ScheduleTreeOptimizer::optimizeSchedule(Schedule, &OAI);
    Schedule = hoistExtensionNodes(Schedule);
    POLLY_DEBUG(printSchedule(dbgs(), Schedule, "After post-optimizations"));
    walkScheduleTreeForStatistics(Schedule, 2);
  }

  // Check for why any computation could have failed
  if (MaxOpGuard.hasQuotaExceeded()) {
    POLLY_DEBUG(dbgs() << "Schedule optimizer calculation exceeds ISL quota\n");
    return;
  } else if (isl_ctx_last_error(Ctx) != isl_error_none) {
    POLLY_DEBUG({
      const char *File = isl_ctx_last_error_file(Ctx);
      int Line = isl_ctx_last_error_line(Ctx);
      const char *Msg = isl_ctx_last_error_msg(Ctx);
      dbgs() << "ISL reported an error during the computation of a new "
                "schedule at "
             << File << ":" << Line << ": " << Msg;
    });
    isl_ctx_reset_error(Ctx);
    return;
  } else if (Schedule.is_null()) {
    POLLY_DEBUG(dbgs() << "Schedule optimizer did not compute a new schedule "
                          "for unknown reasons\n");
    return;
  }

  // Skip profitability check if user transformation(s) have been applied.
  if (!HasUserTransformation &&
      !ScheduleTreeOptimizer::isProfitableSchedule(S, Schedule))
    return;

  auto ScopStats = S.getStatistics();
  ScopsOptimized++;
  NumAffineLoopsOptimized += ScopStats.NumAffineLoops;
  NumBoxedLoopsOptimized += ScopStats.NumBoxedLoops;
  LastSchedule = Schedule;

  S.setScheduleTree(Schedule);
  S.markAsOptimized();

  if (OptimizedScops)
    errs() << S;
}

static void runScheduleOptimizerPrinter(raw_ostream &OS,
                                        isl::schedule LastSchedule) {
  isl_printer *p;
  char *ScheduleStr;

  OS << "Calculated schedule:\n";

  if (LastSchedule.is_null()) {
    OS << "n/a\n";
    return;
  }

  p = isl_printer_to_str(LastSchedule.ctx().get());
  p = isl_printer_set_yaml_style(p, ISL_YAML_STYLE_BLOCK);
  p = isl_printer_print_schedule(p, LastSchedule.get());
  ScheduleStr = isl_printer_get_str(p);
  isl_printer_free(p);

  OS << ScheduleStr << "\n";

  free(ScheduleStr);
}

} // namespace

void polly::runIslScheduleOptimizer(Scop &S, TargetTransformInfo *TTI,
                                    DependenceAnalysis::Result &Deps) {
  auto GetDeps = [&Deps](Dependences::AnalysisLevel) -> const Dependences & {
    return Deps.getDependences(Dependences::AL_Statement);
  };
  OptimizationRemarkEmitter ORE(&S.getFunction());
  isl::schedule LastSchedule;
  bool DepsChanged = false;
  runIslScheduleOptimizerImpl(S, GetDeps, TTI, &ORE, LastSchedule, DepsChanged);
  if (DepsChanged)
    Deps.abandonDependences();

  if (PollyPrintOptIsl) {
    outs()
        << "Printing analysis 'Polly - Optimize schedule of SCoP' for region: '"
        << S.getName() << "' in function '" << S.getFunction().getName()
        << "':\n";
    runScheduleOptimizerPrinter(outs(), LastSchedule);
  }
}
