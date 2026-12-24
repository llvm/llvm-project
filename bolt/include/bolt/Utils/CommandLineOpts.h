//===- bolt/Utils/CommandLineOpts.h - BOLT CLI options ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// BOLT CLI options
//
//===----------------------------------------------------------------------===//

#ifndef BOLT_UTILS_COMMAND_LINE_OPTS_H
#define BOLT_UTILS_COMMAND_LINE_OPTS_H

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/LibraryOptionsContext.h"

namespace llvm {
namespace bolt {
class BinaryFunction;
}
} // namespace llvm

namespace opts {

enum HeatmapModeKind {
  HM_None = 0,
  HM_Exclusive, // llvm-bolt-heatmap
  HM_Optional   // perf2bolt --heatmap
};

/// Strategy used to partition blocks into fragments.
enum SplitFunctionsStrategy : char {
  /// Split each function into a hot and cold fragment using profiling
  /// information.
  Profile2 = 0,
  /// Split each function into a hot, warm, and cold fragment using
  /// profiling information.
  CDSplit,
  /// Split each function into a hot and cold fragment at a randomly chosen
  /// split point (ignoring any available profiling information).
  Random2,
  /// Split each function into N fragments at a randomly chosen split points
  /// (ignoring any available profiling information).
  RandomN,
  /// Split all basic blocks of each function into fragments such that each
  /// fragment contains exactly a single basic block.
  All
};

/// A bucket size and how it was spelled on the command line, so output can
/// echo "64K" rather than reformatting the value.
struct HeatmapBlockSize {
  unsigned Value = 0;
  std::string Spec;
};
using HeatmapBlockSizes = std::vector<HeatmapBlockSize>;
struct HeatmapBlockSpecParser : public llvm::cl::parser<HeatmapBlockSizes> {
  explicit HeatmapBlockSpecParser(llvm::cl::Option &O)
      : llvm::cl::parser<HeatmapBlockSizes>(O) {}
  // Return true on error.
  bool parse(llvm::cl::Option &O, llvm::StringRef ArgName, llvm::StringRef Arg,
             HeatmapBlockSizes &Val);
};

extern HeatmapModeKind HeatmapMode;
extern bool BinaryAnalysisMode;

extern llvm::cl::OptionCategory BoltCategory;
extern llvm::cl::OptionCategory BoltDiffCategory;
extern llvm::cl::OptionCategory BoltOptCategory;
extern llvm::cl::OptionCategory BoltRelocCategory;
extern llvm::cl::OptionCategory BoltOutputCategory;
extern llvm::cl::OptionCategory AggregatorCategory;
extern llvm::cl::OptionCategory BoltInstrCategory;
extern llvm::cl::OptionCategory HeatmapCategory;
extern llvm::cl::OptionCategory BinaryAnalysisCategory;

extern llvm::cl::opt<unsigned> AlignText;
extern llvm::cl::opt<unsigned> AlignFunctions;
extern llvm::cl::opt<bool> AlignBlocks;
extern llvm::cl::opt<unsigned> AlignBlocksMinSize;
extern llvm::cl::opt<unsigned> AlignBlocksThreshold;
extern llvm::cl::opt<unsigned> AlignFunctionsMaxBytes;
extern llvm::cl::opt<unsigned> BlockAlignment;
extern llvm::cl::opt<bool> PreserveBlocksAlignment;
extern llvm::cl::opt<bool> UseCompactAligner;
extern llvm::cl::opt<bool> X86AlignBranchBoundaryHotOnly;
extern llvm::cl::opt<bool> AggregateOnly;
extern llvm::cl::opt<bool> ArmSPE;
extern llvm::cl::opt<unsigned> BucketsPerLine;
extern llvm::cl::opt<bool> CloneConstantIsland;
extern llvm::cl::opt<bool> CompactCodeModel;
extern llvm::cl::opt<bool> DiffOnly;
extern llvm::cl::opt<bool> EnableBAT;
extern llvm::cl::opt<bool> EqualizeBBCounts;
extern llvm::cl::opt<bool> ForcePatch;
extern llvm::cl::opt<bool> RemoveSymtab;
extern llvm::cl::opt<unsigned> ExecutionCountThreshold;
extern llvm::cl::opt<HeatmapBlockSizes, false, HeatmapBlockSpecParser>
    HeatmapBlock;
extern llvm::cl::opt<unsigned long long> HeatmapMaxAddress;
extern llvm::cl::opt<unsigned long long> HeatmapMinAddress;
extern llvm::cl::opt<int> HeatmapCdfPct;
extern llvm::cl::opt<bool> HeatmapPrintMappings;
extern llvm::cl::opt<std::string> HeatmapOutput;
extern llvm::cl::opt<bool> HotData;
extern llvm::cl::opt<bool> HotFunctionsAtEnd;
extern llvm::cl::opt<bool> HotText;
extern llvm::cl::opt<bool> Hugify;
extern llvm::cl::opt<bool> HugifyAllText;
extern llvm::cl::opt<bool> Instrument;
// LEGACY-HEADER-TO-REMOVE
// Option to force legacy profile headers to be emitted.
extern llvm::cl::opt<bool> LegacyProfileHeaders;
extern llvm::cl::opt<std::string> OutputFilename;
extern llvm::cl::list<std::string> PerfData;
extern llvm::cl::opt<bool> PrintCacheMetrics;
extern llvm::cl::opt<bool> PrintSections;
extern llvm::cl::opt<bool> UpdateBranchProtection;
extern llvm::cl::opt<SplitFunctionsStrategy> SplitStrategy;

// The format to use with -o in aggregation mode (perf2bolt)
enum ProfileFormatKind { PF_Fdata, PF_YAML, PF_PreAgg, PF_PerfScript };

extern llvm::cl::opt<ProfileFormatKind> ProfileFormat;
extern llvm::cl::list<std::string> ReorderData;
extern llvm::cl::opt<bool> ShowDensity;
extern llvm::cl::opt<bool> SplitEH;
extern llvm::cl::opt<bool> StrictMode;
extern llvm::cl::opt<bool> TimeOpts;
extern llvm::cl::opt<bool> UseOldText;
extern llvm::cl::opt<bool> UpdateDebugSections;

// The default verbosity level (0) is pretty terse, level 1 is fairly
// verbose and usually prints some informational message for every
// function processed.  Level 2 is for the noisiest of messages and
// often prints a message per basic block.
// Error messages should never be suppressed by the verbosity level.
// Only warnings and info messages should be affected.
//
// The rationale behind stream usage is as follows:
// outs() for info and debugging controlled by command line flags.
// errs() for errors and warnings.
// dbgs() for output within DEBUG().
extern llvm::cl::opt<unsigned> Verbosity;

// Option to control whether liveness analysis should be used by
// FixupBranches and LongJmpPass. Needed for branch inversion on AArch64.
extern llvm::cl::opt<bool> FixBranchesWithLiveness;

/// Return true if we should process all functions in the binary.
bool processAllFunctions();

/// Return true if we should dump dot graphs for the given function.
bool shouldDumpDot(const llvm::bolt::BinaryFunction &Function);

/// Bitmask representing a subset of possible gadget kinds.
enum GadgetKindBitmask : unsigned {
  /// Scan for unprotected backward control-flow (return instructions).
  GS_PTRAUTH_RETURN_TARGETS = (1 << 0),
  /// Scan for tail calls performed with untrusted link register.
  GS_PTRAUTH_TAIL_CALLS = (1 << 1),
  /// Scan for unprotected forward control-flow (branch and call instructions).
  GS_PTRAUTH_BRANCH_AND_CALL_TARGETS = (1 << 2),
  /// Scan for signing oracles.
  GS_PTRAUTH_SIGN_ORACLES = (1 << 3),
  /// Scan for authentication oracles.
  GS_PTRAUTH_AUTH_ORACLES = (1 << 4),

  /// Scan for all Pointer Authentication issues.
  GS_PTRAUTH_ALL_MASK = GS_PTRAUTH_RETURN_TARGETS | GS_PTRAUTH_TAIL_CALLS |
                        GS_PTRAUTH_BRANCH_AND_CALL_TARGETS |
                        GS_PTRAUTH_SIGN_ORACLES | GS_PTRAUTH_AUTH_ORACLES,

  /// Run all implemented scanners.
  GS_ALL_MASK = GS_PTRAUTH_ALL_MASK,
};

/// Library options (options of LLVM libraries declared in TableGen, such as
/// -x86-align-branch) parsed from the BOLT command line. They are only
/// recognized by cl::parseCommandLineOptions taking a context, and are read
/// by the MC layer through MCTargetOptions::LibraryOptions.
extern llvm::cl::LibraryOptionsContext LibraryOptionsCtx;

} // namespace opts

namespace llvm {
namespace bolt {
extern const char *BoltRevision;
}
} // namespace llvm

#endif
