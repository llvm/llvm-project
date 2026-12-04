//===- RegionInfoImpl.h - SESE region detection analysis --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Detects single entry single exit regions in the control flow graph.
//===----------------------------------------------------------------------===//

#ifndef LLVM_ANALYSIS_REGIONINFOIMPL_H
#define LLVM_ANALYSIS_REGIONINFOIMPL_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/GraphTraits.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/RegionInfo.h"
#include "llvm/Analysis/RegionIterator.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include <algorithm>
#include <cassert>
#include <iterator>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#define DEBUG_TYPE "region"

namespace llvm {
class raw_ostream;

//===----------------------------------------------------------------------===//
/// RegionBase Implementation
template <class Tr>
RegionBase<Tr>::RegionBase(BlockT *Entry, BlockT *Exit,
                           typename Tr::RegionInfoT *RInfo, DomTreeT *dt,
                           RegionT *Parent)
    : RegionNodeBase<Tr>(Parent, Entry, 1), RI(RInfo), DT(dt), exit(Exit) {}

template <class Tr>
RegionBase<Tr>::~RegionBase() {
  // Only clean the cache for this Region. Caches of child Regions will be
  // cleaned when the child Regions are deleted.
  BBNodeMap.clear();
}

template <class Tr>
void RegionBase<Tr>::replaceEntry(BlockT *BB) {
  this->entry.setPointer(BB);
}

template <class Tr>
void RegionBase<Tr>::replaceExit(BlockT *BB) {
  assert(exit && "No exit to replace!");
  exit = BB;
}

template <class Tr>
void RegionBase<Tr>::replaceEntryRecursive(BlockT *NewEntry) {
  std::vector<RegionT *> RegionQueue;
  BlockT *OldEntry = getEntry();

  RegionQueue.push_back(static_cast<RegionT *>(this));
  while (!RegionQueue.empty()) {
    RegionT *R = RegionQueue.back();
    RegionQueue.pop_back();

    R->replaceEntry(NewEntry);
    for (std::unique_ptr<RegionT> &Child : *R) {
      if (Child->getEntry() == OldEntry)
        RegionQueue.push_back(Child.get());
    }
  }
}

template <class Tr>
void RegionBase<Tr>::replaceExitRecursive(BlockT *NewExit) {
  std::vector<RegionT *> RegionQueue;
  BlockT *OldExit = getExit();

  RegionQueue.push_back(static_cast<RegionT *>(this));
  while (!RegionQueue.empty()) {
    RegionT *R = RegionQueue.back();
    RegionQueue.pop_back();

    R->replaceExit(NewExit);
    for (std::unique_ptr<RegionT> &Child : *R) {
      if (Child->getExit() == OldExit)
        RegionQueue.push_back(Child.get());
    }
  }
}

template <class Tr>
bool RegionBase<Tr>::contains(const BlockT *B) const {
  BlockT *BB = const_cast<BlockT *>(B);

  if (!DT->getNode(BB))
    return false;

  BlockT *entry = getEntry(), *exit = getExit();

  // Toplevel region.
  if (!exit)
    return true;

  return (DT->dominates(entry, BB) &&
          !(DT->dominates(exit, BB) && DT->dominates(entry, exit)));
}

template <class Tr>
bool RegionBase<Tr>::contains(const LoopT *L) const {
  // BBs that are not part of any loop are element of the Loop
  // described by the NULL pointer. This loop is not part of any region,
  // except if the region describes the whole function.
  if (!L)
    return getExit() == nullptr;

  if (!contains(L->getHeader()))
    return false;

  SmallVector<BlockT *, 8> ExitingBlocks;
  L->getExitingBlocks(ExitingBlocks);

  for (BlockT *BB : ExitingBlocks) {
    if (!contains(BB))
      return false;
  }

  return true;
}

template <class Tr>
typename Tr::LoopT *RegionBase<Tr>::outermostLoopInRegion(LoopT *L) const {
  if (!contains(L))
    return nullptr;

  while (L && contains(L->getParentLoop())) {
    L = L->getParentLoop();
  }

  return L;
}

template <class Tr>
typename Tr::LoopT *RegionBase<Tr>::outermostLoopInRegion(LoopInfoT *LI,
                                                          BlockT *BB) const {
  assert(LI && BB && "LI and BB cannot be null!");
  LoopT *L = LI->getLoopFor(BB);
  return outermostLoopInRegion(L);
}

template <class Tr>
typename RegionBase<Tr>::BlockT *RegionBase<Tr>::getEnteringBlock() const {
  auto isEnteringBlock = [&](BlockT *Pred, bool AllowRepeats) -> BlockT * {
    assert(!AllowRepeats && "Unexpected parameter value.");
    return DT->getNode(Pred) && !contains(Pred) ? Pred : nullptr;
  };
  return find_singleton<BlockT>(llvm::inverse_children<BlockT *>(getEntry()),
                                isEnteringBlock);
}

template <class Tr>
bool RegionBase<Tr>::getExitingBlocks(
    SmallVectorImpl<BlockT *> &Exitings) const {
  bool CoverAll = true;

  if (!exit)
    return CoverAll;

  for (BlockT *Pred : llvm::inverse_children<BlockT *>(exit)) {
    if (contains(Pred)) {
      Exitings.push_back(Pred);
      continue;
    }

    CoverAll = false;
  }

  return CoverAll;
}

template <class Tr>
typename RegionBase<Tr>::BlockT *RegionBase<Tr>::getExitingBlock() const {
  BlockT *exit = getExit();
  if (!exit)
    return nullptr;

  auto isContained = [&](BlockT *Pred, bool AllowRepeats) -> BlockT * {
    assert(!AllowRepeats && "Unexpected parameter value.");
    return contains(Pred) ? Pred : nullptr;
  };
  return find_singleton<BlockT>(llvm::inverse_children<BlockT *>(exit),
                                isContained);
}

template <class Tr>
bool RegionBase<Tr>::isSimple() const {
  return !isTopLevelRegion() && getEnteringBlock() && getExitingBlock();
}

template <class Tr>
std::string RegionBase<Tr>::getNameStr() const {
  std::string exitName;
  std::string entryName;

  if (getEntry()->getName().empty()) {
    raw_string_ostream OS(entryName);

    getEntry()->printAsOperand(OS, false);
  } else
    entryName = std::string(getEntry()->getName());

  if (getExit()) {
    if (getExit()->getName().empty()) {
      raw_string_ostream OS(exitName);

      getExit()->printAsOperand(OS, false);
    } else
      exitName = std::string(getExit()->getName());
  } else
    exitName = "<Function Return>";

  return entryName + " => " + exitName;
}

template <class Tr>
void RegionBase<Tr>::verifyBBInRegion(BlockT *BB) const {
  if (!contains(BB))
    report_fatal_error("Broken region found: enumerated BB not in region!");

  BlockT *entry = getEntry(), *exit = getExit();

  for (BlockT *Succ : llvm::children<BlockT *>(BB)) {
    if (!contains(Succ) && exit != Succ)
      report_fatal_error("Broken region found: edges leaving the region must go "
                         "to the exit node!");
  }

  if (entry != BB) {
    for (BlockT *Pred : llvm::inverse_children<BlockT *>(BB)) {
      // Allow predecessors that are unreachable, as these are ignored during
      // region analysis.
      if (!contains(Pred) && DT->isReachableFromEntry(Pred))
        report_fatal_error("Broken region found: edges entering the region must "
                           "go to the entry node!");
    }
  }
}

template <class Tr>
void RegionBase<Tr>::verifyWalk(BlockT *BB, std::set<BlockT *> *visited) const {
  BlockT *exit = getExit();

  visited->insert(BB);

  verifyBBInRegion(BB);

  for (BlockT *Succ : llvm::children<BlockT *>(BB)) {
    if (Succ != exit && visited->find(Succ) == visited->end())
      verifyWalk(Succ, visited);
  }
}

template <class Tr>
void RegionBase<Tr>::verifyRegion() const {
  // Only do verification when user wants to.
  if (!RegionInfoBase<Tr>::VerifyRegionInfo)
    return;

  std::set<BlockT *> visited;
  verifyWalk(getEntry(), &visited);
}

template <class Tr>
void RegionBase<Tr>::verifyRegionNest() const {
  for (const std::unique_ptr<RegionT> &R : *this)
    R->verifyRegionNest();

  verifyRegion();
}

template <class Tr>
typename RegionBase<Tr>::element_iterator RegionBase<Tr>::element_begin() {
  return GraphTraits<RegionT *>::nodes_begin(static_cast<RegionT *>(this));
}

template <class Tr>
typename RegionBase<Tr>::element_iterator RegionBase<Tr>::element_end() {
  return GraphTraits<RegionT *>::nodes_end(static_cast<RegionT *>(this));
}

template <class Tr>
typename RegionBase<Tr>::const_element_iterator
RegionBase<Tr>::element_begin() const {
  return GraphTraits<const RegionT *>::nodes_begin(
      static_cast<const RegionT *>(this));
}

template <class Tr>
typename RegionBase<Tr>::const_element_iterator
RegionBase<Tr>::element_end() const {
  return GraphTraits<const RegionT *>::nodes_end(
      static_cast<const RegionT *>(this));
}

template <class Tr>
typename Tr::RegionT *RegionBase<Tr>::getSubRegionNode(BlockT *BB) const {
  using RegionT = typename Tr::RegionT;

  RegionT *R = RI->getRegionFor(BB);

  if (!R || R == this)
    return nullptr;

  // If we pass the BB out of this region, that means our code is broken.
  assert(contains(R) && "BB not in current region!");

  while (contains(R->getParent()) && R->getParent() != this)
    R = R->getParent();

  if (R->getEntry() != BB)
    return nullptr;

  return R;
}

template <class Tr>
typename Tr::RegionNodeT *RegionBase<Tr>::getBBNode(BlockT *BB) const {
  assert(contains(BB) && "Can get BB node out of this region!");

  auto [at, Inserted] = BBNodeMap.try_emplace(BB);
  if (Inserted) {
    auto Deconst = const_cast<RegionBase<Tr> *>(this);
    at->second =
        std::make_unique<RegionNodeT>(static_cast<RegionT *>(Deconst), BB);
  }
  return at->second.get();
}

template <class Tr>
typename Tr::RegionNodeT *RegionBase<Tr>::getNode(BlockT *BB) const {
  assert(contains(BB) && "Can get BB node out of this region!");
  if (RegionT *Child = getSubRegionNode(BB))
    return Child->getNode();

  return getBBNode(BB);
}

template <class Tr>
void RegionBase<Tr>::transferChildrenTo(RegionT *To) {
  for (std::unique_ptr<RegionT> &R : *this) {
    R->parent = To;
    To->children.push_back(std::move(R));
  }
  children.clear();
}

template <class Tr>
void RegionBase<Tr>::addSubRegion(RegionT *SubRegion, bool moveChildren) {
  assert(!SubRegion->parent && "SubRegion already has a parent!");
  assert(llvm::none_of(*this,
                       [&](const std::unique_ptr<RegionT> &R) {
                         return R.get() == SubRegion;
                       }) &&
         "Subregion already exists!");

  SubRegion->parent = static_cast<RegionT *>(this);
  children.push_back(std::unique_ptr<RegionT>(SubRegion));

  if (!moveChildren)
    return;

  assert(SubRegion->children.empty() &&
         "SubRegions that contain children are not supported");

  for (RegionNodeT *Element : elements()) {
    if (!Element->isSubRegion()) {
      BlockT *BB = Element->template getNodeAs<BlockT>();

      if (SubRegion->contains(BB))
        RI->setRegionFor(BB, SubRegion);
    }
  }

  std::vector<std::unique_ptr<RegionT>> Keep;
  for (std::unique_ptr<RegionT> &R : *this) {
    if (SubRegion->contains(R.get()) && R.get() != SubRegion) {
      R->parent = SubRegion;
      SubRegion->children.push_back(std::move(R));
    } else
      Keep.push_back(std::move(R));
  }

  children.clear();
  children.insert(
      children.begin(),
      std::move_iterator<typename RegionSet::iterator>(Keep.begin()),
      std::move_iterator<typename RegionSet::iterator>(Keep.end()));
}

template <class Tr>
typename Tr::RegionT *RegionBase<Tr>::removeSubRegion(RegionT *Child) {
  assert(Child->parent == this && "Child is not a child of this region!");
  Child->parent = nullptr;
  typename RegionSet::iterator I =
      llvm::find_if(children, [&](const std::unique_ptr<RegionT> &R) {
        return R.get() == Child;
      });
  assert(I != children.end() && "Region does not exit. Unable to remove.");
  children.erase(children.begin() + (I - begin()));
  return Child;
}

template <class Tr>
unsigned RegionBase<Tr>::getDepth() const {
  unsigned Depth = 0;

  for (RegionT *R = getParent(); R != nullptr; R = R->getParent())
    ++Depth;

  return Depth;
}

template <class Tr>
typename Tr::RegionT *RegionBase<Tr>::getExpandedRegion() const {
  unsigned NumSuccessors = Tr::getNumSuccessors(exit);

  if (NumSuccessors == 0)
    return nullptr;

  RegionT *R = RI->getRegionFor(exit);

  if (R->getEntry() != exit) {
    for (BlockT *Pred : llvm::inverse_children<BlockT *>(getExit()))
      if (!contains(Pred))
        return nullptr;
    if (Tr::getNumSuccessors(exit) == 1)
      return new RegionT(getEntry(), *BlockTraits::child_begin(exit), RI, DT);
    return nullptr;
  }

  while (R->getParent() && R->getParent()->getEntry() == exit)
    R = R->getParent();

  for (BlockT *Pred : llvm::inverse_children<BlockT *>(getExit())) {
    if (!(contains(Pred) || R->contains(Pred)))
      return nullptr;
  }

  return new RegionT(getEntry(), R->getExit(), RI, DT);
}

template <class Tr>
void RegionBase<Tr>::print(raw_ostream &OS, bool print_tree, unsigned level,
                           PrintStyle Style) const {
  if (print_tree)
    OS.indent(level * 2) << '[' << level << "] " << getNameStr();
  else
    OS.indent(level * 2) << getNameStr();

  OS << '\n';

  if (Style != PrintNone) {
    OS.indent(level * 2) << "{\n";
    OS.indent(level * 2 + 2);

    if (Style == PrintBB) {
      for (const auto *BB : blocks())
        OS << BB->getName() << ", "; // TODO: remove the last ","
    } else if (Style == PrintRN) {
      for (const RegionNodeT *Element : elements()) {
        OS << *Element << ", "; // TODO: remove the last ",
      }
    }

    OS << '\n';
  }

  if (print_tree) {
    for (const std::unique_ptr<RegionT> &R : *this)
      R->print(OS, print_tree, level + 1, Style);
  }

  if (Style != PrintNone)
    OS.indent(level * 2) << "} \n";
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
template <class Tr>
void RegionBase<Tr>::dump() const {
  print(dbgs(), true, getDepth(), RegionInfoBase<Tr>::printStyle);
}
#endif

//===----------------------------------------------------------------------===//
// RegionInfoBase implementation
//

template <class Tr>
RegionInfoBase<Tr>::RegionInfoBase() = default;

template <class Tr>
RegionInfoBase<Tr>::~RegionInfoBase() {
  releaseMemory();
}

template <class Tr>
void RegionInfoBase<Tr>::verifyBBMap(const RegionT *R) const {
  assert(R && "Re must be non-null");
  for (const typename Tr::RegionNodeT *Element : R->elements()) {
    if (Element->isSubRegion()) {
      const RegionT *SR = Element->template getNodeAs<RegionT>();
      verifyBBMap(SR);
    } else {
      BlockT *BB = Element->template getNodeAs<BlockT>();
      if (getRegionFor(BB) != R)
        report_fatal_error("BB map does not match region nesting");
    }
  }
}

template <class Tr>
bool RegionInfoBase<Tr>::isTrivialRegion(BlockT *entry, BlockT *exit) const {
  assert(entry && exit && "entry and exit must not be null!");

  unsigned num_successors =
      BlockTraits::child_end(entry) - BlockTraits::child_begin(entry);

  if (num_successors <= 1 && exit == *(BlockTraits::child_begin(entry)))
    return true;

  return false;
}

template <class Tr>
typename Tr::RegionT *RegionInfoBase<Tr>::createRegion(BlockT *entry,
                                                       BlockT *exit) {
  assert(entry && exit && "entry and exit must not be null!");

  if (isTrivialRegion(entry, exit))
    return nullptr;

  RegionT *region =
      new RegionT(entry, exit, static_cast<RegionInfoT *>(this), DT);
  BBtoRegion.insert({entry, region});

  region->verifyRegion();

  Tr::updateStatistics(region);
  return region;
}

template <class Tr>
typename Tr::RegionT *RegionInfoBase<Tr>::getTopMostParent(RegionT *region) {
  while (region->getParent())
    region = region->getParent();

  return region;
}

template <class Tr>
void RegionInfoBase<Tr>::buildRegionsTree(DomTreeNodeT *N, RegionT *region) {
  BlockT *BB = N->getBlock();

  // Passed region exit
  while (BB == region->getExit())
    region = region->getParent();

  auto [It, Inserted] = BBtoRegion.try_emplace(BB, region);

  // This basic block is a start block of a region. It is already in the
  // BBtoRegion relation. Only the child basic blocks have to be updated.
  if (!Inserted) {
    RegionT *newRegion = It->second;
    region->addSubRegion(getTopMostParent(newRegion));
    region = newRegion;
  }

  for (DomTreeNodeBase<BlockT> *C : *N) {
    buildRegionsTree(C, region);
  }
}

#ifdef EXPENSIVE_CHECKS
template <class Tr>
bool RegionInfoBase<Tr>::VerifyRegionInfo = true;
#else
template <class Tr>
bool RegionInfoBase<Tr>::VerifyRegionInfo = false;
#endif

template <class Tr>
typename Tr::RegionT::PrintStyle RegionInfoBase<Tr>::printStyle =
    RegionBase<Tr>::PrintNone;

template <class Tr>
void RegionInfoBase<Tr>::print(raw_ostream &OS) const {
  OS << "Region tree:\n";
  TopLevelRegion->print(OS, true, 0, printStyle);
  OS << "End region tree\n";
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
template <class Tr>
void RegionInfoBase<Tr>::dump() const { print(dbgs()); }
#endif

template <class Tr> void RegionInfoBase<Tr>::releaseMemory() {
  BBtoRegion.clear();
  if (TopLevelRegion) {
    delete TopLevelRegion;
    TopLevelRegion = nullptr;
  }
}

template <class Tr>
void RegionInfoBase<Tr>::verifyAnalysis() const {
  // Do only verify regions if explicitely activated using EXPENSIVE_CHECKS or
  // -verify-region-info
  if (!RegionInfoBase<Tr>::VerifyRegionInfo)
    return;

  TopLevelRegion->verifyRegionNest();

  verifyBBMap(TopLevelRegion);
}

// Region pass manager support.
template <class Tr>
typename Tr::RegionT *RegionInfoBase<Tr>::getRegionFor(BlockT *BB) const {
  return BBtoRegion.lookup(BB);
}

template <class Tr>
void RegionInfoBase<Tr>::setRegionFor(BlockT *BB, RegionT *R) {
  BBtoRegion[BB] = R;
}

template <class Tr>
typename Tr::RegionT *RegionInfoBase<Tr>::operator[](BlockT *BB) const {
  return getRegionFor(BB);
}

template <class Tr>
typename RegionInfoBase<Tr>::BlockT *
RegionInfoBase<Tr>::getMaxRegionExit(BlockT *BB) const {
  BlockT *Exit = nullptr;

  while (true) {
    // Get largest region that starts at BB.
    RegionT *R = getRegionFor(BB);
    while (R && R->getParent() && R->getParent()->getEntry() == BB)
      R = R->getParent();

    // Get the single exit of BB.
    if (R && R->getEntry() == BB)
      Exit = R->getExit();
    else if (std::next(BlockTraits::child_begin(BB)) ==
             BlockTraits::child_end(BB))
      Exit = *BlockTraits::child_begin(BB);
    else // No single exit exists.
      return Exit;

    // Get largest region that starts at Exit.
    RegionT *ExitR = getRegionFor(Exit);
    while (ExitR && ExitR->getParent() &&
           ExitR->getParent()->getEntry() == Exit)
      ExitR = ExitR->getParent();

    for (BlockT *Pred : llvm::inverse_children<BlockT *>(Exit)) {
      if (!R->contains(Pred) && !ExitR->contains(Pred))
        break;
    }

    // This stops infinite cycles.
    if (DT->dominates(Exit, BB))
      break;

    BB = Exit;
  }

  return Exit;
}

template <class Tr>
typename Tr::RegionT *RegionInfoBase<Tr>::getCommonRegion(RegionT *A,
                                                          RegionT *B) const {
  assert(A && B && "One of the Regions is NULL");

  if (A->contains(B))
    return A;

  while (!B->contains(A))
    B = B->getParent();

  return B;
}

template <class Tr>
typename Tr::RegionT *
RegionInfoBase<Tr>::getCommonRegion(SmallVectorImpl<RegionT *> &Regions) const {
  RegionT *ret = Regions.pop_back_val();

  for (RegionT *R : Regions)
    ret = getCommonRegion(ret, R);

  return ret;
}

template <class Tr>
typename Tr::RegionT *
RegionInfoBase<Tr>::getCommonRegion(SmallVectorImpl<BlockT *> &BBs) const {
  RegionT *ret = getRegionFor(BBs.back());
  BBs.pop_back();

  for (BlockT *BB : BBs)
    ret = getCommonRegion(ret, getRegionFor(BB));

  return ret;
}

namespace region_detail {

/// Finds all canonical refined regions in an IR or machine CFG in O(V + E)
/// time and O(V) extra space given the dominator and post-dominator trees.
///
/// Basic blocks are grouped into chains by linking basic block A -> B whenever
/// A immediately dominates B and B immediately post-dominates A. Each basic
/// block has at most one neighbor in each direction, so the links partition the
/// dominator tree into disjoint downward paths (chains). Every canonical region
/// either spans two basic blocks on the same chain or ends at the immediate
/// post-dominator of a chain tail (outside every chain block's dominator
/// subtree, e.g. a loop header).
///
/// Why this finds every region: a region (Entry, Exit) requires Exit to
/// post-dominate Entry, so Exit lies on Entry's post-dominator tree path. If
/// Entry dominates its immediate post-dominator P, then Entry immediately
/// dominates P: otherwise P's immediate dominator D lies strictly between
/// them, every path from Entry to P passes through D, and D would be a
/// post-dominator of Entry closer than P. So P is Entry's chain successor.
/// Repeating this along the post-dominator path, every post-dominator of Entry
/// that Entry dominates lies on Entry's chain, and the first one Entry does
/// not dominate is the immediate post-dominator of the chain tail. These are
/// exactly the candidate exits checked below. The virtual root of the
/// post-dominator tree is never an exit.
template <class Tr> class RegionChains {
  using BlockT = typename Tr::BlockT;
  using DomTreeNodeT = typename Tr::DomTreeNodeT;
  using DomTreeT = typename Tr::DomTreeT;
  using PostDomTreeT = typename Tr::PostDomTreeT;

  /// Tracks the two smallest and two largest DFS preorder numbers among a set
  /// of edge destinations. All destinations lie in a dominator subtree iff
  /// both the minimum and maximum lie in its half-open DFS interval
  /// [DFSNumIn, DFSNumOut).
  ///
  /// When checking an exit outside the entry's subtree, edges to that exit are
  /// permitted. If the exit is the minimum or maximum, we fall back to the
  /// second distinct value on that side (duplicate edges to the same exit
  /// collapse to one value).
  struct SuccessorRange {
    unsigned Min = ~0u, SecondMin = ~0u;
    // Upper bounds are stored as DFSNumIn + 1; 0 means no destinations
    // recorded.
    unsigned End = 0, SecondEnd = 0;

    void addMin(unsigned Number) {
      if (Number < Min) {
        SecondMin = Min;
        Min = Number;
      } else if (Number != Min) {
        SecondMin = std::min(SecondMin, Number);
      }
    }

    void addEnd(unsigned Number) {
      if (Number > End) {
        SecondEnd = End;
        End = Number;
      } else if (Number != End) {
        SecondEnd = std::max(SecondEnd, Number);
      }
    }

    void add(const DomTreeNodeT *Dest) {
      unsigned Number = Dest->getDFSNumIn();
      addMin(Number);
      addEnd(Number + 1);
    }

    void merge(const SuccessorRange &Other) {
      addMin(Other.Min);
      addMin(Other.SecondMin);
      addEnd(Other.End);
      addEnd(Other.SecondEnd);
    }

    bool allDominatedBy(const DomTreeNodeT *Entry,
                        const DomTreeNodeT *AllowedExit = nullptr) const {
      unsigned Lower = Min, Upper = End;
      if (AllowedExit) {
        unsigned Exit = AllowedExit->getDFSNumIn();
        if (Lower == Exit)
          Lower = SecondMin;
        if (Upper == Exit + 1)
          Upper = SecondEnd;
      }
      return Entry->getDFSNumIn() <= Lower && Upper <= Entry->getDFSNumOut();
    }
  };

  /// Per-block chain state, indexed by dense dominator-tree preorder number.
  struct ChainBlock {
    DomTreeNodeT *Node = nullptr;
    // Dominator-tree node of the block's immediate post-dominator, or null if
    // that is the virtual post-dominator root.
    DomTreeNodeT *ImmPostDom = nullptr;
    unsigned Head = 0;

    // Destinations of all edges originating in Node's full dominator subtree.
    SuccessorRange SubtreeSuccs;
    // Destinations of edges originating in Node's layer: Node and its side
    // subtrees (excluding the subtree rooted at its chain child, if any). A
    // candidate region (Entry, Exit) on a chain is the union of the layers from
    // Entry up to (excluding) Exit.
    SuccessorRange LayerSuccs;

    // For edges targeting a dominator-tree child of Node, the deepest DFS
    // number on Node's chain that dominates any source of such an edge. Kept
    // separate for the chain child (which can be the current candidate exit,
    // where entering edges are legal) and all other ("side") children.
    unsigned DeepestSideSource = 0;
    unsigned DeepestChainSource = 0;

    bool hasChainChild() const {
      return ImmPostDom && ImmPostDom->getIDom() == Node;
    }
  };

  /// Populates Blocks in dominator-tree preorder and links A -> B when A
  /// immediately dominates B and B immediately post-dominates A. Visiting
  /// parents before children lets each block inherit its chain head directly.
  static void buildRegionChains(DomTreeT &DT, PostDomTreeT &PDT,
                                MutableArrayRef<ChainBlock> Blocks) {
    assert(DT.getRootNode()->getDFSNumIn() == 0 &&
           "Expected dense preorder DFS numbers starting at 0");
    Blocks.front().Node = DT.getRootNode();

    for (ChainBlock &Block : Blocks) {
      DomTreeNodeT *Node = Block.Node;
      assert(Node && "Expected dense preorder DFS numbers without gaps");

      for (DomTreeNodeT *Child : *Node)
        Blocks[Child->getDFSNumIn()].Node = Child;

      if (auto *PostNode = PDT.getNode(Node->getBlock())) {
        auto *Parent = PostNode->getIDom();
        // The virtual post-dominator root cannot be a region exit.
        if (Parent && Parent->getBlock())
          Block.ImmPostDom = DT.getNode(Parent->getBlock());
      }

      Block.Head = Node->getDFSNumIn();
      if (auto *Parent = Node->getIDom()) {
        const ChainBlock &ParentBlock = Blocks[Parent->getDFSNumIn()];
        if (ParentBlock.ImmPostDom == Node)
          Block.Head = ParentBlock.Head;
      }
    }
  }

  /// Summarizes outgoing and entering boundary edges in two linear passes over
  /// the dominator tree:
  ///
  /// 1. Preorder pass: maintain the active dominator path and, for every chain
  ///    head H on that path, the deepest block ActiveAncestor[H] on H's chain.
  ///    For any CFG edge Src -> Dest where Dest has immediate dominator P, P
  ///    must dominate Src, so P's chain head also dominates Src and
  ///    ActiveAncestor[P.Head] is live and gives the deepest block on P's chain
  ///    dominating Src. Recording its maximum at P tells us which exit subtrees
  ///    contain a source with an edge entering back to Dest.
  ///
  /// 2. Reverse-preorder (bottom-up) pass: merge each node's side subtrees
  ///    into LayerSuccs, then include its chain child to obtain SubtreeSuccs.
  static void summarizeRegionEdges(DomTreeT &DT,
                                   MutableArrayRef<ChainBlock> Blocks) {
    SmallVector<unsigned, 0> ActiveAncestor(Blocks.size());
    SmallVector<DomTreeNodeT *> Path;

    for (ChainBlock &Block : Blocks) {
      unsigned Number = Block.Node->getDFSNumIn();
      while (!Path.empty() && Path.back()->getDFSNumOut() <= Number) {
        DomTreeNodeT *Finished = Path.pop_back_val();
        const ChainBlock &Ancestor = Blocks[Finished->getDFSNumIn()];
        if (Finished->getDFSNumIn() != Ancestor.Head)
          ActiveAncestor[Ancestor.Head] = Finished->getIDom()->getDFSNumIn();
      }
      Path.push_back(Block.Node);
      ActiveAncestor[Block.Head] = Number;

      for (BlockT *Succ : children<BlockT *>(Block.Node->getBlock())) {
        DomTreeNodeT *Dest = DT.getNode(Succ);
        Block.SubtreeSuccs.add(Dest);
        if (auto *IDom = Dest->getIDom()) {
          ChainBlock &Parent = Blocks[IDom->getDFSNumIn()];
          unsigned &Deepest = Parent.ImmPostDom == Dest
                                  ? Parent.DeepestChainSource
                                  : Parent.DeepestSideSource;
          Deepest = std::max(Deepest, ActiveAncestor[Parent.Head]);
        }
      }
    }

    for (ChainBlock &Block : llvm::reverse(Blocks)) {
      Block.LayerSuccs = Block.SubtreeSuccs;
      for (DomTreeNodeT *Child : *Block.Node)
        if (Child != Block.ImmPostDom)
          Block.LayerSuccs.merge(Blocks[Child->getDFSNumIn()].SubtreeSuccs);
      Block.SubtreeSuccs = Block.LayerSuccs;
      if (Block.hasChainChild())
        Block.SubtreeSuccs.merge(
            Blocks[Block.ImmPostDom->getDFSNumIn()].SubtreeSuccs);
    }
  }

  /// Handles the final post-dominator Exit at the end of a chain (where
  /// !Tail.hasChainChild()). Because every block on the chain is post-dominated
  /// by Tail and Tail does not immediately dominate Exit, no block on the chain
  /// dominates Exit (e.g., Exit is a loop header enclosing the chain).
  ///
  /// Therefore, a candidate region (Entry, Exit) consists of Entry's entire
  /// dominator subtree: no edge from outside can enter at any block other than
  /// Entry, and the region is valid iff every outgoing edge from Entry's
  /// subtree stays inside the subtree or targets Exit. We pick the deepest
  /// valid Entry on the chain to avoid combining consecutive regions.
  static void
  findOffSubtreeExitRegion(ArrayRef<ChainBlock> Blocks, const ChainBlock &Head,
                           const ChainBlock &Tail,
                           function_ref<void(BlockT *, BlockT *)> Emit) {
    DomTreeNodeT *Exit = Tail.ImmPostDom;
    for (DomTreeNodeT *Entry = Tail.Node;; Entry = Entry->getIDom()) {
      const ChainBlock &Candidate = Blocks[Entry->getDFSNumIn()];
      if (Candidate.SubtreeSuccs.allDominatedBy(Entry, Exit)) {
        Emit(Entry->getBlock(), Exit->getBlock());
        return;
      }
      if (Entry == Head.Node)
        return;
    }
  }

public:
  /// Sweeps every chain from head to tail, testing each successor on the chain
  /// as a candidate region exit. When Entry dominates Exit, the candidate
  /// region contains the layers from Entry up to (but excluding) Exit.
  ///
  /// For each exit, we choose the deepest valid entry so we never combine
  /// consecutive regions. When multiple canonical regions share the same entry,
  /// this sweep emits them from innermost to outermost.
  static void findChainRegions(DomTreeT &DT, PostDomTreeT &PDT,
                               function_ref<void(BlockT *, BlockT *)> Emit) {
    SmallVector<ChainBlock, 0> Blocks(DT.getRootNode()->getDFSNumOut());
    buildRegionChains(DT, PDT, Blocks);
    summarizeRegionEdges(DT, Blocks);

    // Monotone stacks along the active chain (all store DFSNumIn in increasing
    // chain order):
    // - Entries: candidate entries whose layers so far have no edge leaving
    //   their dominator subtree.
    // - SideParents / ChainParents: parents of destinations that still have an
    //   edge entering from the current exit's subtree. The deepest surviving
    //   parent rules out all entries at its depth and above.
    SmallVector<unsigned> Entries, SideParents, ChainParents;

    for (const ChainBlock &Head : Blocks) {
      if (Head.Head != Head.Node->getDFSNumIn())
        continue;
      Entries.clear();
      SideParents.clear();
      ChainParents.clear();

      for (const ChainBlock *Block = &Head; Block->ImmPostDom;) {
        if (!Block->hasChainChild()) {
          findOffSubtreeExitRegion(Blocks, Head, *Block, Emit);
          break;
        }

        DomTreeNodeT *Exit = Block->ImmPostDom;
        unsigned Current = Block->Node->getDFSNumIn();
        unsigned ExitNumber = Exit->getDFSNumIn();

        // Add Current's layer to every surviving candidate. If an edge from
        // this layer leaves an entry's subtree, it will still leave that
        // subtree for all later exits on the chain, so discard that entry.
        Entries.push_back(Current);
        while (!Entries.empty() &&
               !Block->LayerSuccs.allDominatedBy(Blocks[Entries.back()].Node))
          Entries.pop_back();

        // Suppose the chain runs A -> B -> C. While B is the exit, edges back
        // to side children of A can illegally enter the region, whereas edges
        // to B are legal (B is the exit). Once C becomes the exit, B lies
        // inside any region starting at A, so edges back to B (recorded at A's
        // DeepestChainSource) must now be checked as well.
        SideParents.push_back(Current);
        if (Block != &Head)
          ChainParents.push_back(Block->Node->getIDom()->getDFSNumIn());

        // As ExitNumber advances monotonically down the chain, any edge whose
        // deepest source is shallower than ExitNumber can never again enter
        // from an exit's subtree and can be popped permanently.
        while (!SideParents.empty() &&
               Blocks[SideParents.back()].DeepestSideSource < ExitNumber)
          SideParents.pop_back();
        while (!ChainParents.empty() &&
               Blocks[ChainParents.back()].DeepestChainSource < ExitNumber)
          ChainParents.pop_back();

        if (!Entries.empty()) {
          unsigned Entry = Entries.back();
          if ((SideParents.empty() || SideParents.back() < Entry) &&
              (ChainParents.empty() || ChainParents.back() < Entry))
            Emit(Blocks[Entry].Node->getBlock(), Exit->getBlock());
        }

        Block = &Blocks[ExitNumber];
      }
    }
  }
};
} // end namespace region_detail

template <class Tr>
void RegionInfoBase<Tr>::calculate(FuncT &F, PostDomTreeT &PDT) {
  BlockT *EntryBlock = GraphTraits<FuncT *>::getEntryNode(&F);
  // Fast path: if the entry has no successors, it is the only reachable block
  // and there are no regions besides the top-level one.
  if (Tr::getNumSuccessors(EntryBlock) == 0) {
    BBtoRegion[EntryBlock] = TopLevelRegion;
    return;
  }

  // RegionChains indexes per-block state by DFSNumIn and relies on
  // updateDFSNumbers() assigning dense preorder numbers starting at 0, with
  // DFSNumOut one past the last number in each subtree.
  DT->updateDFSNumbers();
  // When multiple regions start at the same block, findChainRegions emits the
  // innermost one first. Chain each newly discovered region as the parent of
  // the previous outermost region sharing that entry.
  SmallVector<RegionT *, 0> Outermost(DT->getRootNode()->getDFSNumOut());
  region_detail::RegionChains<Tr>::findChainRegions(
      *DT, PDT, [&](BlockT *Entry, BlockT *Exit) {
        if (RegionT *R = createRegion(Entry, Exit)) {
          RegionT *&Previous = Outermost[DT->getNode(Entry)->getDFSNumIn()];
          if (Previous)
            R->addSubRegion(Previous);
          Previous = R;
        }
      });
  buildRegionsTree(DT->getRootNode(), TopLevelRegion);
}

} // end namespace llvm

#undef DEBUG_TYPE

#endif // LLVM_ANALYSIS_REGIONINFOIMPL_H
