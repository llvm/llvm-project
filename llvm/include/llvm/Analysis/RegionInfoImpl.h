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
/// Link block A -> B whenever A immediately dominates B and B immediately
/// post-dominates A. These links split the dominator tree into disjoint
/// downward chains. If Entry dominates its immediate post-dominator P, it
/// immediately dominates P: otherwise idom(P) would lie on every path from
/// Entry to P and post-dominate Entry more closely than P. Repeating this, the
/// candidate exits of Entry are the blocks below it on its chain, and then the
/// immediate post-dominator of the chain tail, which no block on the chain
/// dominates (e.g. a loop header).
///
/// Number the dominator tree in preorder, visiting each chain child after its
/// siblings. Then all blocks of a chain share one subtree end End, and for
/// Entry and Exit on a chain the candidate region is the interval [Entry,
/// Exit) and Exit's subtree is [Exit, End). The candidate is a region iff
///   (a) every edge from [Entry, Exit) targets [Entry, End), and
///   (b) no block in (Entry, Exit) has a predecessor in [Exit, End).
/// Only chain blocks and their children can violate (b): every predecessor of
/// a block lies in the subtree of its immediate dominator.
template <class Tr> class RegionChains {
  using BlockT = typename Tr::BlockT;
  using FuncT = typename Tr::FuncT;
  using DomTreeNodeT = typename Tr::DomTreeNodeT;
  using DomTreeT = typename Tr::DomTreeT;
  using PostDomTreeT = typename Tr::PostDomTreeT;

  /// The two smallest and two largest numbers among edge targets. The second
  /// values let a check skip one allowed exit outside the interval.
  struct SuccessorRange {
    unsigned Min = ~0u, SecondMin = ~0u;
    // Upper bounds are stored as number + 1; 0 means none.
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

    void add(unsigned Number) {
      addMin(Number);
      addEnd(Number + 1);
    }

    void merge(const SuccessorRange &Other) {
      addMin(Other.Min);
      addMin(Other.SecondMin);
      addEnd(Other.End);
      addEnd(Other.SecondEnd);
    }

    /// Are all targets except AllowedExit in [Begin, Last)?
    bool inside(unsigned Begin, unsigned Last,
                unsigned AllowedExit = ~0u) const {
      unsigned Lower = Min == AllowedExit ? SecondMin : Min;
      unsigned Upper =
          AllowedExit != ~0u && End == AllowedExit + 1 ? SecondEnd : End;
      return Begin <= Lower && Upper <= Last;
    }
  };

  struct ChainBlock {
    DomTreeNodeT *Node;
    // The immediate post-dominator, or null for the virtual root.
    DomTreeNodeT *ImmPostDom;
    unsigned Parent;
    // One past the last number in the subtree.
    unsigned End = 0;
    // The largest number among the predecessors of this block, and among the
    // predecessors of its children other than the chain child.
    unsigned MaxPred = 0, SideMaxPred = 0;
    // Targets of edges from the block and its side subtrees (Layer), and from
    // its whole subtree (Subtree).
    SuccessorRange Layer = {}, Subtree = {};

    bool hasChainChild() const {
      return ImmPostDom && ImmPostDom->getIDom() == Node;
    }
  };

public:
  /// Calls Emit(Entry, Exit) for every canonical region, innermost first when
  /// several regions share an entry.
  static void findRegions(FuncT &F, DomTreeT &DT, PostDomTreeT &PDT,
                          function_ref<void(BlockT *, BlockT *)> Emit) {
    // Map block numbers to preorder numbers.
    SmallVector<unsigned, 0> Number(GraphTraits<FuncT *>::getMaxNumber(&F));
    auto NumberOf = [&](BlockT *BB) {
      return Number[GraphTraits<BlockT *>::getNumber(BB)];
    };
    SmallVector<ChainBlock, 0> Blocks;
    SmallVector<std::pair<DomTreeNodeT *, unsigned>> Stack = {
        {DT.getRootNode(), 0}};
    while (!Stack.empty()) {
      auto [Node, Parent] = Stack.pop_back_val();
      DomTreeNodeT *ImmPostDom = nullptr;
      if (auto *PostNode = PDT.getNode(Node->getBlock()))
        if (auto *P = PostNode->getIDom(); P && P->getBlock())
          ImmPostDom = DT.getNode(P->getBlock());
      unsigned I = Blocks.size();
      Number[GraphTraits<BlockT *>::getNumber(Node->getBlock())] = I;
      Blocks.push_back({Node, ImmPostDom, Parent});
      // Push the chain child first so that it is visited last.
      if (Blocks[I].hasChainChild())
        Stack.push_back({ImmPostDom, I});
      for (DomTreeNodeT *Child : *Node)
        if (Child != ImmPostDom)
          Stack.push_back({Child, I});
    }

    for (auto [I, B] : enumerate(Blocks))
      for (BlockT *Succ : children<BlockT *>(B.Node->getBlock())) {
        unsigned S = NumberOf(Succ);
        B.Layer.add(S);
        B.Subtree.add(S);
        Blocks[S].MaxPred = std::max(Blocks[S].MaxPred, unsigned(I));
      }
    for (unsigned I = Blocks.size(); I--;) {
      ChainBlock &B = Blocks[I], &P = Blocks[B.Parent];
      B.End = std::max(B.End, I + 1);
      if (I == 0)
        break;
      P.End = std::max(P.End, B.End);
      P.Subtree.merge(B.Subtree);
      if (P.ImmPostDom != B.Node) {
        P.Layer.merge(B.Subtree);
        P.SideMaxPred = std::max(P.SideMaxPred, B.MaxPred);
      }
    }

    // Sweep each chain from its head with two monotone stacks:
    // - Entries: chain blocks whose candidate region satisfies (a) so far.
    //   An edge violating (a) keeps violating it for later exits.
    // - Blockers: (Key, MaxPred) when a block numbered >= Key in the candidate
    //   region has a predecessor numbered MaxPred. If MaxPred >= Exit, (b)
    //   fails for entries numbered below Key.
    SmallVector<unsigned> Entries;
    SmallVector<std::pair<unsigned, unsigned>> Blockers;
    for (unsigned Head = 0; Head != Blocks.size(); ++Head) {
      if (Head && Blocks[Blocks[Head].Parent].ImmPostDom == Blocks[Head].Node)
        continue;
      Entries.clear();
      Blockers.clear();
      for (unsigned I = Head; Blocks[I].ImmPostDom;) {
        const ChainBlock &B = Blocks[I];
        unsigned Exit = NumberOf(B.ImmPostDom->getBlock());
        BlockT *ExitBB = B.ImmPostDom->getBlock();
        if (!B.hasChainChild()) {
          // No block on the chain dominates Exit, so the candidate region is a
          // whole subtree and only (a) applies, with edges to Exit allowed.
          for (unsigned E = I;; E = Blocks[E].Parent) {
            if (Blocks[E].Subtree.inside(E, Blocks[E].End, Exit)) {
              Emit(Blocks[E].Node->getBlock(), ExitBB);
              break;
            }
            if (E == Head)
              break;
          }
          break;
        }
        Entries.push_back(I);
        while (!Entries.empty() &&
               !B.Layer.inside(Entries.back(), Blocks[Entries.back()].End))
          Entries.pop_back();
        Blockers.push_back({I, B.MaxPred});
        Blockers.push_back({I + 1, B.SideMaxPred});
        while (!Blockers.empty() && Blockers.back().second < Exit)
          Blockers.pop_back();
        if (!Entries.empty() &&
            (Blockers.empty() || Blockers.back().first <= Entries.back()))
          Emit(Blocks[Entries.back()].Node->getBlock(), ExitBB);
        I = Exit;
      }
    }
  }
};
} // end namespace region_detail

template <class Tr>
void RegionInfoBase<Tr>::calculate(FuncT &F, PostDomTreeT &PDT) {
  // Make each newly found region the parent of the previous outermost region
  // with the same entry.
  SmallVector<RegionT *, 0> Outermost(GraphTraits<FuncT *>::getMaxNumber(&F));
  region_detail::RegionChains<Tr>::findRegions(
      F, *DT, PDT, [&](BlockT *Entry, BlockT *Exit) {
        if (RegionT *R = createRegion(Entry, Exit)) {
          RegionT *&Previous =
              Outermost[GraphTraits<BlockT *>::getNumber(Entry)];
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
