//===-- TaskGraphTestSupport.h - Building taskgraphs in tests ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A way for a test to write a taskgraph region tree down, and to have it built
// the way libomp builds one in libomptarget.
//
//===----------------------------------------------------------------------===//

#ifndef OFFLOAD_UNITTESTS_TASKGRAPH_TASKGRAPHTESTSUPPORT_H
#define OFFLOAD_UNITTESTS_TASKGRAPH_TASKGRAPHTESTSUPPORT_H

#include "TaskGraphBuilder.h"

#include "llvm/ADT/DenseMap.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace llvm {
namespace omp {
namespace target {
namespace unittest {

//===----------------------------------------------------------------------===//
// Writing region trees
//===----------------------------------------------------------------------===//

/// A region tree as a test writes it.  Leaves carry a small integer identity so
/// the assertions can talk about "leaf 3" rather than about pointers.
struct SpecTy {
  enum KindTy {
    Target,
    EnterData,
    ExitData,
    UpdateData,
    Par,
    Seq,
    Excl,
    Irred
  };

  KindTy Kind;
  int Id = 0;                             // leaves only
  std::vector<SpecTy> Children;           // regions only
  std::vector<std::pair<int, int>> Edges; // Irred only, by child ordinal

  bool isLeaf() const { return Kind <= UpdateData; }
};

inline SpecTy target(int Id) { return {SpecTy::Target, Id, {}, {}}; }
inline SpecTy enterData(int Id) { return {SpecTy::EnterData, Id, {}, {}}; }
inline SpecTy exitData(int Id) { return {SpecTy::ExitData, Id, {}, {}}; }
inline SpecTy updateData(int Id) { return {SpecTy::UpdateData, Id, {}, {}}; }
inline SpecTy par(std::vector<SpecTy> Children) {
  return {SpecTy::Par, 0, std::move(Children), {}};
}
inline SpecTy seq(std::vector<SpecTy> Children) {
  return {SpecTy::Seq, 0, std::move(Children), {}};
}
inline SpecTy excl(std::vector<SpecTy> Children) {
  return {SpecTy::Excl, 0, std::move(Children), {}};
}
inline SpecTy irred(std::vector<SpecTy> Children,
                    std::vector<std::pair<int, int>> Edges) {
  return {SpecTy::Irred, 0, std::move(Children), std::move(Edges)};
}

/// A TaskGraphTy materialized from a SpecTy, streamed in exactly as libomp
/// streams a recorded graph into libomptarget: a measuring pass that only sizes
/// the block, then a build pass into a block of that size.  Going through the
/// real construction path means these tests would also catch a tree that is
/// mis-sized or mis-linked, not just a mis-scheduled one.
class BuiltGraphTy {
public:
  explicit BuiltGraphTy(const SpecTy &Spec) {
    Graph = TaskGraphBuilder::start(/*DeviceId=*/0, /*GraphId=*/0,
                                    /*ByteSize=*/0);
    stream(Spec);
    size_t Bytes = TaskGraphBuilder(*Graph).finish();
    delete Graph;

    Graph = TaskGraphBuilder::start(/*DeviceId=*/0, /*GraphId=*/0, Bytes);
    stream(Spec);
    TaskGraphBuilder(*Graph).finish();
  }
  ~BuiltGraphTy() { delete Graph; }

  const TaskGraphTy &graph() const { return *Graph; }

  /// Why the graph is not well formed, or null.
  const char *whyMalformed() const {
    return TaskGraphBuilder::whyMalformed(*Graph);
  }

  /// The spec-level identity of a leaf, or -1 if it is not one of ours.
  int idOf(const TaskGraphNode *Node) const {
    auto It = Ids.find(Node);
    return It == Ids.end() ? -1 : It->second;
  }

private:
  template <class NodeT> void streamLeaf(int Id) {
    TaskGraphBuilder B(*Graph);
    if (NodeT *Node = B.makeLeaf<NodeT>()) {
      B.linkChild(Node);
      Ids[Node] = Id;
    }
  }

  template <class RegionT> void streamRegion(const SpecTy &Spec) {
    TaskGraphBuilder B(*Graph);
    auto *Region =
        B.makeRegion<RegionT>(static_cast<int32_t>(Spec.Children.size()));
    if (Region)
      B.pushRegion(Region);
    for (const SpecTy &Child : Spec.Children)
      stream(Child);
    if (Region)
      B.popRegion();
  }

  void stream(const SpecTy &Spec) {
    switch (Spec.Kind) {
    case SpecTy::Target:
      return streamLeaf<TaskGraphTargetNode>(Spec.Id);
    case SpecTy::EnterData:
      return streamLeaf<TaskGraphTargetEnterDataNode>(Spec.Id);
    case SpecTy::ExitData:
      return streamLeaf<TaskGraphTargetExitDataNode>(Spec.Id);
    case SpecTy::UpdateData:
      return streamLeaf<TaskGraphTargetUpdateDataNode>(Spec.Id);
    case SpecTy::Par:
      return streamRegion<TaskGraphParRegion>(Spec);
    case SpecTy::Seq:
      return streamRegion<TaskGraphSeqRegion>(Spec);
    case SpecTy::Excl:
      return streamRegion<TaskGraphExclRegion>(Spec);
    case SpecTy::Irred:
      break;
    }

    // An irreducible region's edge array is sized with the region, so the
    // measuring pass accounts for it before any edge is emitted.
    TaskGraphBuilder B(*Graph);
    auto *Region =
        B.makeIrreducibleRegion(static_cast<int32_t>(Spec.Children.size()),
                                static_cast<int32_t>(Spec.Edges.size()));
    if (Region)
      B.pushRegion(Region);
    for (const SpecTy &Child : Spec.Children)
      stream(Child);
    if (Region) {
      for (const std::pair<int, int> &Edge : Spec.Edges)
        B.addEdge(Edge.first, Edge.second);
      B.popRegion();
    }
  }

  TaskGraphTy *Graph = nullptr;
  llvm::DenseMap<const TaskGraphNode *, int> Ids;
};

} // namespace unittest
} // namespace target
} // namespace omp
} // namespace llvm

#endif // OFFLOAD_UNITTESTS_TASKGRAPH_TASKGRAPHTESTSUPPORT_H
