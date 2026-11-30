//===- FGKaslr.cpp --------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implements Fine-Grained KASLR (-z fgkaslr):
//   - 4 KiB-granular .text chunk formation (callgraph, ffd, sequential) and
//     --fgkaslr-order relink permutation oracle
//   - Architecture trap padding and 16-byte bias guard
//   - Cross-chunk relaxation/thunk/range queries
//   - [__fgkaslr_tables_start, __fgkaslr_tables_end) table descriptor
//     evaluation, .eh_frame_hdr auto-descriptor, and BYADDR verification
//   - Runtime (.gnu.fgkaslr packed stream + PT_GNU_FGKASLR) and file-only
//     (.gnu.fgkaslr.rela) relocation metadata emission
//
//===----------------------------------------------------------------------===//

#include "FGKaslr.h"
#include "Config.h"
#include "InputFiles.h"
#include "InputSection.h"
#include "LinkerScript.h"
#include "OutputSections.h"
#include "Relocations.h"
#include "SymbolTable.h"
#include "Symbols.h"
#include "SyntheticSections.h"
#include "Target.h"
#include "lld/Common/Args.h"
#include "lld/Common/Memory.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/LEB128.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include <algorithm>
#include <cstring>

using namespace llvm;
using namespace llvm::ELF;
using namespace llvm::object;
using namespace llvm::support::endian;
using namespace lld;
using namespace lld::elf;

namespace {
class FgkaslrMetaSection final : public SyntheticSection {
public:
  FgkaslrMetaSection(Ctx &ctx)
      : SyntheticSection(ctx, ".gnu.fgkaslr", SHT_GNU_FGKASLR, 0, 8) {}

  bool isNeeded() const override { return ctx.fgkaslr && ctx.fgkaslr->active; }
  size_t getSize() const override { return data.size(); }
  void writeTo(uint8_t *buf) override {
    if (!data.empty())
      memcpy(buf, data.data(), data.size());
  }

  SmallVector<uint8_t, 0> data;
};

class FgkaslrRelaSection final : public SyntheticSection {
public:
  FgkaslrRelaSection(Ctx &ctx)
      : SyntheticSection(ctx, ".gnu.fgkaslr.rela", SHT_GNU_FGKASLR_RELA, 0, 8) {
    entsize = sizeof(Elf64_Rela);
  }

  bool isNeeded() const override {
    return ctx.fgkaslr && ctx.fgkaslr->active &&
           ctx.arg.strip != StripPolicy::All;
  }
  size_t getSize() const override { return data.size(); }
  void writeTo(uint8_t *buf) override {
    if (!data.empty())
      memcpy(buf, data.data(), data.size());
  }

  SmallVector<uint8_t, 0> data;
};

// Packing helpers ------------------------------------------------------------

constexpr uint64_t kChunkMinPad = 16;
constexpr size_t kLinkWindow = 64;

using Group = SmallVector<InputSection *, 1>;

static uint64_t placeGroup(const Group &g, uint64_t off) {
  for (InputSection *s : g) {
    uint64_t a = std::max<uint64_t>(s->addralign, 1);
    off = alignToPowerOf2(off, a) + s->getSize();
  }
  return off;
}

static uint64_t layoutGroups(ArrayRef<Group> groups,
                             ArrayRef<uint32_t> members) {
  uint64_t off = 0;
  for (uint32_t gi : members)
    off = placeGroup(groups[gi], off);
  return off;
}

static uint32_t calcGranules(uint64_t contentEnd, uint64_t pad) {
  uint64_t total = std::max<uint64_t>(1, contentEnd) + pad;
  return static_cast<uint32_t>((total + FGK_GRANULE - 1) >> FGK_GRANULE_SHIFT);
}

struct PackedChunk {
  SmallVector<uint32_t, 4> members;
  uint64_t content = 0;
  uint32_t ngranules = 1;
};

class MaxTree {
public:
  explicit MaxTree(size_t n) {
    size = 1;
    while (size < n)
      size *= 2;
    tree.assign(2 * size, -1);
  }

  void set(size_t i, int64_t v) {
    i += size;
    tree[i] = v;
    for (i /= 2; i > 0; i /= 2)
      tree[i] = std::max(tree[2 * i], tree[2 * i + 1]);
  }

  int64_t first(size_t start, int64_t need) const {
    return rec(1, 0, size, start, need);
  }

private:
  int64_t rec(size_t node, size_t lo, size_t hi, size_t start,
              int64_t need) const {
    if (hi <= start || tree[node] < need)
      return -1;
    if (node >= size)
      return static_cast<int64_t>(node - size);
    size_t mid = lo + (hi - lo) / 2;
    int64_t r = rec(2 * node, lo, mid, start, need);
    return r >= 0 ? r : rec(2 * node + 1, mid, hi, start, need);
  }

  size_t size = 1;
  SmallVector<int64_t, 0> tree;
};

static bool isPcRelForGraph(uint16_t emachine, RelType type) {
  switch (emachine) {
  case EM_X86_64:
    return type == R_X86_64_PC32 || type == R_X86_64_PLT32 ||
           type == R_X86_64_GOTPCREL || type == R_X86_64_GOTPCRELX ||
           type == R_X86_64_REX_GOTPCRELX ||
           type == R_X86_64_CODE_4_GOTPCRELX || type == R_X86_64_PC8 ||
           type == R_X86_64_PC16 || type == R_X86_64_PC64;
  case EM_AARCH64:
    return type == R_AARCH64_PREL64 || type == R_AARCH64_PREL32 ||
           type == R_AARCH64_PREL16 || type == R_AARCH64_LD_PREL_LO19 ||
           type == R_AARCH64_ADR_PREL_LO21 ||
           type == R_AARCH64_ADR_PREL_PG_HI21 ||
           type == R_AARCH64_ADR_PREL_PG_HI21_NC || type == R_AARCH64_TSTBR14 ||
           type == R_AARCH64_CONDBR19 || type == R_AARCH64_JUMP26 ||
           type == R_AARCH64_CALL26 || type == R_AARCH64_PLT32;
  case EM_RISCV:
    return type == R_RISCV_JAL || type == R_RISCV_BRANCH ||
           type == R_RISCV_RVC_JUMP || type == R_RISCV_RVC_BRANCH ||
           type == R_RISCV_CALL || type == R_RISCV_CALL_PLT ||
           type == R_RISCV_PCREL_HI20 || type == R_RISCV_32_PCREL ||
           type == R_RISCV_PLT32;
  default:
    return false;
  }
}

static bool isShortPcRel(uint16_t emachine, RelType type) {
  switch (emachine) {
  case EM_X86_64:
    return type == R_X86_64_PC8 || type == R_X86_64_PC16;
  case EM_AARCH64:
    return type == R_AARCH64_PREL16 || type == R_AARCH64_LD_PREL_LO19 ||
           type == R_AARCH64_ADR_PREL_LO21 || type == R_AARCH64_TSTBR14 ||
           type == R_AARCH64_CONDBR19;
  case EM_RISCV:
    return type == R_RISCV_JAL || type == R_RISCV_BRANCH ||
           type == R_RISCV_RVC_JUMP || type == R_RISCV_RVC_BRANCH;
  default:
    return false;
  }
}

struct WeightedEdge {
  uint32_t u;
  uint32_t v;
  uint32_t weight;
};

static void
buildRefEdges(const Ctx &ctx, ArrayRef<Group> groups,
              SmallVectorImpl<WeightedEdge> &edges,
              SmallVectorImpl<std::pair<uint32_t, uint32_t>> &must) {
  DenseMap<const SectionBase *, uint32_t> secToGroup;
  for (uint32_t gi = 0; gi < groups.size(); ++gi)
    for (InputSection *s : groups[gi])
      secToGroup[s] = gi;

  DenseMap<uint64_t, uint32_t> weightMap;
  DenseSet<uint64_t> mustSet;

  for (uint32_t ga = 0; ga < groups.size(); ++ga) {
    for (InputSection *s : groups[ga]) {
      for (const Relocation &rel : s->relocs()) {
        if (!rel.sym || !isPcRelForGraph(ctx.arg.emachine, rel.type))
          continue;
        auto *ds = dyn_cast<Defined>(rel.sym);
        if (!ds || !ds->section)
          continue;
        auto it = secToGroup.find(ds->section);
        if (it == secToGroup.end() || it->second == ga)
          continue;
        uint32_t gb = it->second;
        uint32_t u = std::min(ga, gb), v = std::max(ga, gb);
        uint64_t key = (uint64_t(u) << 32) | v;
        ++weightMap[key];
        if (isShortPcRel(ctx.arg.emachine, rel.type))
          mustSet.insert(key);
      }
      // On RISC-V, ensure %pcrel_lo stays in the same chunk as its %pcrel_hi.
      if (ctx.arg.emachine == EM_RISCV) {
        for (const Relocation &rel : s->relocs()) {
          if (rel.type != R_RISCV_PCREL_LO12_I &&
              rel.type != R_RISCV_PCREL_LO12_S)
            continue;
          auto *ds = dyn_cast_or_null<Defined>(rel.sym);
          if (!ds || !ds->section)
            continue;
          auto it = secToGroup.find(ds->section);
          if (it != secToGroup.end() && it->second != ga) {
            uint32_t u = std::min(ga, it->second);
            uint32_t v = std::max(ga, it->second);
            mustSet.insert((uint64_t(u) << 32) | v);
          }
        }
      }
    }
  }

  edges.reserve(weightMap.size());
  for (const auto &[key, wt] : weightMap)
    edges.push_back({uint32_t(key >> 32), uint32_t(key), wt});
  llvm::sort(edges, [](const WeightedEdge &a, const WeightedEdge &b) {
    if (a.weight != b.weight)
      return a.weight > b.weight;
    return std::tie(a.u, a.v) < std::tie(b.u, b.v);
  });

  must.reserve(mustSet.size());
  for (uint64_t key : mustSet)
    must.emplace_back(uint32_t(key >> 32), uint32_t(key));
  llvm::sort(must);
}

static SmallVector<SmallVector<uint32_t, 2>, 0>
buildMustLinkItems(size_t numGroups,
                   ArrayRef<std::pair<uint32_t, uint32_t>> must) {
  SmallVector<uint32_t, 0> parent(numGroups);
  for (size_t i = 0; i < numGroups; ++i)
    parent[i] = i;
  auto find = [&](uint32_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (auto [a, b] : must) {
    uint32_t ra = find(a), rb = find(b);
    if (ra != rb)
      parent[std::max(ra, rb)] = std::min(ra, rb);
  }
  DenseMap<uint32_t, uint32_t> rootToIdx;
  SmallVector<SmallVector<uint32_t, 2>, 0> items;
  for (uint32_t i = 0; i < numGroups; ++i) {
    uint32_t r = find(i);
    auto [it, inserted] = rootToIdx.try_emplace(r, items.size());
    if (inserted)
      items.emplace_back();
    items[it->second].push_back(i);
  }
  return items;
}

// Pack groups in link order. Each must-link item in `items` is widened to the
// contiguous range of groups it spans, and ranges are placed as units, so that
// groups which must share a chunk are never split across a chunk boundary. The
// initial packing passes no items (cross-chunk narrow references are diagnosed
// later); the post-relaxation re-pack passes all of them.
static SmallVector<PackedChunk, 0>
packSequential(ArrayRef<Group> groups,
               ArrayRef<SmallVector<uint32_t, 2>> items) {
  SmallVector<uint32_t, 0> rangeEnd(groups.size());
  for (uint32_t gi = 0; gi < groups.size(); ++gi)
    rangeEnd[gi] = gi;
  for (const auto &it : items)
    rangeEnd[it.front()] = std::max(rangeEnd[it.front()], it.back());

  SmallVector<PackedChunk, 0> chunks;
  for (uint32_t lo = 0; lo < groups.size();) {
    uint32_t hi = rangeEnd[lo];
    for (uint32_t gi = lo + 1; gi <= hi; ++gi)
      hi = std::max(hi, rangeEnd[gi]);
    auto placeUnit = [&](uint64_t off) {
      for (uint32_t gi = lo; gi <= hi; ++gi)
        off = placeGroup(groups[gi], off);
      return off;
    };
    auto addMembers = [&](PackedChunk &c) {
      for (uint32_t gi = lo; gi <= hi; ++gi)
        c.members.push_back(gi);
    };
    bool placed = false;
    if (!chunks.empty()) {
      PackedChunk &cur = chunks.back();
      uint64_t end = placeUnit(cur.content);
      if (end + kChunkMinPad <= uint64_t(cur.ngranules) * FGK_GRANULE) {
        addMembers(cur);
        cur.content = end;
        placed = true;
      }
    }
    if (!placed) {
      uint64_t end = placeUnit(0);
      PackedChunk next;
      addMembers(next);
      next.content = end;
      next.ngranules = calcGranules(end, kChunkMinPad);
      chunks.push_back(std::move(next));
    }
    lo = hi + 1;
  }
  return chunks;
}

static SmallVector<PackedChunk, 0>
binpackFfd(ArrayRef<Group> groups, ArrayRef<SmallVector<uint32_t, 2>> items) {
  struct SizedItem {
    uint64_t content;
    uint32_t idx;
    uint32_t firstMember;
  };
  SmallVector<SizedItem, 0> sized;
  sized.reserve(items.size());
  for (uint32_t i = 0; i < items.size(); ++i)
    sized.push_back({layoutGroups(groups, items[i]), i, items[i][0]});
  llvm::sort(sized, [](const SizedItem &a, const SizedItem &b) {
    if (a.content != b.content)
      return a.content > b.content;
    return a.firstMember < b.firstMember;
  });

  struct Bin {
    SmallVector<uint32_t, 4> members;
    uint64_t content = 0;
    uint64_t cap = 0;
  };
  SmallVector<Bin, 0> bins;
  MaxTree tree(sized.size());

  for (const SizedItem &si : sized) {
    const auto &m = items[si.idx];
    int64_t b = tree.first(0, static_cast<int64_t>(si.content));
    bool placed = false;
    while (b >= 0) {
      Bin &bin = bins[b];
      SmallVector<uint32_t, 4> merged;
      merged.reserve(bin.members.size() + m.size());
      std::merge(bin.members.begin(), bin.members.end(), m.begin(), m.end(),
                 std::back_inserter(merged));
      uint64_t ne = layoutGroups(groups, merged);
      if (ne + kChunkMinPad <= bin.cap) {
        bin.members = std::move(merged);
        bin.content = ne;
        tree.set(b, static_cast<int64_t>(bin.cap - kChunkMinPad - ne));
        placed = true;
        break;
      }
      b = tree.first(static_cast<size_t>(b) + 1,
                     static_cast<int64_t>(si.content));
    }
    if (!placed) {
      uint64_t cap =
          uint64_t(calcGranules(si.content, kChunkMinPad)) * FGK_GRANULE;
      Bin nb;
      nb.members.assign(m.begin(), m.end());
      nb.content = si.content;
      nb.cap = cap;
      bins.push_back(std::move(nb));
      tree.set(bins.size() - 1,
               static_cast<int64_t>(cap - kChunkMinPad - si.content));
    }
  }

  llvm::sort(bins, [](const Bin &a, const Bin &b) {
    return a.members[0] < b.members[0];
  });

  SmallVector<PackedChunk, 0> chunks;
  chunks.reserve(bins.size());
  for (Bin &b : bins) {
    PackedChunk c;
    c.members = std::move(b.members);
    c.content = b.content;
    c.ngranules = static_cast<uint32_t>(b.cap >> FGK_GRANULE_SHIFT);
    chunks.push_back(std::move(c));
  }
  return chunks;
}

static SmallVector<PackedChunk, 0>
binpackLinkOrder(ArrayRef<Group> groups,
                 ArrayRef<SmallVector<uint32_t, 2>> items) {
  SmallVector<uint32_t, 0> order(items.size());
  for (uint32_t i = 0; i < items.size(); ++i)
    order[i] = i;
  llvm::sort(order,
             [&](uint32_t a, uint32_t b) { return items[a][0] < items[b][0]; });

  struct Bin {
    SmallVector<uint32_t, 4> members;
    uint64_t content = 0;
    uint64_t cap = 0;
  };
  SmallVector<Bin, 0> bins;

  for (uint32_t idx : order) {
    const auto &m = items[idx];
    uint64_t e = layoutGroups(groups, m);
    size_t startBin = bins.size() > kLinkWindow ? bins.size() - kLinkWindow : 0;
    bool placed = false;
    for (size_t b = startBin; b < bins.size(); ++b) {
      Bin &bin = bins[b];
      if (bin.content + e + kChunkMinPad > bin.cap + 64)
        continue;
      SmallVector<uint32_t, 4> merged;
      merged.reserve(bin.members.size() + m.size());
      std::merge(bin.members.begin(), bin.members.end(), m.begin(), m.end(),
                 std::back_inserter(merged));
      uint64_t ne = layoutGroups(groups, merged);
      if (ne + kChunkMinPad <= bin.cap) {
        bin.members = std::move(merged);
        bin.content = ne;
        placed = true;
        break;
      }
    }
    if (!placed) {
      Bin nb;
      nb.members.assign(m.begin(), m.end());
      nb.content = e;
      nb.cap = uint64_t(calcGranules(e, kChunkMinPad)) * FGK_GRANULE;
      bins.push_back(std::move(nb));
    }
  }

  llvm::sort(bins, [](const Bin &a, const Bin &b) {
    return a.members[0] < b.members[0];
  });

  SmallVector<PackedChunk, 0> chunks;
  chunks.reserve(bins.size());
  for (Bin &b : bins) {
    PackedChunk c;
    c.members = std::move(b.members);
    c.content = b.content;
    c.ngranules = static_cast<uint32_t>(b.cap >> FGK_GRANULE_SHIFT);
    chunks.push_back(std::move(c));
  }
  return chunks;
}

static SmallVector<PackedChunk, 0>
packCallgraph(ArrayRef<Group> groups, ArrayRef<WeightedEdge> edges,
              ArrayRef<SmallVector<uint32_t, 2>> initItems) {
  size_t n = groups.size();
  SmallVector<uint32_t, 0> parent(n);
  SmallVector<SmallVector<uint32_t, 2>, 0> members(n);
  SmallVector<uint64_t, 0> raw(n, 0);
  SmallVector<uint64_t, 0> cap(n, 0);
  SmallVector<bool, 0> alive(n, false);

  for (uint32_t i = 0; i < n; ++i)
    parent[i] = i;

  for (const auto &it : initItems) {
    uint32_t r = it[0];
    alive[r] = true;
    members[r] = it;
    for (uint32_t j : it) {
      parent[j] = r;
      for (InputSection *s : groups[j])
        raw[r] += s->getSize();
    }
    cap[r] =
        uint64_t(calcGranules(layoutGroups(groups, members[r]), kChunkMinPad)) *
        FGK_GRANULE;
  }

  auto find = [&](uint32_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };

  for (const WeightedEdge &e : edges) {
    uint32_t ra = find(e.u), rb = find(e.v);
    if (ra == rb)
      continue;
    if (ra > rb)
      std::swap(ra, rb);
    uint64_t c = std::max(cap[ra], cap[rb]);
    if (raw[ra] + raw[rb] + kChunkMinPad > c)
      continue;
    SmallVector<uint32_t, 2> merged;
    merged.reserve(members[ra].size() + members[rb].size());
    std::merge(members[ra].begin(), members[ra].end(), members[rb].begin(),
               members[rb].end(), std::back_inserter(merged));
    if (layoutGroups(groups, merged) + kChunkMinPad > c)
      continue;
    parent[rb] = ra;
    members[ra] = std::move(merged);
    raw[ra] += raw[rb];
    cap[ra] = c;
    alive[rb] = false;
    members[rb].clear();
  }

  SmallVector<SmallVector<uint32_t, 2>, 0> clusters;
  for (uint32_t i = 0; i < n; ++i)
    if (alive[i])
      clusters.push_back(std::move(members[i]));
  return binpackLinkOrder(groups, clusters);
}

static bool matchesPin(const Ctx &ctx, StringRef name) {
  for (const GlobPattern &pat : ctx.arg.fgkaslrPin)
    if (pat.match(name))
      return true;
  return false;
}
} // namespace

// Public hooks ---------------------------------------------------------------

std::unique_ptr<SyntheticSection> elf::createFgkaslrMetaSection(Ctx &ctx) {
  return std::make_unique<FgkaslrMetaSection>(ctx);
}

std::unique_ptr<SyntheticSection> elf::createFgkaslrRelaSection(Ctx &ctx) {
  return std::make_unique<FgkaslrRelaSection>(ctx);
}

uint64_t elf::fgkaslrTrapUnit(const Ctx &ctx) {
  switch (ctx.arg.emachine) {
  case EM_X86_64:
    return 1;
  case EM_AARCH64:
    return 4;
  case EM_RISCV:
    return 2;
  default:
    return 4;
  }
}

// Pack fgk.groups into chunks, apply --fgkaslr-order to the final packing, and
// install the resulting slot InputSectionDescriptions into .text. `extraMust`
// adds must-link pairs on top of those derived from the input relocations.
static bool packAndInstall(Ctx &ctx, FgkaslrContext &fgk,
                           ArrayRef<std::pair<uint32_t, uint32_t>> extraMust,
                           bool repack) {
  ArrayRef<Group> groups = fgk.groups;
  SmallVector<WeightedEdge, 0> edges;
  SmallVector<std::pair<uint32_t, uint32_t>, 0> must;
  buildRefEdges(ctx, groups, edges, must);
  if (!extraMust.empty()) {
    must.append(extraMust.begin(), extraMust.end());
    llvm::sort(must);
    must.erase(llvm::unique(must), must.end());
  }
  auto mustItems = buildMustLinkItems(groups.size(), must);

  SmallVector<PackedChunk, 0> canonChunks;
  switch (ctx.arg.fgkaslrPolicy) {
  case FgkaslrPolicy::Sequential:
    canonChunks =
        packSequential(groups, repack ? ArrayRef(mustItems)
                                      : ArrayRef<SmallVector<uint32_t, 2>>());
    break;
  case FgkaslrPolicy::Ffd:
    canonChunks = binpackFfd(groups, mustItems);
    break;
  case FgkaslrPolicy::Callgraph:
    canonChunks = packCallgraph(groups, edges, mustItems);
    break;
  }

  uint32_t nchunks = canonChunks.size();
  SmallVector<uint32_t, 0> slotOrder(nchunks);
  for (uint32_t i = 0; i < nchunks; ++i)
    slotOrder[i] = i;

  bool applyOrder = repack || !fgk.repackPending;
  if (applyOrder && !ctx.arg.fgkaslrOrder.empty()) {
    ErrorOr<std::unique_ptr<MemoryBuffer>> mbOrErr =
        MemoryBuffer::getFile(ctx.arg.fgkaslrOrder);
    if (!mbOrErr) {
      ErrAlways(ctx) << "--fgkaslr-order=" << ctx.arg.fgkaslrOrder << ": "
                     << mbOrErr.getError().message();
      return false;
    }
    slotOrder.clear();
    SmallVector<bool, 0> seen(nchunks, false);
    for (StringRef rawLine : args::getLines((*mbOrErr)->getMemBufferRef())) {
      StringRef line = rawLine.split('#').first.trim();
      if (line.empty())
        continue;
      uint32_t idx = 0;
      if (!to_integer(line, idx, 10) || idx >= nchunks || seen[idx]) {
        ErrAlways(ctx) << "--fgkaslr-order=" << ctx.arg.fgkaslrOrder
                       << ": not a valid permutation of 0.." << (nchunks - 1);
        return false;
      }
      seen[idx] = true;
      slotOrder.push_back(idx);
    }
    if (slotOrder.size() != nchunks) {
      ErrAlways(ctx) << "--fgkaslr-order=" << ctx.arg.fgkaslrOrder
                     << ": expected " << nchunks << " chunk indices, got "
                     << slotOrder.size();
      return false;
    }
  }

  // Rebuild .text commands with pinned head, [__fgkaslr_start], chunk ISDs,
  // [__fgkaslr_end], and pinned tail.
  SmallVector<SectionCommand *, 0> newCmds;
  newCmds.append(fgk.headCmds.begin(), fgk.headCmds.end());
  if (fgk.pinIsd)
    newCmds.push_back(fgk.pinIsd);
  if (fgk.startAssign)
    newCmds.push_back(fgk.startAssign);

  fgk.slots.assign(nchunks, FgkaslrSlotInfo());
  fgk.sectionToChunk.clear();
  for (uint32_t s = 0; s < nchunks; ++s) {
    uint32_t canonIdx = slotOrder[s];
    auto *isd = make<InputSectionDescription>("");
    isd->isFgkaslrChunk = true;
    isd->isFgkaslrFirstChunk = (s == 0 && !fgk.startAssign);
    isd->fgkaslrSlotIdx = s;
    isd->fgkaslrCanonicalIdx = canonIdx;
    for (uint32_t gi : canonChunks[canonIdx].members) {
      for (InputSection *isec : groups[gi]) {
        isd->sections.push_back(isec);
        fgk.sectionToChunk[isec] = s;
      }
    }
    fgk.slots[s].canonicalIdx = canonIdx;
    newCmds.push_back(isd);
  }

  if (fgk.endAssign)
    newCmds.push_back(fgk.endAssign);
  newCmds.append(fgk.tailCmds.begin(), fgk.tailCmds.end());

  fgk.textSec->commands = std::move(newCmds);
  return true;
}

void elf::fgkaslrCreateChunks(Ctx &ctx) {
  ctx.fgkaslr = std::make_unique<FgkaslrContext>();
  FgkaslrContext &fgk = *ctx.fgkaslr;

  OutputSection *textSec = nullptr;
  for (SectionCommand *cmd : ctx.script->sectionCommands) {
    if (auto *osd = dyn_cast<OutputDesc>(cmd)) {
      if (osd->osec.name == ".text") {
        textSec = &osd->osec;
        break;
      }
    }
  }
  if (!textSec || (textSec->flags & (SHF_ALLOC | SHF_EXECINSTR)) !=
                      (SHF_ALLOC | SHF_EXECINSTR))
    return;

  // Check whether __fgkaslr_start / __fgkaslr_end appear anywhere in the
  // script outside .text.
  auto hasSymOutsideText = [&](StringRef symName) {
    for (SectionCommand *cmd : ctx.script->sectionCommands) {
      if (auto *assign = dyn_cast<SymbolAssignment>(cmd)) {
        if (assign->name == symName)
          return true;
      } else if (auto *osd = dyn_cast<OutputDesc>(cmd)) {
        if (&osd->osec == textSec)
          continue;
        for (SectionCommand *sub : osd->osec.commands)
          if (auto *assign = dyn_cast<SymbolAssignment>(sub))
            if (assign->name == symName)
              return true;
      }
    }
    return false;
  };

  ssize_t startIdx = -1, endIdx = -1;
  for (size_t i = 0; i < textSec->commands.size(); ++i) {
    if (auto *assign = dyn_cast<SymbolAssignment>(textSec->commands[i])) {
      if (assign->name == "__fgkaslr_start") {
        if (startIdx != -1) {
          ErrAlways(ctx) << assign->location
                         << ": -z fgkaslr: duplicate __fgkaslr_start in .text";
          return;
        }
        startIdx = static_cast<ssize_t>(i);
      } else if (assign->name == "__fgkaslr_end") {
        if (endIdx != -1) {
          ErrAlways(ctx) << assign->location
                         << ": -z fgkaslr: duplicate __fgkaslr_end in .text";
          return;
        }
        endIdx = static_cast<ssize_t>(i);
      }
    }
  }

  if (hasSymOutsideText("__fgkaslr_start") ||
      hasSymOutsideText("__fgkaslr_end") ||
      (startIdx == -1) != (endIdx == -1) ||
      (startIdx != -1 && endIdx < startIdx)) {
    ErrAlways(ctx) << "-z fgkaslr: __fgkaslr_start and __fgkaslr_end must both "
                      "be defined in .text in ascending order";
    return;
  }

  SmallVector<SectionCommand *, 0> headCmds;
  SmallVector<SectionCommand *, 0> tailCmds;
  SymbolAssignment *startAssign = nullptr;
  SymbolAssignment *endAssign = nullptr;
  SmallVector<InputSection *, 0> pinnedSections;
  SmallVector<InputSection *, 0> regionSections;

  if (startIdx != -1) {
    fgk.hasExplicitBounds = true;
    startAssign = cast<SymbolAssignment>(textSec->commands[startIdx]);
    endAssign = cast<SymbolAssignment>(textSec->commands[endIdx]);

    for (ssize_t i = 0; i < startIdx; ++i)
      headCmds.push_back(textSec->commands[i]);
    for (size_t i = static_cast<size_t>(endIdx) + 1;
         i < textSec->commands.size(); ++i)
      tailCmds.push_back(textSec->commands[i]);

    for (ssize_t i = startIdx + 1; i < endIdx; ++i) {
      SectionCommand *cmd = textSec->commands[i];
      if (auto *assign = dyn_cast<SymbolAssignment>(cmd)) {
        ErrAlways(ctx) << assign->location
                       << ": -z fgkaslr: symbol or location assignment '"
                       << assign->name
                       << "' is not allowed inside [__fgkaslr_start, "
                          "__fgkaslr_end)";
        return;
      }
      if (auto *bc = dyn_cast<ByteCommand>(cmd)) {
        ErrAlways(ctx) << "-z fgkaslr: data command '" << bc->commandString
                       << "' is not allowed inside [__fgkaslr_start, "
                          "__fgkaslr_end)";
        return;
      }
      auto *isd = cast<InputSectionDescription>(cmd);
      for (InputSection *isec : isd->sections) {
        if (matchesPin(ctx, isec->name)) {
          pinnedSections.push_back(isec);
          continue;
        }
        if (isec->addralign > FGK_GRANULE) {
          ErrAlways(ctx) << "-z fgkaslr: input section " << isec
                         << " has alignment " << isec->addralign
                         << " > 4096 inside randomized region";
          return;
        }
        if (isec->type == SHT_NOBITS) {
          ErrAlways(ctx) << "-z fgkaslr: SHT_NOBITS section " << isec
                         << " is not allowed inside randomized region";
          return;
        }
        regionSections.push_back(isec);
      }
    }
  } else {
    // Implicit .text mode: pin e_entry's input section and --fgkaslr-pin
    // matches in the head; randomize the rest.
    const SectionBase *entrySec = nullptr;
    if (!ctx.arg.entry.empty())
      if (Symbol *sym = ctx.symtab->find(ctx.arg.entry))
        if (auto *ds = dyn_cast<Defined>(sym))
          entrySec = ds->section;

    // Partition commands: leading assignments before any unpinned section stay
    // in head; trailing assignments after all unpinned sections stay in tail;
    // any assignment or ByteCommand strictly between unpinned sections errors.
    bool seenUnpinned = false;
    SmallVector<SectionCommand *, 0> pendingCmds;
    for (SectionCommand *cmd : textSec->commands) {
      if (isa<SymbolAssignment>(cmd) || isa<ByteCommand>(cmd)) {
        if (!seenUnpinned)
          headCmds.push_back(cmd);
        else
          pendingCmds.push_back(cmd);
        continue;
      }
      auto *isd = cast<InputSectionDescription>(cmd);
      for (InputSection *isec : isd->sections) {
        if (isec == entrySec || matchesPin(ctx, isec->name)) {
          pinnedSections.push_back(isec);
          continue;
        }
        if (!pendingCmds.empty()) {
          if (auto *assign = dyn_cast<SymbolAssignment>(pendingCmds.front()))
            ErrAlways(ctx) << assign->location
                           << ": -z fgkaslr: symbol or location assignment '"
                           << assign->name
                           << "' is not allowed inside randomized .text";
          else
            ErrAlways(ctx)
                << "-z fgkaslr: data command is not allowed inside randomized "
                   ".text";
          return;
        }
        if (isec->addralign > FGK_GRANULE) {
          ErrAlways(ctx) << "-z fgkaslr: input section " << isec
                         << " has alignment " << isec->addralign
                         << " > 4096 inside randomized .text";
          return;
        }
        if (isec->type == SHT_NOBITS) {
          ErrAlways(ctx) << "-z fgkaslr: SHT_NOBITS section " << isec
                         << " is not allowed inside randomized .text";
          return;
        }
        seenUnpinned = true;
        regionSections.push_back(isec);
      }
    }
    tailCmds = std::move(pendingCmds);
  }

  size_t nonEmptyCount = llvm::count_if(
      regionSections, [](InputSection *s) { return s->getSize() > 0; });
  if (nonEmptyCount == 0 || errCount(ctx) > 0)
    return;

  // Build atomic groups: attach zero-size sections to an adjacent non-empty
  // section so no empty chunk is ever formed and zero-size section symbols map
  // cleanly to that chunk.
  SmallVector<Group, 0> groups;
  groups.reserve(nonEmptyCount);
  SmallVector<InputSection *, 2> leadingZero;
  for (InputSection *isec : regionSections) {
    if (isec->getSize() == 0) {
      if (groups.empty())
        leadingZero.push_back(isec);
      else
        groups.back().push_back(isec);
    } else {
      Group g;
      if (!leadingZero.empty()) {
        g.append(leadingZero.begin(), leadingZero.end());
        leadingZero.clear();
      }
      g.push_back(isec);
      groups.push_back(std::move(g));
    }
  }

  fgk.groups = std::move(groups);
  fgk.headCmds = std::move(headCmds);
  fgk.tailCmds = std::move(tailCmds);
  fgk.startAssign = startAssign;
  fgk.endAssign = endAssign;
  if (startAssign)
    startAssign->isFgkaslrStart = true;
  if (!pinnedSections.empty()) {
    fgk.pinIsd = make<InputSectionDescription>("");
    fgk.pinIsd->sections = std::move(pinnedSections);
  }
  fgk.textSec = textSec;

  // RISC-V linker relaxation shrinks code within chunks after this initial
  // packing, which is based on unrelaxed section sizes. Re-pack once
  // relaxation has converged (fgkaslrRepackChunks), and only apply
  // --fgkaslr-order to that final packing.
  fgk.repackPending = ctx.arg.emachine == EM_RISCV;
  if (!packAndInstall(ctx, fgk, {}, /*repack=*/false))
    return;

  textSec->addralign = std::max<uint32_t>(textSec->addralign, FGK_GRANULE);
  fgk.active = true;
}

// Called by RISCV::relaxOnce once relaxation of the initial packing has
// converged. Re-pack the randomized region using the relaxed section sizes,
// keeping every caller/callee pair whose call was relaxed to JAL or C.J in the
// same chunk, since those encodings cannot be fixed up across chunks.
void elf::fgkaslrRepackChunks(Ctx &ctx) {
  FgkaslrContext &fgk = *ctx.fgkaslr;
  fgk.repackPending = false;

  DenseMap<const SectionBase *, uint32_t> secToGroup;
  for (uint32_t gi = 0; gi < fgk.groups.size(); ++gi)
    for (InputSection *s : fgk.groups[gi])
      secToGroup[s] = gi;

  SmallVector<std::pair<uint32_t, uint32_t>, 0> relaxedMust;
  for (uint32_t ga = 0; ga < fgk.groups.size(); ++ga) {
    for (InputSection *s : fgk.groups[ga]) {
      if (!s->relaxAux || !s->relaxAux->relocTypes)
        continue;
      for (auto [i, rel] : llvm::enumerate(s->relocs())) {
        RelType t = s->relaxAux->relocTypes[i];
        if (t != R_RISCV_JAL && t != R_RISCV_RVC_JUMP)
          continue;
        auto *ds = dyn_cast_or_null<Defined>(rel.sym);
        if (!ds || !ds->section)
          continue;
        auto it = secToGroup.find(ds->section);
        if (it == secToGroup.end() || it->second == ga)
          continue;
        relaxedMust.emplace_back(std::min(ga, it->second),
                                 std::max(ga, it->second));
      }
    }
  }

  packAndInstall(ctx, fgk, relaxedMust, /*repack=*/true);
  fgk.reordered = true;
}

void elf::fgkaslrBeginAssignText(Ctx &ctx, OutputSection *sec) {
  if (!fgkaslrIsTextSec(ctx, sec))
    return;
  FgkaslrContext &fgk = *ctx.fgkaslr;
  fgk.pinnedHeadEndOff = 0;
  fgk.randStartOff = 0;
  fgk.randStartVA = 0;
  fgk.randSize = 0;
}

void elf::fgkaslrAlignRandStart(Ctx &ctx, OutputSection *sec, uint64_t &dot) {
  FgkaslrContext &fgk = *ctx.fgkaslr;
  uint64_t headLen = dot - sec->addr;
  fgk.pinnedHeadEndOff = headLen;
  uint64_t minTrap = headLen > 0 ? fgkaslrTrapUnit(ctx) : 0;
  dot = alignToPowerOf2(dot + minTrap, FGK_GRANULE);
  fgk.randStartOff = dot - sec->addr;
  fgk.randStartVA = dot;
}

void elf::fgkaslrRecordChunkLayout(Ctx &ctx, uint32_t slotIdx,
                                   ArrayRef<InputSection *> secs,
                                   uint64_t startOff, uint64_t contentEndOff,
                                   uint64_t endOff) {
  FgkaslrContext &fgk = *ctx.fgkaslr;
  FgkaslrSlotInfo &slot = fgk.slots[slotIdx];
  slot.startOff = startOff;
  slot.contentEndOff = contentEndOff;
  slot.endOff = endOff;
  slot.firstGranule =
      static_cast<uint32_t>((startOff - fgk.randStartOff) >> FGK_GRANULE_SHIFT);
  slot.ngranules =
      static_cast<uint32_t>((endOff - startOff) >> FGK_GRANULE_SHIFT);
  for (InputSection *isec : secs)
    fgk.sectionToChunk[isec] = slotIdx;
  if (slotIdx + 1 == fgk.slots.size())
    fgk.randSize = endOff - fgk.randStartOff;
}

bool elf::fgkaslrIsTextSec(const Ctx &ctx, const OutputSection *sec) {
  return ctx.fgkaslr && ctx.fgkaslr->active && ctx.fgkaslr->textSec == sec;
}

static void fillPattern4(uint8_t *buf, size_t len,
                         const std::array<uint8_t, 4> &pat) {
  size_t i = 0;
  for (; i + 4 <= len; i += 4)
    memcpy(buf + i, pat.data(), 4);
  if (i < len)
    memcpy(buf + i, pat.data(), len - i);
}

void elf::fgkaslrFillGap(const Ctx &ctx, uint8_t *secBuf, uint64_t gapStartOff,
                         uint64_t gapEndOff,
                         const std::array<uint8_t, 4> &defaultFiller,
                         bool defaultNonZero, bool nopFiller) {
  if (gapStartOff >= gapEndOff)
    return;
  const FgkaslrContext &fgk = *ctx.fgkaslr;
  uint64_t trapLo =
      fgk.pinnedHeadEndOff > 0 ? fgk.pinnedHeadEndOff : fgk.randStartOff;
  uint64_t trapHi = fgk.randStartOff + fgk.randSize;

  // Split [gapStartOff, gapEndOff) around [trapLo, trapHi): inside [trapLo,
  // trapHi) we always write ctx.target->trapInstr (even if a custom =FILLEXPR
  // was placed on .text).
  auto fillDefault = [&](uint64_t a, uint64_t b) {
    if (a >= b || !defaultNonZero)
      return;
    fillPattern4(secBuf + a, b - a, defaultFiller);
  };

  if (gapEndOff <= trapLo || gapStartOff >= trapHi) {
    if (!nopFiller)
      fillDefault(gapStartOff, gapEndOff);
    return;
  }

  if (gapStartOff < trapLo && !nopFiller)
    fillDefault(gapStartOff, trapLo);
  uint64_t midLo = std::max(gapStartOff, trapLo);
  uint64_t midHi = std::min(gapEndOff, trapHi);
  if (midLo < midHi)
    fillPattern4(secBuf + midLo, midHi - midLo, ctx.target->trapInstr);
  if (gapEndOff > trapHi && !nopFiller)
    fillDefault(trapHi, gapEndOff);
}

uint32_t elf::fgkaslrGetSectionChunk(const Ctx &ctx, const SectionBase *sec) {
  if (!ctx.fgkaslr || !ctx.fgkaslr->active || !sec)
    return FGK_CHUNK_NONE;
  auto it = ctx.fgkaslr->sectionToChunk.find(sec);
  return it != ctx.fgkaslr->sectionToChunk.end() ? it->second : FGK_CHUNK_NONE;
}

uint64_t elf::fgkaslrGetCanonicalVA(const Ctx &ctx, const InputSection *isec,
                                    uint64_t off) {
  uint32_t slotIdx = fgkaslrGetSectionChunk(ctx, isec);
  if (slotIdx == FGK_CHUNK_NONE)
    return isec->getVA(off);
  const FgkaslrContext &fgk = *ctx.fgkaslr;
  uint32_t myCanon = fgk.slots[slotIdx].canonicalIdx;
  uint64_t canonGranules = 0;
  for (const FgkaslrSlotInfo &s : fgk.slots)
    if (s.canonicalIdx < myCanon)
      canonGranules += s.ngranules;
  uint64_t offInChunk = isec->outSecOff - fgk.slots[slotIdx].startOff + off;
  return fgk.randStartVA + (canonGranules << FGK_GRANULE_SHIFT) + offInChunk;
}

// Half-open chunk lookup by canonical VA (used for place VA lookup and BYADDR).
uint32_t elf::fgkaslrGetChunkOfVA(const Ctx &ctx, uint64_t va) {
  if (!ctx.fgkaslr || !ctx.fgkaslr->active)
    return FGK_CHUNK_NONE;
  const FgkaslrContext &fgk = *ctx.fgkaslr;
  if (va < fgk.randStartVA || va - fgk.randStartVA >= fgk.randSize)
    return FGK_CHUNK_NONE;
  uint64_t off = va - fgk.textSec->addr;
  // Binary search slots by endOff.
  auto it = llvm::upper_bound(
      fgk.slots, off,
      [](uint64_t o, const FgkaslrSlotInfo &s) { return o < s.endOff; });
  if (it == fgk.slots.end())
    return FGK_CHUNK_NONE;
  return static_cast<uint32_t>(it - fgk.slots.begin());
}

// Anchor+offset target lookup (design §9): if S is defined in a randomized
// input section, return its chunk regardless of A; otherwise look up S + A
// within each chunk's [startOff, contentEndOff] (excluding the >=16-byte trap
// pad so biased references to pinned tail start resolve to FGK_CHUNK_NONE).
uint32_t elf::fgkaslrTargetChunk(const Ctx &ctx, const Symbol *sym,
                                 int64_t addend, uint64_t targetVA) {
  if (!ctx.fgkaslr || !ctx.fgkaslr->active)
    return FGK_CHUNK_NONE;
  const FgkaslrContext &fgk = *ctx.fgkaslr;
  if (sym) {
    if (sym->isUndefined())
      return FGK_CHUNK_NONE;
    if (auto *ds = dyn_cast<Defined>(sym)) {
      if (ds->section) {
        uint32_t c = fgkaslrGetSectionChunk(ctx, ds->section);
        if (c != FGK_CHUNK_NONE)
          return c;
        // If S is defined in a distinct input section outside randomized chunks
        // (e.g. a pinned .text input section or .rodata input section), only
        // anchor+offset via an OutputSection/script symbol (like _text) or
        // large cross-section offset can enter [randStartVA, randEndVA).
        // Checking [startOff, contentEndOff] handles both cleanly: a biased
        // reference to pinned tail start lands in the 16-byte trap guard
        // (> contentEndOff) and returns FGK_CHUNK_NONE.
      }
    }
  }

  if (targetVA < fgk.randStartVA || targetVA - fgk.randStartVA >= fgk.randSize)
    return FGK_CHUNK_NONE;
  uint64_t off = targetVA - fgk.textSec->addr;
  auto it = llvm::upper_bound(
      fgk.slots, off,
      [](uint64_t o, const FgkaslrSlotInfo &s) { return o < s.endOff; });
  if (it == fgk.slots.end())
    return FGK_CHUNK_NONE;
  if (off >= it->startOff && off <= it->contentEndOff)
    return static_cast<uint32_t>(it - fgk.slots.begin());
  return FGK_CHUNK_NONE;
}

bool elf::fgkaslrSameChunk(Ctx &ctx, const SectionBase *placeSec,
                           const Symbol &sym, int64_t addend) {
  if (!ctx.fgkaslr || !ctx.fgkaslr->active)
    return true;
  uint32_t pc = fgkaslrGetSectionChunk(ctx, placeSec);
  uint32_t tc = fgkaslrTargetChunk(ctx, &sym, addend, sym.getVA(ctx, addend));
  return pc == tc;
}

static bool fitsWorstCaseRange(const FgkaslrContext &fgk, uint64_t srcVA,
                               uint32_t srcChunk, uint64_t dstVA,
                               uint32_t dstChunk, int64_t minDisp,
                               int64_t maxDisp) {
  if (srcChunk == dstChunk)
    return true;
  uint64_t rLo = fgk.randStartVA;
  uint64_t rHi = fgk.randStartVA + fgk.randSize - 1;
  uint64_t cLo = srcChunk != FGK_CHUNK_NONE ? rLo : srcVA;
  uint64_t cHi = srcChunk != FGK_CHUNK_NONE ? rHi : srcVA;
  uint64_t tLo = dstChunk != FGK_CHUNK_NONE ? rLo : dstVA;
  uint64_t tHi = dstChunk != FGK_CHUNK_NONE ? rHi : dstVA;
  int64_t worstMin = static_cast<int64_t>(tLo - cHi);
  int64_t worstMax = static_cast<int64_t>(tHi - cLo);
  return worstMin >= minDisp && worstMax <= maxDisp;
}

bool elf::fgkaslrNeedsCrossChunkThunk(Ctx &ctx, uint64_t branchAddr,
                                      const Symbol &s, int64_t a) {
  if (!ctx.fgkaslr || !ctx.fgkaslr->active || s.isUndefined())
    return false;
  const FgkaslrContext &fgk = *ctx.fgkaslr;
  uint32_t callerChunk = fgkaslrGetChunkOfVA(ctx, branchAddr);
  uint64_t dst = s.isInPlt(ctx) ? s.getPltVA(ctx) : s.getVA(ctx, a);
  uint32_t targetChunk =
      s.isInPlt(ctx) ? FGK_CHUNK_NONE : fgkaslrTargetChunk(ctx, &s, a, dst);
  if (callerChunk == targetChunk)
    return false;
  return !fitsWorstCaseRange(fgk, branchAddr, callerChunk, dst, targetChunk,
                             -(1LL << 27), (1LL << 27) - 4);
}

bool elf::fgkaslrCanUseShortThunk(Ctx &ctx, const SectionBase &thunkSec,
                                  const Symbol &dest, int64_t addend) {
  if (!ctx.fgkaslr || !ctx.fgkaslr->active)
    return true;
  const FgkaslrContext &fgk = *ctx.fgkaslr;
  uint32_t thunkChunk = fgkaslrGetSectionChunk(ctx, &thunkSec);
  uint64_t srcVA = thunkSec.getOutputSection()->addr +
                   cast<InputSection>(thunkSec).outSecOff;
  uint64_t dstVA =
      dest.isInPlt(ctx) ? dest.getPltVA(ctx) : dest.getVA(ctx, addend);
  uint32_t dstChunk = dest.isInPlt(ctx)
                          ? FGK_CHUNK_NONE
                          : fgkaslrTargetChunk(ctx, &dest, addend, dstVA);
  return fitsWorstCaseRange(fgk, srcVA, thunkChunk, dstVA, dstChunk,
                            -(1LL << 27), (1LL << 27) - 4);
}

void elf::fgkaslrClearThunkRelocs(Ctx &ctx) {
  if (ctx.fgkaslr)
    ctx.fgkaslr->thunkRelocs.clear();
}

void elf::fgkaslrRecordThunkReloc(Ctx &ctx, const ThunkSection &tsec,
                                  uint64_t offInThunkSec, uint8_t kind,
                                  const Symbol &dest, int64_t addend) {
  if (ctx.fgkaslr && ctx.fgkaslr->active)
    ctx.fgkaslr->thunkRelocs.push_back(
        {&tsec, offInThunkSec, kind, &dest, addend});
}

// Metadata & Packed Stream Emission ------------------------------------------

namespace {
static uint8_t abs64RelocKind(uint16_t em) {
  return (em == EM_X86_64 || em == EM_AARCH64 || em == EM_RISCV) ? FGK_ABS64
                                                                 : FGK_NONE;
}

static unsigned relocWidth(uint8_t kind) {
  switch (kind) {
  case FGK_ABS64:
  case FGK_REL64:
    return 8;
  case FGK_ABS32:
  case FGK_REL32:
  case FGK_X86_64_32S:
  case FGK_AARCH64_ADR_PREL_PG_HI21:
  case FGK_AARCH64_ADR_PREL_PG_HI21_NC:
  case FGK_AARCH64_JUMP26:
  case FGK_AARCH64_CALL26:
  case FGK_RISCV_PCREL_HI20:
    return 4;
  default:
    return 0;
  }
}

static bool isRelocPcRel(uint8_t kind) {
  switch (kind) {
  case FGK_REL32:
  case FGK_REL64:
  case FGK_AARCH64_ADR_PREL_PG_HI21:
  case FGK_AARCH64_ADR_PREL_PG_HI21_NC:
  case FGK_AARCH64_JUMP26:
  case FGK_AARCH64_CALL26:
  case FGK_RISCV_PCREL_HI20:
    return true;
  default:
    return false;
  }
}

static unsigned fieldKindWidth(uint8_t fk) {
  switch (fk) {
  case FGK_FK_REL32:
  case FGK_FK_SOFF32:
  case FGK_FK_UOFF32:
  case FGK_FK_ABS32:
    return 4;
  case FGK_FK_ABS64:
    return 8;
  default:
    return 0;
  }
}

static bool fieldMatchesReloc(uint8_t fk, uint8_t kind) {
  switch (fk) {
  case FGK_FK_REL32:
    return kind == FGK_REL32;
  case FGK_FK_ABS32:
    return kind == FGK_ABS32 || kind == FGK_X86_64_32S;
  case FGK_FK_ABS64:
    return kind == FGK_ABS64;
  default:
    return false;
  }
}

struct FgkFieldDesc {
  uint16_t offset;
  uint8_t kind;
  uint8_t flags;
};

struct FgkCompanionDesc {
  OutputSection *osec;
  uint64_t offset;
  uint64_t size;
  uint8_t kind;
  uint8_t width;
  uint8_t flags;
  uint8_t strideLog2;
  uint32_t entsize;
  uint32_t stream;
};

struct FgkTableDesc {
  OutputSection *osec = nullptr;
  uint64_t offset = 0;
  uint64_t count = 0;
  uint32_t entsize = 0;
  uint64_t base = 0;
  bool hasKey = false;
  bool isEhFrameHdr = false;
  SmallVector<FgkFieldDesc, 4> fields;
  SmallVector<FgkCompanionDesc, 4> companions;
};

struct RawFgEntry {
  OutputSection *osec = nullptr;
  uint64_t offset = 0;
  uint8_t kind = FGK_NONE;
  uint32_t tchunk = FGK_CHUNK_NONE;
  uint64_t target = 0;
  uint64_t placeVA = 0;
};

static bool checkPcRelWorstCaseRange(Ctx &ctx, const FgkaslrContext &fgk,
                                     const InputSectionBase *placeSec,
                                     uint64_t placeOff, uint64_t placeVA,
                                     uint32_t pc, uint64_t targetVA,
                                     uint32_t tc, uint8_t kind) {
  if (pc == tc)
    return true;
  int64_t minDisp = INT64_MIN, maxDisp = INT64_MAX;
  if (kind == FGK_REL32) {
    minDisp = -(1LL << 31);
    maxDisp = (1LL << 31) - 1;
  } else if (kind == FGK_RISCV_PCREL_HI20) {
    minDisp = -(1LL << 31) - 0x800;
    maxDisp = (1LL << 31) - 0x801;
  } else if (kind == FGK_AARCH64_ADR_PREL_PG_HI21) {
    minDisp = -(1LL << 32) + FGK_GRANULE;
    maxDisp = (1LL << 32) - FGK_GRANULE;
  } else if (kind == FGK_AARCH64_CALL26 || kind == FGK_AARCH64_JUMP26) {
    minDisp = -(1LL << 27);
    maxDisp = (1LL << 27) - 4;
  } else {
    return true;
  }

  if (!fitsWorstCaseRange(fgk, placeVA, pc, targetVA, tc, minDisp, maxDisp)) {
    if (placeSec)
      Err(ctx) << placeSec->getLocation(placeOff)
               << ": -z fgkaslr: cross-chunk PC-relative relocation may "
                  "overflow under chunk permutation";
    else
      Err(ctx) << "-z fgkaslr: cross-chunk PC-relative relocation at 0x"
               << utohexstr(placeVA) << " may overflow under chunk permutation";
    return false;
  }
  return true;
}

static OutputSection *findAllocSectionForRange(const Ctx &ctx, uint64_t start,
                                               uint64_t end) {
  for (OutputSection *osec : ctx.outputSections) {
    if (!(osec->flags & SHF_ALLOC) || osec->type == SHT_NOBITS ||
        osec->size == 0)
      continue;
    if (start >= osec->addr && end <= osec->addr + osec->size)
      return osec;
  }
  return nullptr;
}

static bool overlapsRandRegion(const FgkaslrContext &fgk, uint64_t start,
                               uint64_t end) {
  return start < fgk.randStartVA + fgk.randSize && end > fgk.randStartVA;
}

// Render canonical bytes of [sliceStart, sliceEnd) inside `osec` into `out`.
template <class ELFT>
static void renderOutputSectionSlice(Ctx &ctx, OutputSection *osec,
                                     uint64_t sliceOff, uint64_t sliceSize,
                                     MutableArrayRef<uint8_t> out) {
  memset(out.data(), 0, sliceSize);
  uint64_t sliceEnd = sliceOff + sliceSize;

  if (ctx.in.ehFrameHdr && ctx.in.ehFrameHdr->isNeeded() &&
      ctx.in.ehFrameHdr->getParent() == osec) {
    uint64_t secOff = ctx.in.ehFrameHdr->outSecOff;
    uint64_t secSize = ctx.in.ehFrameHdr->getSize();
    if (secOff < sliceEnd && secOff + secSize > sliceOff) {
      std::vector<uint8_t> tmp(secSize, 0);
      ctx.in.ehFrameHdr->writeTo(tmp.data());
      uint64_t copyLo = std::max(sliceOff, secOff);
      uint64_t copyHi = std::min(sliceEnd, secOff + secSize);
      memcpy(out.data() + (copyLo - sliceOff), tmp.data() + (copyLo - secOff),
             copyHi - copyLo);
    }
  }

  for (SectionCommand *cmd : osec->commands) {
    if (auto *bc = dyn_cast<ByteCommand>(cmd)) {
      if (bc->offset + bc->size <= sliceOff || bc->offset >= sliceEnd)
        continue;
      uint8_t tmp[8] = {};
      uint64_t val = bc->expression().getValue();
      switch (bc->size) {
      case 1:
        tmp[0] = static_cast<uint8_t>(val);
        break;
      case 2:
        write16le(tmp, val);
        break;
      case 4:
        write32le(tmp, val);
        break;
      case 8:
        write64le(tmp, val);
        break;
      }
      uint64_t copyLo = std::max(sliceOff, uint64_t(bc->offset));
      uint64_t copyHi = std::min(sliceEnd, uint64_t(bc->offset) + bc->size);
      memcpy(out.data() + (copyLo - sliceOff),
             tmp + (copyLo - uint64_t(bc->offset)), copyHi - copyLo);
      continue;
    }

    auto *isd = dyn_cast<InputSectionDescription>(cmd);
    if (!isd)
      continue;
    for (InputSection *isec : isd->sections) {
      uint64_t secOff = isec->outSecOff;
      uint64_t secSize = isec->getSize();
      if (secSize == 0 || secOff + secSize <= sliceOff || secOff >= sliceEnd)
        continue;
      if (isa<SyntheticSection>(isec))
        continue;
      std::vector<uint8_t> tmp(secSize, 0);
      ArrayRef<uint8_t> raw = isec->contentMaybeDecompress();
      if (!raw.empty())
        memcpy(tmp.data(), raw.data(), std::min<size_t>(raw.size(), secSize));
      uint64_t isecVA = osec->addr + secOff;
      // Apply static relocations into tmp without triggering getErrorPlace on a
      // temporary buffer.
      ArrayRef<Relocation> rels = isec->relocs();
      for (size_t ri = 0; ri < rels.size(); ++ri) {
        const Relocation &rel = rels[ri];
        if (rel.expr == R_NONE || rel.expr == R_RELAX_HINT ||
            rel.offset >= secSize)
          continue;
        if (ctx.arg.emachine == EM_RISCV && rel.expr == RE_RISCV_ADD) {
          uint64_t v = rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend;
          if (rel.type == R_RISCV_ADD32 || rel.type == R_RISCV_SET32) {
            if (rel.offset + 4 <= secSize)
              write32le(tmp.data() + rel.offset,
                        read32le(tmp.data() + rel.offset) + uint32_t(v));
          } else if (rel.type == R_RISCV_SUB32) {
            if (rel.offset + 4 <= secSize)
              write32le(tmp.data() + rel.offset,
                        read32le(tmp.data() + rel.offset) - uint32_t(v));
          } else if (rel.type == R_RISCV_ADD64) {
            if (rel.offset + 8 <= secSize)
              write64le(tmp.data() + rel.offset,
                        read64le(tmp.data() + rel.offset) + v);
          } else if (rel.type == R_RISCV_SUB64) {
            if (rel.offset + 8 <= secSize)
              write64le(tmp.data() + rel.offset,
                        read64le(tmp.data() + rel.offset) - v);
          }
          continue;
        }
        uint64_t val = isec->getRelocTargetVA(ctx, rel, isecVA + rel.offset);
        // Table fields are 32-bit or 64-bit data words.
        bool is64Rel =
            (ctx.arg.emachine == EM_X86_64 &&
             (rel.type == R_X86_64_64 || rel.type == R_X86_64_PC64)) ||
            (ctx.arg.emachine == EM_AARCH64 &&
             (rel.type == R_AARCH64_ABS64 || rel.type == R_AARCH64_PREL64)) ||
            (ctx.arg.emachine == EM_RISCV && rel.type == R_RISCV_64);
        if (is64Rel) {
          if (rel.offset + 8 <= secSize)
            write64le(tmp.data() + rel.offset, val);
        } else if (rel.offset + 4 <= secSize) {
          write32le(tmp.data() + rel.offset, static_cast<uint32_t>(val));
        }
      }
      uint64_t copyLo = std::max(sliceOff, secOff);
      uint64_t copyHi = std::min(sliceEnd, secOff + secSize);
      memcpy(out.data() + (copyLo - sliceOff), tmp.data() + (copyLo - secOff),
             copyHi - copyLo);
    }
  }
}

// Infer table descriptors (design §7.8) for allocated input sections that
// declare a fixed record size through sh_entsize, so that applications need no
// explicit descriptor for them:
//
//  - A maximal run of such sections, contiguous within one output section and
//    sharing sh_entsize, is a table of sh_entsize-byte records.
//  - Its fields are the record offsets that carry a 32-bit place-relative
//    relocation in every record (R_X86_64_PC32/PLT32, R_AARCH64_PREL32/PLT32,
//    R_RISCV_32_PCREL/PLT32, or a RISC-V ADD32/SUB32 pair subtracting the
//    place). Every field is fixed up by address (FGK_FF_BYADDR), which requires
//    each field's decoded target to lie in the chunk of its relocation target.
//  - If the sections are SHF_LINK_ORDER, the linker has sorted their records by
//    the position of the linked-to sections, so the table is sorted, and the
//    field at record offset 0 becomes its key (FGK_FF_KEY): it must target the
//    chunk of each record's linked-to section.
//
// Tables that don't refer to randomized text need no descriptor, and sections
// covered by an explicit descriptor are skipped. If an unsorted
// candidate does not meet these conditions, it is left to per-relocation FG
// relocations, which is always correct. A sorted (SHF_LINK_ORDER) candidate
// that cannot be described is an error, as its records would no longer be in
// address order after the permutation.
//
// A run of SHF_LINK_ORDER sections without relocations, whose sections are
// linked to the same sections, in the same order and with the same number of
// records, as those of an inferred sorted table, is a PARALLEL companion of
// that table: the linker has placed its records in the same order, so they
// must move with the table's records (e.g. .orc_unwind alongside
// .orc_unwind_ip). Such a run that follows randomized sections but matches no
// sorted table is an error.
static bool inferTableDescriptors(Ctx &ctx, FgkaslrContext &fgk,
                                  SmallVectorImpl<FgkTableDesc> &tables,
                                  ArrayRef<FgkTableDesc> augments) {
  struct Range {
    OutputSection *osec;
    uint64_t lo, hi;
  };
  // Explicit descriptors take precedence; the primary range of a descriptor
  // without fields is the inferred table it adds companions to.
  SmallVector<Range, 0> explicitRanges;
  for (ArrayRef<FgkTableDesc> descs :
       {ArrayRef<FgkTableDesc>(tables), augments})
    for (const FgkTableDesc &td : descs) {
      if (!td.fields.empty())
        explicitRanges.push_back(
            {td.osec, td.offset, td.offset + td.count * td.entsize});
      for (const FgkCompanionDesc &cd : td.companions)
        explicitRanges.push_back({cd.osec, cd.offset, cd.offset + cd.size});
    }
  auto coveredExplicitly = [&](const InputSection *isec) {
    uint64_t lo = isec->outSecOff, hi = lo + isec->getSize();
    return llvm::any_of(explicitRanges, [&](const Range &r) {
      return r.osec == isec->getParent() && lo < r.hi && r.lo < hi;
    });
  };
  auto isCandidate = [&](const InputSection *isec) {
    return !isa<SyntheticSection>(isec) && isec->type == SHT_PROGBITS &&
           (isec->flags & SHF_ALLOC) && !(isec->flags & SHF_EXECINSTR) &&
           isec->entsize != 0 && isec->getSize() != 0 &&
           isec->getSize() % isec->entsize == 0 &&
           ((isec->flags & SHF_LINK_ORDER) || !isec->relocs().empty()) &&
           !coveredExplicitly(isec);
  };

  const uint16_t em = ctx.arg.emachine;
  auto isRel32 = [&](RelType t) {
    switch (em) {
    case EM_X86_64:
      return t == R_X86_64_PC32 || t == R_X86_64_PLT32;
    case EM_AARCH64:
      return t == R_AARCH64_PREL32 || t == R_AARCH64_PLT32;
    case EM_RISCV:
      return t == R_RISCV_32_PCREL || t == R_RISCV_PLT32;
    default:
      return false;
    }
  };

  // Derive the fields of the run [secs], or explain why it can't be described.
  auto describe = [&](OutputSection *osec, ArrayRef<InputSection *> secs,
                      uint64_t lo, uint32_t entsize, bool sorted,
                      FgkTableDesc &td, std::string &why) {
    uint64_t count =
        (secs.back()->outSecOff + secs.back()->getSize() - lo) / entsize;
    SmallVector<uint64_t, 8> fieldCount(entsize, 0);
    SmallVector<uint64_t, 8> lastRecord(entsize, UINT64_MAX);
    bool refersToRandomized = false;
    for (InputSection *isec : secs) {
      uint32_t depChunk = FGK_CHUNK_NONE;
      if (sorted) {
        InputSection *dep = isec->getLinkOrderDep();
        if (!dep) {
          why = "SHF_LINK_ORDER section without a linked-to section";
          return false;
        }
        depChunk = fgkaslrGetSectionChunk(ctx, dep);
      }
      ArrayRef<Relocation> rels = isec->relocs();
      for (size_t ri = 0; ri < rels.size(); ++ri) {
        const Relocation &rel = rels[ri];
        uint64_t placeOff = isec->outSecOff + rel.offset;
        uint64_t placeVA = osec->addr + placeOff;
        uint64_t rec = (placeOff - lo) / entsize;
        uint64_t fo = (placeOff - lo) % entsize;
        const Symbol *sym = rel.sym;
        int64_t addend = rel.addend;
        if (em == EM_RISCV && rel.type == R_RISCV_ADD32) {
          // `.long sym - .`: ADD32 sym paired with SUB32 of the place.
          if (ri + 1 >= rels.size() || rels[ri + 1].type != R_RISCV_SUB32 ||
              rels[ri + 1].offset != rel.offset || !rels[ri + 1].sym ||
              rels[ri + 1].sym->getVA(ctx, rels[ri + 1].addend) != placeVA) {
            why = "ADD32 not paired with a SUB32 of the place";
            return false;
          }
          ++ri;
        } else if (!isRel32(rel.type)) {
          why = "relocation type is not a 32-bit place-relative field";
          return false;
        }
        auto *ds = dyn_cast_or_null<Defined>(sym);
        if (!ds || sym->isPreemptible ||
            (ds->section && !ds->section->isLive())) {
          why = "field does not reference a non-preemptible defined symbol";
          return false;
        }
        if (fo + 4 > entsize) {
          why = "field straddles two records";
          return false;
        }
        if (lastRecord[fo] == rec) {
          why = "two relocations at the same field";
          return false;
        }
        lastRecord[fo] = rec;
        ++fieldCount[fo];
        uint64_t target = sym->getVA(ctx, addend);
        uint32_t tc = fgkaslrTargetChunk(ctx, sym, addend, target);
        refersToRandomized |= tc != FGK_CHUNK_NONE;
        if (fgkaslrGetChunkOfVA(ctx, target) != tc) {
          why = "field target at 0x" + utohexstr(target) +
                " is not attributable to its chunk by address";
          return false;
        }
        if (sorted && fo == 0 && tc != depChunk) {
          why = "key at 0x" + utohexstr(placeVA) +
                " is not in the chunk of its linked-to section";
          return false;
        }
      }
    }
    if (!refersToRandomized) {
      // Nothing in the table moves, so it needs neither a descriptor nor FG
      // relocations.
      why.clear();
      return false;
    }
    td.osec = osec;
    td.offset = lo;
    td.entsize = entsize;
    td.count = count;
    td.hasKey = sorted;
    for (uint32_t fo = 0; fo < entsize; ++fo) {
      if (fieldCount[fo] == 0)
        continue;
      if (fieldCount[fo] != count) {
        why = "field at record offset " + std::to_string(fo) +
              " is not relocated in every record";
        return false;
      }
      if (!td.fields.empty() && fo < td.fields.back().offset + 4u) {
        why = "overlapping fields";
        return false;
      }
      uint8_t flags = FGK_FF_BYADDR | (sorted && fo == 0 ? FGK_FF_KEY : 0);
      td.fields.push_back({uint16_t(fo), FGK_FK_REL32, flags});
    }
    if (td.fields.empty() || (sorted && td.fields.front().offset != 0)) {
      why = sorted ? "no relocated key at record offset 0"
                   : "no relocated fields";
      return false;
    }
    return true;
  };

  // Runs of inferred sorted tables, and SHF_LINK_ORDER runs without
  // relocations (companion candidates).
  struct LinkOrderRun {
    size_t tableIdx;
    OutputSection *osec;
    SmallVector<InputSection *, 0> secs;
  };
  SmallVector<LinkOrderRun, 0> sortedRuns, dataRuns;

  for (OutputSection *osec : ctx.outputSections) {
    if (!(osec->flags & SHF_ALLOC) || osec->type != SHT_PROGBITS ||
        osec == fgk.textSec)
      continue;
    SmallVector<InputSection *, 0> run;
    size_t linkOrderTotal = 0;
    auto flush = [&]() -> bool {
      if (run.empty())
        return true;
      bool sorted = run.front()->flags & SHF_LINK_ORDER;
      uint64_t lo = run.front()->outSecOff;
      uint32_t entsize = run.front()->entsize;
      FgkTableDesc td;
      std::string why;
      bool ok = describe(osec, run, lo, entsize, sorted, td, why);
      if (sorted && (ok || why.empty()) && run.size() != linkOrderTotal) {
        ok = false;
        why = "its records are not contiguous in " + osec->name.str();
      }
      if (sorted && !ok && why.empty() &&
          llvm::all_of(
              run, [](InputSection *isec) { return isec->relocs().empty(); }))
        dataRuns.push_back({0, osec, run});
      if (ok) {
        if (sorted)
          sortedRuns.push_back({tables.size(), osec, run});
        tables.push_back(std::move(td));
      } else if (sorted && !why.empty()) {
        Err(ctx) << "-z fgkaslr: cannot describe SHF_LINK_ORDER table "
                 << run.front() << ": " << why;
        return false;
      }
      run.clear();
      return true;
    };
    for (SectionCommand *cmd : osec->commands)
      if (auto *isd = dyn_cast<InputSectionDescription>(cmd))
        for (InputSection *isec : isd->sections)
          if (isCandidate(isec) && (isec->flags & SHF_LINK_ORDER))
            ++linkOrderTotal;
    for (SectionCommand *cmd : osec->commands) {
      auto *isd = dyn_cast<InputSectionDescription>(cmd);
      if (!isd)
        continue;
      for (InputSection *isec : isd->sections) {
        if (isec->getSize() == 0)
          continue;
        if (!isCandidate(isec)) {
          if (!flush())
            return false;
          continue;
        }
        if (!run.empty() &&
            (isec->entsize != run.front()->entsize ||
             (isec->flags & SHF_LINK_ORDER) !=
                 (run.front()->flags & SHF_LINK_ORDER) ||
             isec->outSecOff != run.back()->outSecOff + run.back()->getSize()))
          if (!flush())
            return false;
        run.push_back(isec);
      }
    }
    if (!flush())
      return false;
  }

  for (const LinkOrderRun &dr : dataRuns) {
    auto matches = [&](const LinkOrderRun &sr) {
      if (sr.secs.size() != dr.secs.size())
        return false;
      uint32_t pe = sr.secs.front()->entsize, ce = dr.secs.front()->entsize;
      for (size_t i = 0, e = dr.secs.size(); i != e; ++i)
        if (dr.secs[i]->getLinkOrderDep() != sr.secs[i]->getLinkOrderDep() ||
            dr.secs[i]->getSize() / ce != sr.secs[i]->getSize() / pe)
          return false;
      return true;
    };
    const LinkOrderRun *sr = llvm::find_if(sortedRuns, matches);
    if (sr != sortedRuns.end()) {
      uint64_t lo = dr.secs.front()->outSecOff;
      uint64_t hi = dr.secs.back()->outSecOff + dr.secs.back()->getSize();
      tables[sr->tableIdx].companions.push_back(
          {dr.osec, lo, hi - lo, FGK_CK_PARALLEL, 0, 0, 0,
           uint32_t(dr.secs.front()->entsize), 0});
      continue;
    }
    for (InputSection *isec : dr.secs) {
      InputSection *dep = isec->getLinkOrderDep();
      if (dep && fgkaslrGetSectionChunk(ctx, dep) != FGK_CHUNK_NONE) {
        Err(ctx) << "-z fgkaslr: cannot describe SHF_LINK_ORDER table "
                 << dr.secs.front()
                 << ": it follows randomized sections, but no sorted table "
                    "is linked to the same sections";
        return false;
      }
    }
  }
  return true;
}

template <class ELFT>
static bool collectTableDescriptors(Ctx &ctx, FgkaslrContext &fgk,
                                    SmallVectorImpl<FgkTableDesc> &tables) {
  // Render [__fgkaslr_tables_start, __fgkaslr_tables_end) bytes in section
  // order. Evaluating raw input relocations via relocateNonAlloc handles both
  // RELR and RELA (--no-apply-dynamic-relocs) links uniformly.
  SmallVector<uint8_t, 0> rawBytes;
  SmallVector<FgkTableDesc, 0> augments;
  Symbol *startSym = ctx.symtab->find("__fgkaslr_tables_start");
  Symbol *endSym = ctx.symtab->find("__fgkaslr_tables_end");
  auto *startDef = dyn_cast_or_null<Defined>(startSym);
  auto *endDef = dyn_cast_or_null<Defined>(endSym);
  if ((startSym && !startDef) || (endSym && !endDef) ||
      (!startDef != !endDef)) {
    Err(ctx) << "-z fgkaslr: __fgkaslr_tables_start and __fgkaslr_tables_end "
                "must both be defined";
    return false;
  }
  if (startDef && endDef) {
    uint64_t tabStart = startDef->getVA(ctx);
    uint64_t tabEnd = endDef->getVA(ctx);
    if (tabEnd < tabStart) {
      Err(ctx) << "-z fgkaslr: __fgkaslr_tables_end (0x" << utohexstr(tabEnd)
               << ") < __fgkaslr_tables_start (0x" << utohexstr(tabStart)
               << ")";
      return false;
    }
    OutputSection *startOS =
        startDef->section ? startDef->section->getOutputSection() : nullptr;
    OutputSection *endOS =
        endDef->section ? endDef->section->getOutputSection() : nullptr;
    if (tabStart == tabEnd) {
      if (!startOS || startOS != endOS || !(startOS->flags & SHF_ALLOC) ||
          startOS->type == SHT_NOBITS ||
          (startOS == fgk.textSec && tabStart >= fgk.randStartVA &&
           tabStart < fgk.randStartVA + fgk.randSize)) {
        Err(ctx) << "-z fgkaslr: [__fgkaslr_tables_start, __fgkaslr_tables_end)"
                    " must lie within one non-randomized SHF_ALLOC PROGBITS "
                    "output section";
        return false;
      }
    } else {
      OutputSection *tabSec = findAllocSectionForRange(ctx, tabStart, tabEnd);
      if (!tabSec || startOS != tabSec || endOS != tabSec ||
          overlapsRandRegion(fgk, tabStart, tabEnd)) {
        Err(ctx) << "-z fgkaslr: [__fgkaslr_tables_start, __fgkaslr_tables_end)"
                    " must lie within one non-randomized SHF_ALLOC PROGBITS "
                    "output section";
        return false;
      }
      uint64_t sliceOff = tabStart - tabSec->addr;
      uint64_t sliceSize = tabEnd - tabStart;
      uint64_t sliceEnd = sliceOff + sliceSize;
      rawBytes.resize(sliceSize, 0);

      for (SectionCommand *cmd : tabSec->commands) {
        if (auto *bc = dyn_cast<ByteCommand>(cmd)) {
          if (bc->offset + bc->size <= sliceOff || bc->offset >= sliceEnd)
            continue;
          uint8_t tmp[8] = {};
          uint64_t val = bc->expression().getValue();
          switch (bc->size) {
          case 1:
            tmp[0] = static_cast<uint8_t>(val);
            break;
          case 2:
            write16le(tmp, val);
            break;
          case 4:
            write32le(tmp, val);
            break;
          case 8:
            write64le(tmp, val);
            break;
          }
          uint64_t copyLo = std::max(sliceOff, uint64_t(bc->offset));
          uint64_t copyHi = std::min(sliceEnd, uint64_t(bc->offset) + bc->size);
          memcpy(rawBytes.data() + (copyLo - sliceOff),
                 tmp + (copyLo - uint64_t(bc->offset)), copyHi - copyLo);
        } else if (auto *isd = dyn_cast<InputSectionDescription>(cmd)) {
          for (InputSection *isec : isd->sections) {
            uint64_t secOff = isec->outSecOff;
            uint64_t secSize = isec->getSize();
            if (secSize == 0 || secOff + secSize <= sliceOff ||
                secOff >= sliceEnd || isa<SyntheticSection>(isec))
              continue;
            std::vector<uint8_t> tmp(secSize, 0);
            ArrayRef<uint8_t> content = isec->contentMaybeDecompress();
            if (!content.empty())
              memcpy(tmp.data(), content.data(),
                     std::min<size_t>(content.size(), secSize));
            invokeOnRelocs(*isec, isec->relocateNonAlloc<ELFT>, ctx,
                           tmp.data());
            uint64_t copyLo = std::max(sliceOff, secOff);
            uint64_t copyHi = std::min(sliceEnd, secOff + secSize);
            memcpy(rawBytes.data() + (copyLo - sliceOff),
                   tmp.data() + (copyLo - secOff), copyHi - copyLo);
          }
        }
      }
    }
  }

  size_t pos = 0;
  while (pos < rawBytes.size()) {
    if (pos + 8 <= rawBytes.size() && read64le(rawBytes.data() + pos) == 0) {
      pos += 8;
      continue;
    }
    if (rawBytes.size() - pos < 40) {
      Err(ctx) << "-z fgkaslr: truncated FG-KASLR table descriptor record";
      return false;
    }
    const uint8_t *p = rawBytes.data() + pos;
    uint32_t magic = read32le(p + 0);
    uint16_t version = read16le(p + 4);
    uint16_t flags = read16le(p + 6);
    uint64_t start = read64le(p + 8);
    uint64_t end = read64le(p + 16);
    uint64_t base = read64le(p + 24);
    uint32_t entsize = read32le(p + 32);
    uint16_t nfields = read16le(p + 36);
    uint16_t ncompanions = read16le(p + 38);

    if (magic != FGK_IN_TABLE_MAGIC || version != FGK_IN_TABLE_VER ||
        flags != 0) {
      Err(ctx) << "-z fgkaslr: invalid FG-KASLR table descriptor header "
                  "(magic=0x"
               << utohexstr(magic) << ", version=" << version
               << ", flags=" << flags << ")";
      return false;
    }

    size_t fieldsBytes = alignTo(size_t(nfields) * 4, 8);
    size_t recSize = 40 + fieldsBytes + size_t(ncompanions) * 24;
    if (rawBytes.size() - pos < recSize) {
      Err(ctx) << "-z fgkaslr: truncated FG-KASLR table descriptor payload";
      return false;
    }

    for (size_t pad = size_t(nfields) * 4; pad < fieldsBytes; ++pad) {
      if (p[40 + pad] != 0) {
        Err(ctx) << "-z fgkaslr: non-zero padding in FG-KASLR table descriptor";
        return false;
      }
    }

    pos += recSize;
    if (start == end)
      continue;
    if (end < start) {
      Err(ctx) << "-z fgkaslr: FG-KASLR table descriptor has end < start";
      return false;
    }
    if (entsize == 0 || (end - start) % entsize != 0) {
      Err(ctx) << "-z fgkaslr: FG-KASLR table size (0x"
               << utohexstr(end - start) << ") is not a multiple of entsize ("
               << entsize << ")";
      return false;
    }
    OutputSection *priSec = findAllocSectionForRange(ctx, start, end);
    if (!priSec || overlapsRandRegion(fgk, start, end)) {
      Err(ctx) << "-z fgkaslr: FG-KASLR table range [0x" << utohexstr(start)
               << ", 0x" << utohexstr(end)
               << ") must lie within one non-randomized SHF_ALLOC PROGBITS "
                  "output section";
      return false;
    }

    FgkTableDesc td;
    td.osec = priSec;
    td.offset = start - priSec->addr;
    td.entsize = entsize;
    td.count = (end - start) / entsize;
    td.base = base;

    // A descriptor without fields adds companions to the sorted table that
    // is inferred for the same range.
    bool augment = nfields == 0;
    if (augment && ncompanions == 0) {
      Err(ctx) << "-z fgkaslr: FG-KASLR table descriptor has neither fields "
                  "nor companions";
      return false;
    }

    bool usesBase = false;
    bool hasByAddr = false;
    uint32_t keyCount = 0;
    const uint8_t *fp = p + 40;
    for (uint16_t fi = 0; fi < nfields; ++fi, fp += 4) {
      FgkFieldDesc fd{read16le(fp + 0), fp[2], fp[3]};
      unsigned fw = fieldKindWidth(fd.kind);
      if (fw == 0 || (fd.flags & ~(FGK_FF_KEY | FGK_FF_BYADDR)) != 0 ||
          uint64_t(fd.offset) + fw > entsize) {
        Err(ctx) << "-z fgkaslr: invalid field descriptor in FG-KASLR table "
                    "descriptor";
        return false;
      }
      if (fd.flags & FGK_FF_KEY)
        ++keyCount;
      if (fd.flags & FGK_FF_BYADDR)
        hasByAddr = true;
      if (fd.kind == FGK_FK_SOFF32 || fd.kind == FGK_FK_UOFF32)
        usesBase = true;
      for (const FgkFieldDesc &prev : td.fields) {
        unsigned pw = fieldKindWidth(prev.kind);
        if (fd.offset < prev.offset + pw && prev.offset < fd.offset + fw) {
          Err(ctx) << "-z fgkaslr: overlapping fields in FG-KASLR table "
                      "descriptor";
          return false;
        }
      }
      td.fields.push_back(fd);
    }

    if (keyCount > 1) {
      Err(ctx) << "-z fgkaslr: multiple FGK_FF_KEY fields in table descriptor";
      return false;
    }
    td.hasKey = (keyCount == 1);
    if (!augment && !td.hasKey && (ncompanions != 0 || !hasByAddr)) {
      Err(ctx) << "-z fgkaslr: unsorted table descriptor requires "
                  "ncompanions == 0 and at least one BYADDR field";
      return false;
    }
    if (usesBase && base >= fgk.randStartVA &&
        base < fgk.randStartVA + fgk.randSize) {
      Err(ctx) << "-z fgkaslr: table descriptor base 0x" << utohexstr(base)
               << " lies inside the randomized region";
      return false;
    }

    const uint8_t *cp = p + 40 + fieldsBytes;
    for (uint16_t ci = 0; ci < ncompanions; ++ci, cp += 24) {
      uint64_t cStart = read64le(cp + 0);
      uint64_t cEnd = read64le(cp + 8);
      uint8_t cKind = cp[16];
      uint8_t cWidth = cp[17];
      uint8_t cFlags = cp[18];
      uint8_t cStrideLog2 = cp[19];
      uint16_t cEntsize = read16le(cp + 20);
      uint16_t cStream = read16le(cp + 22);

      if (cEnd < cStart) {
        Err(ctx) << "-z fgkaslr: companion has end < start";
        return false;
      }
      OutputSection *compSec = findAllocSectionForRange(ctx, cStart, cEnd);
      if (!compSec || overlapsRandRegion(fgk, cStart, cEnd)) {
        Err(ctx) << "-z fgkaslr: companion range [0x" << utohexstr(cStart)
                 << ", 0x" << utohexstr(cEnd)
                 << ") must lie within one non-randomized SHF_ALLOC PROGBITS "
                    "output section";
        return false;
      }
      if (cFlags & ~FGK_CF_BIG_ENDIAN) {
        Err(ctx) << "-z fgkaslr: invalid companion flags";
        return false;
      }
      uint64_t cSize = cEnd - cStart;
      switch (cKind) {
      case FGK_CK_PARALLEL:
        if (cEntsize == 0 || cSize != td.count * cEntsize) {
          Err(ctx) << "-z fgkaslr: PARALLEL companion size mismatch";
          return false;
        }
        break;
      case FGK_CK_ULEB_RECORDS:
        if (cSize < td.count || cSize > 0xffffffffull) {
          Err(ctx) << "-z fgkaslr: invalid ULEB_RECORDS companion size";
          return false;
        }
        break;
      case FGK_CK_SAMPLED_OFFSETS: {
        if (cWidth < 1 || cWidth > 8 || cStrideLog2 > 31 ||
            cStream >= ncompanions) {
          Err(ctx) << "-z fgkaslr: invalid SAMPLED_OFFSETS companion";
          return false;
        }
        uint64_t stride = 1ull << cStrideLog2;
        uint64_t expected = (td.count + stride - 1) >> cStrideLog2;
        if (cSize != expected * cWidth) {
          Err(ctx) << "-z fgkaslr: SAMPLED_OFFSETS companion size mismatch";
          return false;
        }
        break;
      }
      case FGK_CK_INDEX_REMAP:
        if (cWidth < 1 || cWidth > 8 || cSize % cWidth != 0) {
          Err(ctx) << "-z fgkaslr: invalid INDEX_REMAP companion";
          return false;
        }
        break;
      default:
        Err(ctx) << "-z fgkaslr: unknown companion kind " << int(cKind);
        return false;
      }

      td.companions.push_back({compSec, cStart - compSec->addr, cSize, cKind,
                               cWidth, cFlags, cStrideLog2, cEntsize, cStream});
    }

    for (const FgkCompanionDesc &cd : td.companions) {
      if (cd.kind == FGK_CK_SAMPLED_OFFSETS &&
          td.companions[cd.stream].kind != FGK_CK_ULEB_RECORDS) {
        Err(ctx) << "-z fgkaslr: SAMPLED_OFFSETS stream does not reference a "
                    "ULEB_RECORDS companion";
        return false;
      }
    }

    if (augment)
      augments.push_back(std::move(td));
    else
      tables.push_back(std::move(td));
  }

  size_t firstInferred = tables.size();
  if (!inferTableDescriptors(ctx, fgk, tables, augments))
    return false;
  for (const FgkTableDesc &aug : augments) {
    auto *it = std::find_if(tables.begin() + firstInferred, tables.end(),
                            [&](const FgkTableDesc &td) {
                              return td.hasKey && td.osec == aug.osec &&
                                     td.offset == aug.offset &&
                                     td.entsize == aug.entsize &&
                                     td.count == aug.count;
                            });
    if (it == tables.end()) {
      Err(ctx) << "-z fgkaslr: FG-KASLR table descriptor without fields for "
               << aug.osec->name << "+0x" << utohexstr(aug.offset)
               << " does not match an inferred sorted table";
      return false;
    }
    uint32_t first = it->companions.size();
    for (FgkCompanionDesc cd : aug.companions) {
      if (cd.kind == FGK_CK_SAMPLED_OFFSETS)
        cd.stream += first;
      it->companions.push_back(cd);
    }
  }

  // Synthesize .eh_frame_hdr sorted-table descriptor when present and
  // non-empty.
  if (ctx.in.ehFrameHdr && ctx.in.ehFrameHdr->isNeeded() &&
      ctx.in.ehFrameHdr->getParent()) {
    auto fdes = ctx.in.ehFrameHdr->getFdeData();
    if (!fdes.empty()) {
      if (ctx.in.ehFrameHdr->large) {
        Err(ctx) << "-z fgkaslr: 64-bit .eh_frame_hdr is not supported";
        return false;
      }
      FgkTableDesc ehTd;
      ehTd.osec = ctx.in.ehFrameHdr->getParent();
      ehTd.offset = ctx.in.ehFrameHdr->outSecOff + 12;
      ehTd.entsize = 8;
      ehTd.count = fdes.size();
      ehTd.base = ctx.in.ehFrameHdr->getVA();
      ehTd.hasKey = true;
      ehTd.isEhFrameHdr = true;
      ehTd.fields.push_back({0, FGK_FK_SOFF32, FGK_FF_KEY | FGK_FF_BYADDR});
      tables.push_back(std::move(ehTd));
    }
  }

  // Check pairwise disjointness of all primary and companion ranges.
  struct AddrRange {
    uint64_t lo;
    uint64_t hi;
    bool sorted;
  };
  SmallVector<AddrRange, 0> ranges;
  for (const FgkTableDesc &td : tables) {
    uint64_t lo = td.osec->addr + td.offset;
    uint64_t hi = lo + td.count * td.entsize;
    if (lo < hi)
      ranges.push_back({lo, hi, td.hasKey});
    for (const FgkCompanionDesc &cd : td.companions) {
      uint64_t clo = cd.osec->addr + cd.offset;
      uint64_t chi = clo + cd.size;
      if (clo < chi)
        ranges.push_back({clo, chi, td.hasKey});
    }
  }
  llvm::sort(ranges, [](const AddrRange &a, const AddrRange &b) {
    return std::tie(a.lo, a.hi) < std::tie(b.lo, b.hi);
  });
  for (size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i].lo < ranges[i - 1].hi) {
      Err(ctx) << "-z fgkaslr: overlapping table ranges at 0x"
               << utohexstr(ranges[i].lo);
      return false;
    }
  }

  // Reject symbols defined strictly inside sorted table ranges (entries move).
  // Skip AArch64/Arm/RISC-V psABI mapping symbols ($d, $x, $a, $t, etc.),
  // STT_SECTION, STT_FILE, and SHN_ABS (matching fgkaslr-annotate.c).
  auto isMappingSym = [&](StringRef n) {
    if (n.size() >= 2 && n[0] == '$' &&
        (n[1] == 'a' || n[1] == 'd' || n[1] == 't' || n[1] == 'x') &&
        (n.size() == 2 || n[2] == '.'))
      return true;
    if (ctx.arg.emachine == EM_RISCV &&
        (n.starts_with("$d") || n.starts_with("$x")))
      return true;
    return false;
  };
  auto checkSymInterior = [&](const Symbol *sym) {
    auto *ds = dyn_cast_or_null<Defined>(sym);
    if (!ds || !ds->section || !ds->section->isLive() || ds->isSection() ||
        ds->type == STT_FILE || isMappingSym(sym->getName()))
      return true;
    // RISC-V assemblers keep local .L temporaries (e.g. LLVM's ".L0 ") that
    // anchor %pcrel_lo and ADD/SUB symbol differences, such as the place of a
    // ".long sym - ." table field. They are not referenced by name.
    if (ctx.arg.emachine == EM_RISCV && ds->isLocal() &&
        sym->getName().starts_with(".L"))
      return true;
    OutputSection *os = ds->section->getOutputSection();
    if (!os || !(os->flags & SHF_ALLOC))
      return true;
    uint64_t va = ds->getVA(ctx);
    auto it = llvm::upper_bound(
        ranges, va, [](uint64_t v, const AddrRange &r) { return v < r.hi; });
    if (it != ranges.end() && it->sorted && va > it->lo && va < it->hi) {
      Err(ctx) << "-z fgkaslr: symbol '" << sym->getName() << "' (0x"
               << utohexstr(va) << ") is defined inside a sorted table";
      return false;
    }
    return true;
  };
  for (Symbol *sym : ctx.symtab->getSymbols())
    if (!checkSymInterior(sym))
      return false;
  if (ctx.in.symTab)
    for (const SymbolTableEntry &ste : ctx.in.symTab->getSymbols())
      if (!checkSymInterior(ste.sym))
        return false;

  return true;
}

static bool classifyAllocReloc(Ctx &ctx, const InputSectionBase &sec,
                               const Relocation &rel, uint64_t placeVA,
                               uint8_t &outKind, int64_t &outPlaceAdj,
                               uint64_t &outTargetVA, uint32_t &outTChunk) {
  outKind = FGK_NONE;
  outPlaceAdj = 0;
  outTargetVA = 0;
  outTChunk = FGK_CHUNK_NONE;

  switch (rel.expr) {
  case R_NONE:
  case R_RELAX_HINT:
  case R_SIZE:
  case R_TPREL:
  case R_TPREL_NEG:
  case R_DTPREL:
  case R_GOT_OFF:
  case R_TLSLD_GOT_OFF:
  case R_TLSGD_GOT:
  case R_TLSLD_GOT:
  case R_TLSDESC:
    return true;
  default:
    break;
  }

  uint16_t em = ctx.arg.emachine;

  if (em == EM_X86_64) {
    if (rel.type == R_X86_64_NONE || rel.type == R_X86_64_SIZE32 ||
        rel.type == R_X86_64_SIZE64 || rel.type == R_X86_64_DTPOFF32 ||
        rel.type == R_X86_64_DTPOFF64 || rel.type == R_X86_64_TPOFF32 ||
        rel.type == R_X86_64_TPOFF64)
      return true;

    if (rel.expr == R_RELAX_GOT_PC) {
      ArrayRef<uint8_t> raw = sec.contentMaybeDecompress();
      if (rel.offset >= 2 && rel.offset < raw.size() &&
          raw[rel.offset - 2] == 0xff && raw[rel.offset - 1] == 0x25) {
        // jmp *foo@GOTPCREL(%rip) -> jmp foo; nop (imm32 at rel.offset - 1)
        outPlaceAdj = -1;
      }
      outKind = FGK_REL32;
      outTargetVA = rel.sym->getVA(ctx, rel.addend);
      outTChunk = fgkaslrTargetChunk(ctx, rel.sym, rel.addend, outTargetVA);
      return true;
    }
    if (rel.expr == R_RELAX_GOT_PC_NOPIC) {
      outKind = FGK_X86_64_32S;
      outTargetVA = rel.sym->getVA(ctx, rel.addend + 4);
      outTChunk = fgkaslrTargetChunk(ctx, rel.sym, rel.addend + 4, outTargetVA);
      return true;
    }
    if (rel.expr == R_GOT_PC || rel.expr == R_GOTONLY_PC ||
        rel.expr == R_GOTPLTONLY_PC || rel.expr == R_GOTPLT_PC ||
        rel.expr == R_TLSGD_PC || rel.expr == R_TLSLD_PC ||
        rel.expr == R_TLSDESC_PC) {
      outKind = (rel.type == R_X86_64_PC64 || rel.type == R_X86_64_GOTPC64)
                    ? FGK_REL64
                    : FGK_REL32;
      outTargetVA = placeVA + sec.getRelocTargetVA(ctx, rel, placeVA);
      outTChunk = FGK_CHUNK_NONE;
      return true;
    }
    if (rel.expr == R_PLT_PC) {
      outKind = FGK_REL32;
      outTargetVA = rel.sym->getPltVA(ctx) + rel.addend;
      outTChunk = FGK_CHUNK_NONE;
      return true;
    }

    switch (rel.type) {
    case R_X86_64_64:
      outKind = FGK_ABS64;
      break;
    case R_X86_64_32:
      outKind = FGK_ABS32;
      break;
    case R_X86_64_32S:
      outKind = FGK_X86_64_32S;
      break;
    case R_X86_64_PC64:
      outKind = FGK_REL64;
      break;
    case R_X86_64_PC32:
    case R_X86_64_PLT32:
      outKind = FGK_REL32;
      break;
    case R_X86_64_8:
    case R_X86_64_16: {
      uint64_t t = rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend;
      if (fgkaslrTargetChunk(ctx, rel.sym, rel.addend, t) != FGK_CHUNK_NONE) {
        Err(ctx) << sec.getLocation(rel.offset)
                 << ": -z fgkaslr: narrow absolute relocation " << rel.type
                 << " cannot target randomized .text";
        return false;
      }
      return true;
    }
    case R_X86_64_PC8:
    case R_X86_64_PC16: {
      uint64_t t = rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend;
      uint32_t tc = fgkaslrTargetChunk(ctx, rel.sym, rel.addend, t);
      uint32_t pc = fgkaslrGetSectionChunk(ctx, &sec);
      if (pc != tc) {
        Err(ctx) << sec.getLocation(rel.offset)
                 << ": -z fgkaslr: narrow PC-relative relocation " << rel.type
                 << " cannot cross chunks";
        return false;
      }
      return true;
    }
    default:
      return true;
    }

    outTargetVA = rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend;
    outTChunk = fgkaslrTargetChunk(ctx, rel.sym, rel.addend, outTargetVA);
    if (outKind == FGK_ABS32 && outTChunk != FGK_CHUNK_NONE &&
        outTargetVA > 0xffffffffull) {
      Err(ctx) << sec.getLocation(rel.offset)
               << ": -z fgkaslr: 32-bit absolute relocation target 0x"
               << utohexstr(outTargetVA) << " exceeds 32-bit unsigned range";
      return false;
    }
    return true;
  }

  if (em == EM_AARCH64) {
    if (ctx.target->usesOnlyLowPageBits(rel.type) ||
        rel.type == R_AARCH64_NONE || rel.type == R_AARCH64_LD64_GOT_LO12_NC)
      return true;

    if (rel.expr == RE_AARCH64_GOT_PAGE_PC ||
        rel.expr == RE_AARCH64_TLSDESC_PAGE) {
      outKind = FGK_AARCH64_ADR_PREL_PG_HI21;
      outTargetVA = (rel.expr == RE_AARCH64_TLSDESC_PAGE)
                        ? (ctx.in.got->getTlsDescAddr(*rel.sym) + rel.addend)
                        : (rel.sym->getGotVA(ctx) + rel.addend);
      outTChunk = FGK_CHUNK_NONE;
      return true;
    }
    if (rel.expr == R_GOT_PC) {
      if (rel.type == R_AARCH64_GOT_LD_PREL19) {
        if (fgkaslrGetSectionChunk(ctx, &sec) != FGK_CHUNK_NONE) {
          Err(ctx) << sec.getLocation(rel.offset)
                   << ": -z fgkaslr: narrow PC-relative relocation " << rel.type
                   << " cannot cross chunks";
          return false;
        }
        return true;
      }
      outKind = FGK_REL32;
      outTargetVA = rel.sym->getGotVA(ctx) + rel.addend;
      outTChunk = FGK_CHUNK_NONE;
      return true;
    }
    if (rel.expr == R_PLT_PC) {
      if (rel.type == R_AARCH64_CALL26)
        outKind = FGK_AARCH64_CALL26;
      else if (rel.type == R_AARCH64_JUMP26)
        outKind = FGK_AARCH64_JUMP26;
      else if (rel.type == R_AARCH64_PLT32)
        outKind = FGK_REL32;
      else {
        if (fgkaslrGetSectionChunk(ctx, &sec) != FGK_CHUNK_NONE) {
          Err(ctx) << sec.getLocation(rel.offset)
                   << ": -z fgkaslr: narrow PC-relative relocation " << rel.type
                   << " cannot cross chunks";
          return false;
        }
        return true;
      }
      outTargetVA = rel.sym->getPltVA(ctx) + rel.addend;
      outTChunk = FGK_CHUNK_NONE;
      return true;
    }

    // On AArch64, PC-relative references to undefined weak symbols resolve to
    // p + const (moving with p), so their displacement is invariant.
    if ((rel.expr == R_PC || rel.expr == RE_AARCH64_PAGE_PC) && rel.sym &&
        rel.sym->isUndefined())
      return true;

    switch (rel.type) {
    case R_AARCH64_ABS64:
      outKind = FGK_ABS64;
      break;
    case R_AARCH64_ABS32:
      outKind = FGK_ABS32;
      break;
    case R_AARCH64_PREL64:
      outKind = FGK_REL64;
      break;
    case R_AARCH64_PREL32:
    case R_AARCH64_PLT32:
      outKind = FGK_REL32;
      break;
    case R_AARCH64_ADR_PREL_PG_HI21:
      outKind = FGK_AARCH64_ADR_PREL_PG_HI21;
      break;
    case R_AARCH64_ADR_PREL_PG_HI21_NC:
      outKind = FGK_AARCH64_ADR_PREL_PG_HI21_NC;
      break;
    case R_AARCH64_JUMP26:
      outKind = FGK_AARCH64_JUMP26;
      break;
    case R_AARCH64_CALL26:
      outKind = FGK_AARCH64_CALL26;
      break;
    case R_AARCH64_PREL16:
    case R_AARCH64_ADR_PREL_LO21:
    case R_AARCH64_CONDBR19:
    case R_AARCH64_LD_PREL_LO19:
    case R_AARCH64_TSTBR14:
    case R_AARCH64_MOVW_PREL_G0:
    case R_AARCH64_MOVW_PREL_G0_NC:
    case R_AARCH64_MOVW_PREL_G1:
    case R_AARCH64_MOVW_PREL_G1_NC:
    case R_AARCH64_MOVW_PREL_G2:
    case R_AARCH64_MOVW_PREL_G2_NC:
    case R_AARCH64_MOVW_PREL_G3: {
      uint64_t t = rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend;
      uint32_t tc = fgkaslrTargetChunk(ctx, rel.sym, rel.addend, t);
      uint32_t pc = fgkaslrGetSectionChunk(ctx, &sec);
      if (pc != tc) {
        Err(ctx) << sec.getLocation(rel.offset)
                 << ": -z fgkaslr: narrow PC-relative relocation " << rel.type
                 << " cannot cross chunks";
        return false;
      }
      return true;
    }
    case R_AARCH64_MOVW_UABS_G0:
    case R_AARCH64_MOVW_UABS_G0_NC:
    case R_AARCH64_MOVW_UABS_G1:
    case R_AARCH64_MOVW_UABS_G1_NC:
    case R_AARCH64_MOVW_UABS_G2:
    case R_AARCH64_MOVW_UABS_G2_NC:
    case R_AARCH64_MOVW_UABS_G3:
    case R_AARCH64_MOVW_SABS_G0:
    case R_AARCH64_MOVW_SABS_G1:
    case R_AARCH64_MOVW_SABS_G2: {
      uint64_t t = rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend;
      if (fgkaslrTargetChunk(ctx, rel.sym, rel.addend, t) != FGK_CHUNK_NONE) {
        Err(ctx) << sec.getLocation(rel.offset)
                 << ": -z fgkaslr: MOVW relocation " << rel.type
                 << " cannot target randomized .text";
        return false;
      }
      return true;
    }
    case R_AARCH64_ABS16: {
      uint64_t t = rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend;
      if (fgkaslrTargetChunk(ctx, rel.sym, rel.addend, t) != FGK_CHUNK_NONE) {
        Err(ctx) << sec.getLocation(rel.offset)
                 << ": -z fgkaslr: narrow R_AARCH64_ABS16 cannot target "
                    "randomized .text";
        return false;
      }
      return true;
    }
    default:
      return true;
    }

    outTargetVA = rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend;
    outTChunk = fgkaslrTargetChunk(ctx, rel.sym, rel.addend, outTargetVA);
    if (outKind == FGK_ABS32 && outTChunk != FGK_CHUNK_NONE &&
        outTargetVA > 0xffffffffull) {
      Err(ctx) << sec.getLocation(rel.offset)
               << ": -z fgkaslr: 32-bit absolute relocation target 0x"
               << utohexstr(outTargetVA) << " exceeds 32-bit unsigned range";
      return false;
    }
    return true;
  }

  if (em == EM_RISCV) {
    if (rel.type == R_RISCV_NONE || rel.type == R_RISCV_ALIGN ||
        rel.type == R_RISCV_RELAX || rel.type == R_RISCV_LO12_I ||
        rel.type == R_RISCV_LO12_S)
      return true;

    if (rel.type == R_RISCV_PCREL_LO12_I || rel.type == R_RISCV_PCREL_LO12_S) {
      if (auto *ds = dyn_cast_or_null<Defined>(rel.sym)) {
        if (fgkaslrGetSectionChunk(ctx, &sec) !=
            fgkaslrGetSectionChunk(ctx, ds->section)) {
          Err(ctx) << sec.getLocation(rel.offset)
                   << ": -z fgkaslr: RISC-V %pcrel_lo is not in the same chunk "
                      "as its %pcrel_hi";
          return false;
        }
      }
      return true;
    }

    if (rel.expr == R_GOT_PC) {
      outKind =
          (rel.type == R_RISCV_GOT32_PCREL) ? FGK_REL32 : FGK_RISCV_PCREL_HI20;
      outTargetVA = rel.sym->getGotVA(ctx) + rel.addend;
      outTChunk = FGK_CHUNK_NONE;
      return true;
    }
    if (rel.expr == R_PLT_PC) {
      if (rel.type == R_RISCV_PLT32)
        outKind = FGK_REL32;
      else if (rel.type == R_RISCV_CALL || rel.type == R_RISCV_CALL_PLT)
        outKind = FGK_RISCV_PCREL_HI20;
      else {
        if (fgkaslrGetSectionChunk(ctx, &sec) != FGK_CHUNK_NONE) {
          Err(ctx) << sec.getLocation(rel.offset)
                   << ": -z fgkaslr: narrow PC-relative relocation " << rel.type
                   << " cannot cross chunks";
          return false;
        }
        return true;
      }
      outTargetVA = rel.sym->getPltVA(ctx) + rel.addend;
      outTChunk = FGK_CHUNK_NONE;
      return true;
    }
    if (rel.expr == R_PC && rel.sym && rel.sym->isUndefined())
      return true;

    switch (rel.type) {
    case R_RISCV_32:
      outKind = FGK_ABS32;
      break;
    case R_RISCV_64:
      outKind = FGK_ABS64;
      break;
    case R_RISCV_32_PCREL:
    case R_RISCV_PLT32:
      outKind = FGK_REL32;
      break;
    case R_RISCV_PCREL_HI20:
    case R_RISCV_CALL:
    case R_RISCV_CALL_PLT:
      // Under 4 KiB chunks, the paired JALR / %pcrel_lo low-12 immediate is
      // invariant; only the 4-byte AUIPC at +0 needs FGK_RISCV_PCREL_HI20.
      outKind = FGK_RISCV_PCREL_HI20;
      break;
    case R_RISCV_HI20: {
      uint64_t t = rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend;
      if (fgkaslrTargetChunk(ctx, rel.sym, rel.addend, t) != FGK_CHUNK_NONE) {
        Err(ctx) << sec.getLocation(rel.offset)
                 << ": -z fgkaslr: R_RISCV_HI20 cannot target randomized .text";
        return false;
      }
      return true;
    }
    case R_RISCV_JAL:
    case R_RISCV_BRANCH:
    case R_RISCV_RVC_JUMP:
    case R_RISCV_RVC_BRANCH: {
      uint64_t t = rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend;
      uint32_t tc = fgkaslrTargetChunk(ctx, rel.sym, rel.addend, t);
      uint32_t pc = fgkaslrGetSectionChunk(ctx, &sec);
      if (pc != tc) {
        Err(ctx) << sec.getLocation(rel.offset)
                 << ": -z fgkaslr: narrow PC-relative relocation " << rel.type
                 << " cannot cross chunks";
        return false;
      }
      return true;
    }
    default:
      return true;
    }

    outTargetVA = rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend;
    outTChunk = fgkaslrTargetChunk(ctx, rel.sym, rel.addend, outTargetVA);
    if (outKind == FGK_ABS32 && outTChunk != FGK_CHUNK_NONE &&
        outTargetVA > 0xffffffffull) {
      Err(ctx) << sec.getLocation(rel.offset)
               << ": -z fgkaslr: 32-bit absolute relocation target 0x"
               << utohexstr(outTargetVA) << " exceeds 32-bit unsigned range";
      return false;
    }
    return true;
  }

  return true;
}

// Packed runtime stream encoder (design §7.9, matching fgkpack.c) ------------

struct PackEnt {
  uint32_t sectref;
  uint8_t kind;
  uint8_t targets;
  uint32_t tchunk;
  uint64_t offset;
  uint64_t target;
  uint64_t placeVA;
};

static bool winHits(uint64_t lo, uint64_t wlen, uint64_t a, uint64_t alen) {
  return (a - lo) < wlen || (lo - a) < alen;
}

static bool packNeedsTargets(const FgkaslrContext &fgk, uint8_t kind,
                             uint32_t tchunk, uint64_t target,
                             uint64_t placeVA) {
  uint64_t lo = target, wlen = 1;
  if (kind == FGK_AARCH64_ADR_PREL_PG_HI21 ||
      kind == FGK_AARCH64_ADR_PREL_PG_HI21_NC) {
    lo = target & ~0xfffull;
    wlen = 0x1000;
  } else if (kind == FGK_RISCV_PCREL_HI20) {
    lo = ((target - placeVA + 0x800) & ~0xfffull) + placeVA - 0x800;
    wlen = 0x1000;
  }

  if (tchunk == FGK_CHUNK_NONE)
    return winHits(lo, wlen, fgk.randStartVA, fgk.randSize - FGK_GUARD);

  const FgkaslrSlotInfo &slot = fgk.slots[tchunk];
  uint64_t cStart =
      fgk.randStartVA + (uint64_t(slot.firstGranule) << FGK_GRANULE_SHIFT);
  uint64_t cLen = uint64_t(slot.ngranules) << FGK_GRANULE_SHIFT;
  return !winHits(lo, wlen, cStart - FGK_GUARD, cLen + 2 * FGK_GUARD);
}

static int ctz7(uint64_t v) {
  if (!v)
    return 7;
  return std::min<int>(7, llvm::countr_zero(v));
}

static void putUleb(SmallVectorImpl<uint8_t> &out, uint64_t v) {
  uint8_t buf[16];
  unsigned n = encodeULEB128(v, buf);
  out.append(buf, buf + n);
}

static void putSleb(SmallVectorImpl<uint8_t> &out, int64_t v) {
  uint8_t buf[16];
  unsigned n = encodeSLEB128(v, buf);
  out.append(buf, buf + n);
}

static bool encodePackedStream(Ctx &ctx, const FgkaslrContext &fgk,
                               SmallVectorImpl<PackEnt> &ents,
                               SmallVectorImpl<uint8_t> &out) {
  uint32_t nchunks = fgk.slots.size();
  auto tkey = [nchunks](uint32_t c) -> uint64_t {
    return c == FGK_CHUNK_NONE ? nchunks : c;
  };

  for (PackEnt &e : ents)
    e.targets =
        packNeedsTargets(fgk, e.kind, e.tchunk, e.target, e.placeVA) ? 1 : 0;

  llvm::sort(ents, [&](const PackEnt &a, const PackEnt &b) {
    if (a.sectref != b.sectref)
      return a.sectref < b.sectref;
    if (a.kind != b.kind)
      return a.kind < b.kind;
    if (a.targets != b.targets)
      return a.targets < b.targets;
    uint64_t ta = tkey(a.tchunk), tb = tkey(b.tchunk);
    if (ta != tb)
      return ta < tb;
    return a.offset < b.offset;
  });

  // Check for overlapping runtime places across all blocks/groups.
  {
    struct Place {
      uint32_t sr;
      uint64_t off;
      uint32_t w;
    };
    SmallVector<Place, 0> places;
    places.reserve(ents.size());
    for (const PackEnt &e : ents)
      places.push_back({e.sectref, e.offset, relocWidth(e.kind)});
    llvm::sort(places, [](const Place &a, const Place &b) {
      return std::tie(a.sr, a.off) < std::tie(b.sr, b.off);
    });
    for (size_t i = 1; i < places.size(); ++i) {
      if (places[i].sr == places[i - 1].sr &&
          places[i].off < places[i - 1].off + places[i - 1].w) {
        Err(ctx) << "-z fgkaslr: overlapping runtime FG relocations in sectref "
                 << places[i].sr << " at offset 0x" << utohexstr(places[i].off);
        return false;
      }
    }
  }

  for (size_t i = 0, n = ents.size(); i < n;) {
    uint8_t kind = ents[i].kind;
    uint8_t tg = ents[i].targets;
    unsigned shift = 7;
    uint64_t ngroups = 0;

    size_t j = i;
    for (; j < n && ents[j].sectref == ents[i].sectref &&
           ents[j].kind == kind && ents[j].targets == tg;
         ++j) {
      shift = std::min<unsigned>(shift, ctz7(ents[j].offset));
      if (j == i || tkey(ents[j].tchunk) != tkey(ents[j - 1].tchunk))
        ++ngroups;
    }

    putUleb(out, ents[i].sectref);
    out.push_back(kind);
    out.push_back(static_cast<uint8_t>(shift | (tg ? 0x08 : 0)));
    putUleb(out, ngroups);

    uint64_t tPrev = ~uint64_t(0);
    for (size_t k = i; k < j;) {
      uint64_t t = tkey(ents[k].tchunk);
      size_t m = k;
      while (m < j && tkey(ents[m].tchunk) == t)
        ++m;
      uint64_t count = m - k;

      putUleb(out, t - tPrev);
      putUleb(out, count);
      tPrev = t;

      uint64_t offPrev = 0;
      uint64_t tp =
          (t == nchunks)
              ? (fgk.randStartVA + fgk.randSize)
              : (fgk.randStartVA +
                 (uint64_t(fgk.slots[t].firstGranule) << FGK_GRANULE_SHIFT));
      for (size_t x = k; x < m; ++x) {
        putUleb(out, (ents[x].offset - offPrev) >> shift);
        offPrev = ents[x].offset;
        if (tg) {
          putSleb(out, static_cast<int64_t>(ents[x].target - tp));
          tp = ents[x].target;
        }
      }
      k = m;
    }
    i = j;
  }
  return true;
}

template <class ELFT, class RelTy>
static void scanNonAllocSectionRelocs(Ctx &ctx, InputSection &sec,
                                      SmallVectorImpl<RawFgEntry> &fileEntries,
                                      Relocs<RelTy> rels) {
  OutputSection *osec = sec.getParent();
  const bool isDebug = isDebugSection(sec);
  const bool isDebugLine = isDebug && sec.name == ".debug_line";
  const bool checkTombstone =
      isDebug || llvm::any_of(ctx.arg.deadRelocInNonAlloc, [&](const auto &p) {
        return p.first.match(sec.name);
      });

  const InputFile *file = sec.file;
  uint16_t em = ctx.arg.emachine;

  for (auto it = rels.begin(), end = rels.end(); it != end; ++it) {
    const RelTy &rel = *it;
    RelType type = rel.getType(ctx.arg.isMips64EL);
    uint64_t offset = rel.r_offset;
    if (offset >= sec.getSize())
      continue;
    Symbol &sym = file->getRelocTargetSym(rel);
    int64_t addend = getAddend<ELFT>(rel);
    if (!RelTy::HasAddend)
      addend += ctx.target->getImplicitAddend(
          sec.contentMaybeDecompress().data() + offset, type);

    if (checkTombstone) {
      auto *ds = dyn_cast<Defined>(&sym);
      if (!ds || !ds->section || !ds->section->isLive() ||
          (ds->folded && !isDebugLine))
        continue;
    }

    // RISC-V paired ADD/SET + SUB relocations in non-alloc sections (e.g.
    // DWARF): intra-chunk pairs cancel; cross-chunk differences are rejected.
    if (em == EM_RISCV &&
        (type == R_RISCV_ADD8 || type == R_RISCV_SUB8 ||
         type == R_RISCV_ADD16 || type == R_RISCV_SUB16 ||
         type == R_RISCV_ADD32 || type == R_RISCV_SUB32 ||
         type == R_RISCV_ADD64 || type == R_RISCV_SUB64 ||
         type == R_RISCV_SET6 || type == R_RISCV_SUB6 || type == R_RISCV_SET8 ||
         type == R_RISCV_SET16 || type == R_RISCV_SET32 ||
         type == R_RISCV_SET_ULEB128 || type == R_RISCV_SUB_ULEB128)) {
      if (type == R_RISCV_ADD8 || type == R_RISCV_ADD16 ||
          type == R_RISCV_ADD32 || type == R_RISCV_ADD64 ||
          type == R_RISCV_SET6 || type == R_RISCV_SET8 ||
          type == R_RISCV_SET16 || type == R_RISCV_SET32 ||
          type == R_RISCV_SET_ULEB128) {
        RelType expectedSub =
            (type == R_RISCV_SET_ULEB128) ? R_RISCV_SUB_ULEB128
            : (type == R_RISCV_ADD64)     ? R_RISCV_SUB64
            : (type == R_RISCV_ADD32 || type == R_RISCV_SET32) ? R_RISCV_SUB32
            : (type == R_RISCV_ADD16 || type == R_RISCV_SET16) ? R_RISCV_SUB16
            : (type == R_RISCV_ADD8 || type == R_RISCV_SET8)   ? R_RISCV_SUB8
                                                               : R_RISCV_SUB6;
        auto nextIt = std::next(it);
        if (nextIt != end && nextIt->r_offset == offset &&
            nextIt->getType(false) == expectedSub) {
          Symbol &subSym = file->getRelocTargetSym(*nextIt);
          int64_t subAddend = getAddend<ELFT>(*nextIt);
          auto *dsAdd = dyn_cast<Defined>(&sym);
          auto *dsSub = dyn_cast<Defined>(&subSym);
          if (!checkTombstone ||
              (dsSub && dsSub->section && dsSub->section->isLive() &&
               (!dsAdd || !dsAdd->folded || isDebugLine) &&
               (!dsSub->folded || isDebugLine))) {
            uint32_t tc =
                fgkaslrTargetChunk(ctx, &sym, addend, sym.getVA(ctx, addend));
            uint32_t bc = fgkaslrTargetChunk(ctx, &subSym, subAddend,
                                             subSym.getVA(ctx, subAddend));
            if (tc != bc)
              Err(ctx) << sec.getLocation(offset)
                       << ": -z fgkaslr: difference relocation in " << sec.name
                       << " crosses chunks";
          }
          ++it;
        }
      }
      continue;
    }

    uint8_t kind = FGK_NONE;
    if (em == EM_X86_64) {
      if (type == R_X86_64_64)
        kind = FGK_ABS64;
      else if (type == R_X86_64_32)
        kind = FGK_ABS32;
      else if (type == R_X86_64_32S)
        kind = FGK_X86_64_32S;
    } else if (em == EM_AARCH64) {
      if (type == R_AARCH64_ABS64)
        kind = FGK_ABS64;
      else if (type == R_AARCH64_ABS32)
        kind = FGK_ABS32;
    } else if (em == EM_RISCV) {
      if (type == R_RISCV_64)
        kind = FGK_ABS64;
      else if (type == R_RISCV_32)
        kind = FGK_ABS32;
    }
    if (!kind)
      continue;

    uint64_t T = sym.getVA(ctx, addend);
    uint32_t tc = fgkaslrTargetChunk(ctx, &sym, addend, T);
    if (tc == FGK_CHUNK_NONE)
      continue;
    if (kind == FGK_ABS32 && T > 0xffffffffull) {
      Err(ctx) << sec.getLocation(offset)
               << ": -z fgkaslr: 32-bit absolute relocation target 0x"
               << utohexstr(T) << " exceeds 32-bit unsigned range";
      continue;
    }

    RawFgEntry ent;
    ent.osec = osec;
    ent.offset = sec.outSecOff + offset;
    ent.kind = kind;
    ent.tchunk = tc;
    ent.target = T;
    fileEntries.push_back(ent);
  }
}
} // namespace

template <class ELFT> void elf::fgkaslrFinalize(Ctx &ctx) {
  if (!ctx.fgkaslr || !ctx.fgkaslr->active)
    return;
  FgkaslrContext &fgk = *ctx.fgkaslr;
  auto *metaSec = static_cast<FgkaslrMetaSection *>(ctx.in.fgkaslrMeta.get());
  auto *relaSec = static_cast<FgkaslrRelaSection *>(ctx.in.fgkaslrRela.get());
  if (!metaSec || !metaSec->getParent())
    return;

  // Validate __fgkaslr_seed if defined.
  uint64_t seedVaddr = 0;
  if (Symbol *seedSym = ctx.symtab->find("__fgkaslr_seed")) {
    if (auto *ds = dyn_cast<Defined>(seedSym)) {
      OutputSection *os =
          ds->section ? ds->section->getOutputSection() : nullptr;
      uint64_t va = ds->getVA(ctx);
      if (!os || !(os->flags & SHF_ALLOC) || os->type == SHT_NOBITS ||
          ds->size != 32 || overlapsRandRegion(fgk, va, va + 32)) {
        Err(ctx) << "-z fgkaslr: __fgkaslr_seed must be a 32-byte SHF_ALLOC "
                    "PROGBITS object outside the randomized region";
        return;
      }
      seedVaddr = va;
    }
  }

  // 1. Collect and validate table descriptors ([__fgkaslr_tables_start,
  //    __fgkaslr_tables_end) + synthesized .eh_frame_hdr).
  SmallVector<FgkTableDesc, 0> tables;
  if (!collectTableDescriptors<ELFT>(ctx, fgk, tables))
    return;

  // Build quick lookup of table ranges in SHF_ALLOC OutputSections.
  struct TableRange {
    OutputSection *osec;
    uint64_t lo;
    uint64_t hi;
    uint32_t tableIdx;
    int32_t compIdx; // -1 for primary
  };
  SmallVector<TableRange, 0> tableRanges;
  for (uint32_t ti = 0; ti < tables.size(); ++ti) {
    const FgkTableDesc &td = tables[ti];
    tableRanges.push_back(
        {td.osec, td.offset, td.offset + td.count * td.entsize, ti, -1});
    for (uint32_t ci = 0; ci < td.companions.size(); ++ci) {
      const FgkCompanionDesc &cd = td.companions[ci];
      tableRanges.push_back(
          {cd.osec, cd.offset, cd.offset + cd.size, ti, int32_t(ci)});
    }
  }
  llvm::sort(tableRanges, [](const TableRange &a, const TableRange &b) {
    if (a.osec->sectionIndex != b.osec->sectionIndex)
      return a.osec->sectionIndex < b.osec->sectionIndex;
    return a.lo < b.lo;
  });

  auto findTableRange = [&](OutputSection *osec, uint64_t off,
                            unsigned w) -> const TableRange * {
    for (const TableRange &tr : tableRanges) {
      if (tr.osec != osec)
        continue;
      if (off + w > tr.lo && off < tr.hi)
        return &tr;
    }
    return nullptr;
  };

  // Map (tableIdx, entryIdx, fieldIdx) -> reloc target chunk for BYADDR
  // cross-check.
  DenseMap<uint64_t, uint32_t> byAddrRelocChunks;
  auto makeByAddrKey = [](uint32_t ti, uint64_t ei, uint32_t fi) -> uint64_t {
    return (uint64_t(ti) << 40) | ((ei & 0xffffffffull) << 8) | (fi & 0xffu);
  };

  SmallVector<RawFgEntry, 0> runtimeEntries;
  SmallVector<RawFgEntry, 0> fileEntries;

  uint16_t em = ctx.arg.emachine;

  // Helper to process a candidate runtime entry against table descriptors.
  auto addRuntimeCandidate = [&](const InputSectionBase *placeSec,
                                 uint64_t inSecOff, RawFgEntry ent,
                                 bool isStaticPcRelEvenIfFixed) -> bool {
    unsigned w = relocWidth(ent.kind);
    const TableRange *tr = findTableRange(ent.osec, ent.offset, w);
    bool pcRel = isRelocPcRel(ent.kind);
    bool moves = pcRel ? (fgkaslrGetChunkOfVA(ctx, ent.placeVA) != ent.tchunk)
                       : (ent.tchunk != FGK_CHUNK_NONE);
    if (tr) {
      const FgkTableDesc &td = tables[tr->tableIdx];
      if (tr->compIdx >= 0) {
        const FgkCompanionDesc &cd = td.companions[tr->compIdx];
        if (moves || (td.hasKey && isStaticPcRelEvenIfFixed)) {
          if (cd.kind != FGK_CK_PARALLEL || pcRel || isStaticPcRelEvenIfFixed ||
              ent.offset < tr->lo ||
              (ent.offset - tr->lo) % cd.entsize + w > cd.entsize) {
            Err(ctx) << (placeSec ? placeSec->getLocation(inSecOff)
                                  : std::string("<synthetic>"))
                     << ": -z fgkaslr: invalid relocation inside table "
                        "companion";
            return false;
          }
        }
      } else {
        if (ent.offset < tr->lo ||
            (ent.offset - tr->lo) % td.entsize + w > td.entsize) {
          if (moves || (td.hasKey && isStaticPcRelEvenIfFixed)) {
            Err(ctx) << (placeSec ? placeSec->getLocation(inSecOff)
                                  : std::string("<synthetic>"))
                     << ": -z fgkaslr: relocation straddles table entries";
            return false;
          }
        } else {
          uint64_t ei = (ent.offset - tr->lo) / td.entsize;
          uint64_t fo = (ent.offset - tr->lo) % td.entsize;
          int matchedField = -1;
          for (uint32_t fi = 0; fi < td.fields.size(); ++fi) {
            const FgkFieldDesc &fd = td.fields[fi];
            unsigned fw = fieldKindWidth(fd.kind);
            if (fo < fd.offset + fw && fd.offset < fo + w) {
              matchedField = static_cast<int>(fi);
              break;
            }
          }
          if (matchedField < 0) {
            if (td.hasKey && (pcRel || isStaticPcRelEvenIfFixed)) {
              Err(ctx) << (placeSec ? placeSec->getLocation(inSecOff)
                                    : std::string("<synthetic>"))
                       << ": -z fgkaslr: PC-relative relocation in unlisted "
                          "field of sorted table";
              return false;
            }
          } else {
            const FgkFieldDesc &fd = td.fields[matchedField];
            if (fd.offset != fo || fieldKindWidth(fd.kind) != w ||
                !fieldMatchesReloc(fd.kind, ent.kind)) {
              Err(ctx) << (placeSec ? placeSec->getLocation(inSecOff)
                                    : std::string("<synthetic>"))
                       << ": -z fgkaslr: relocation does not match declared "
                          "table field";
              return false;
            }
            if (fd.flags & FGK_FF_BYADDR) {
              byAddrRelocChunks[makeByAddrKey(tr->tableIdx, ei, matchedField)] =
                  ent.tchunk;
              // BYADDR field is fixed up by the table descriptor; omit FG
              // reloc.
              return true;
            }
          }
        }
      }
    }

    if (moves)
      runtimeEntries.push_back(ent);
    return true;
  };

  // 2. Scan SHF_ALLOC sections (regular InputSections, Patch843419Sections,
  //    GotSection constants, RELR/RELA in-place addends) and non-SHF_ALLOC
  //    InputSections (.debug_*).
  for (OutputSection *osec : ctx.outputSections) {
    if (osec == metaSec->getParent() ||
        (relaSec && osec == relaSec->getParent()))
      continue;

    if (osec->flags & SHF_ALLOC) {
      for (SectionCommand *cmd : osec->commands) {
        auto *isd = dyn_cast<InputSectionDescription>(cmd);
        if (!isd)
          continue;
        for (InputSection *isec : isd->sections) {
          // EhFrameSection relocations live in EhInputSection::rels, handled
          // below; ThunkSections are handled via fgk.thunkRelocs below.
          if (isec == ctx.in.ehFrame.get() || isec == ctx.in.ehFrameHdr.get())
            continue;

          ArrayRef<Relocation> rels = isec->relocs();
          uint32_t pc = fgkaslrGetSectionChunk(ctx, isec);
          for (size_t ri = 0; ri < rels.size(); ++ri) {
            const Relocation &rel = rels[ri];
            if (rel.expr == R_NONE || rel.expr == R_RELAX_HINT)
              continue;

            uint64_t origPlaceOff = isec->outSecOff + rel.offset;
            uint64_t origPlaceVA = osec->addr + origPlaceOff;

            // RISC-V paired ADD/SUB in SHF_ALLOC sections (e.g. jump tables
            // and `.long target - .` kernel tables).
            if (em == EM_RISCV && rel.expr == RE_RISCV_ADD) {
              if (rel.type == R_RISCV_ADD32 || rel.type == R_RISCV_SET32 ||
                  rel.type == R_RISCV_ADD64) {
                bool is64 = (rel.type == R_RISCV_ADD64);
                RelType subType = is64 ? R_RISCV_SUB64 : R_RISCV_SUB32;
                if (ri + 1 < rels.size() && rels[ri + 1].offset == rel.offset &&
                    rels[ri + 1].type == subType) {
                  const Relocation &sub = rels[ri + 1];
                  uint64_t T =
                      rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend;
                  uint64_t B =
                      sub.sym ? sub.sym->getVA(ctx, sub.addend) : sub.addend;
                  uint32_t tc = fgkaslrTargetChunk(ctx, rel.sym, rel.addend, T);
                  uint32_t bc = fgkaslrTargetChunk(ctx, sub.sym, sub.addend, B);
                  ++ri;
                  if (is64) {
                    if (tc == bc)
                      continue;
                    if (bc != FGK_CHUNK_NONE) {
                      Err(ctx) << isec->getLocation(rel.offset)
                               << ": -z fgkaslr: difference relocation in "
                               << isec->name << " crosses chunks";
                      return;
                    }
                    RawFgEntry ent{osec, origPlaceOff, FGK_ABS64,
                                   tc,   T - B,        origPlaceVA};
                    if (!addRuntimeCandidate(isec, rel.offset, ent, false))
                      return;
                    continue;
                  }
                  if (tc == bc &&
                      (pc != FGK_CHUNK_NONE || bc != FGK_CHUNK_NONE))
                    continue;
                  if (bc != pc) {
                    Err(ctx) << isec->getLocation(rel.offset)
                             << ": -z fgkaslr: difference relocation in "
                             << isec->name << " crosses chunks";
                    return;
                  }
                  // B moves with P (dB == dP, including both pinned). If this
                  // hits a SOFF32/UOFF32 BYADDR field relative to td.base == B,
                  // record tc for BYADDR verification and omit the per-entry FG
                  // relocation; otherwise fold `(T + dT) - (B + dP)` into
                  // FGK_REL32 with effective target `T + (P - B)`.
                  if (pc == FGK_CHUNK_NONE) {
                    if (const TableRange *tr =
                            findTableRange(osec, origPlaceOff, 4)) {
                      const FgkTableDesc &td = tables[tr->tableIdx];
                      if (tr->compIdx < 0 && origPlaceOff >= tr->lo &&
                          (origPlaceOff - tr->lo) % td.entsize + 4 <=
                              td.entsize) {
                        uint64_t ei = (origPlaceOff - tr->lo) / td.entsize;
                        uint64_t fo = (origPlaceOff - tr->lo) % td.entsize;
                        bool handledSoff = false;
                        for (uint32_t fi = 0; fi < td.fields.size(); ++fi) {
                          const FgkFieldDesc &fd = td.fields[fi];
                          if (fd.offset == fo &&
                              (fd.kind == FGK_FK_SOFF32 ||
                               fd.kind == FGK_FK_UOFF32) &&
                              (fd.flags & FGK_FF_BYADDR) && B == td.base) {
                            byAddrRelocChunks[makeByAddrKey(tr->tableIdx, ei,
                                                            fi)] = tc;
                            handledSoff = true;
                            break;
                          }
                        }
                        if (handledSoff)
                          continue;
                      }
                    }
                  }
                  uint64_t effTarget = T + (origPlaceVA - B);
                  if (!checkPcRelWorstCaseRange(ctx, fgk, isec, rel.offset,
                                                origPlaceVA, pc, effTarget, tc,
                                                FGK_REL32))
                    return;
                  RawFgEntry ent{osec, origPlaceOff, FGK_REL32,
                                 tc,   effTarget,    origPlaceVA};
                  if (!addRuntimeCandidate(isec, rel.offset, ent,
                                           origPlaceVA == B))
                    return;
                  continue;
                }
              }
              if (rel.type == R_RISCV_ADD8 || rel.type == R_RISCV_ADD16 ||
                  rel.type == R_RISCV_SET6 || rel.type == R_RISCV_SET8 ||
                  rel.type == R_RISCV_SET16) {
                RelType subType =
                    (rel.type == R_RISCV_ADD8 || rel.type == R_RISCV_SET8)
                        ? R_RISCV_SUB8
                    : (rel.type == R_RISCV_ADD16 || rel.type == R_RISCV_SET16)
                        ? R_RISCV_SUB16
                        : R_RISCV_SUB6;
                if (ri + 1 < rels.size() && rels[ri + 1].offset == rel.offset &&
                    rels[ri + 1].type == subType) {
                  const Relocation &sub = rels[ri + 1];
                  uint32_t tc = fgkaslrTargetChunk(
                      ctx, rel.sym, rel.addend,
                      rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend);
                  uint32_t bc = fgkaslrTargetChunk(
                      ctx, sub.sym, sub.addend,
                      sub.sym ? sub.sym->getVA(ctx, sub.addend) : sub.addend);
                  if (tc != bc) {
                    Err(ctx) << isec->getLocation(rel.offset)
                             << ": -z fgkaslr: difference relocation in "
                             << isec->name << " crosses chunks";
                    return;
                  }
                  ++ri;
                }
              }
              continue;
            }

            // GOTOFF64 (sym + a - gotVA): .got never moves, so fold to
            // FGK_ABS64 with effective canonical target T - gotVA.
            if (rel.expr == R_GOTREL && em == EM_X86_64 &&
                rel.type == R_X86_64_GOTOFF64) {
              uint64_t T = rel.sym->getVA(ctx, rel.addend);
              uint32_t tc = fgkaslrTargetChunk(ctx, rel.sym, rel.addend, T);
              if (tc != FGK_CHUNK_NONE) {
                RawFgEntry ent{osec,
                               origPlaceOff,
                               FGK_ABS64,
                               tc,
                               T - ctx.in.got->getVA(),
                               origPlaceVA};
                if (!addRuntimeCandidate(isec, rel.offset, ent, false))
                  return;
              }
              continue;
            }

            uint8_t kind = FGK_NONE;
            int64_t placeAdj = 0;
            uint64_t targetVA = 0;
            uint32_t tc = FGK_CHUNK_NONE;
            if (!classifyAllocReloc(ctx, *isec, rel, origPlaceVA, kind,
                                    placeAdj, targetVA, tc))
              return;
            if (!kind)
              continue;

            uint64_t finalOff =
                static_cast<uint64_t>(int64_t(origPlaceOff) + placeAdj);
            uint64_t finalPlaceVA = osec->addr + finalOff;
            bool pcRel = isRelocPcRel(kind);

            if (pcRel &&
                !checkPcRelWorstCaseRange(ctx, fgk, isec, rel.offset,
                                          finalPlaceVA, pc, targetVA, tc, kind))
              return;

            RawFgEntry ent{osec, finalOff, kind, tc, targetVA, finalPlaceVA};
            if (!addRuntimeCandidate(isec, rel.offset, ent, pcRel))
              return;
          }
        }
      }
    } else {
      // Non-SHF_ALLOC output sections (e.g. .debug_*). Skip compressed debug.
      if (osec->flags & SHF_COMPRESSED)
        continue;
      for (SectionCommand *cmd : osec->commands) {
        auto *isd = dyn_cast<InputSectionDescription>(cmd);
        if (!isd)
          continue;
        for (InputSection *isec : isd->sections) {
          if (isa<SyntheticSection>(isec))
            continue;
          invokeOnRelocs(*isec, scanNonAllocSectionRelocs<ELFT>, ctx, *isec,
                         fileEntries);
        }
      }
    }
  }

  // 3. Scan .eh_frame relocations (CIE personality, FDE initial_location,
  // LSDA).
  if (ctx.in.ehFrame && ctx.in.ehFrame->isNeeded() &&
      ctx.in.ehFrame->getParent()) {
    OutputSection *ehOutSec = ctx.in.ehFrame->getParent();
    uint64_t ehBaseOff = ctx.in.ehFrame->outSecOff;
    for (EhInputSection *ehSec : ctx.in.ehFrame->sections) {
      if (!ehSec->isLive())
        continue;
      ArrayRef<Relocation> rels = ehSec->relocs();
      for (size_t ri = 0; ri < rels.size(); ++ri) {
        const Relocation &rel = rels[ri];
        if (rel.expr == R_NONE)
          continue;
        if (em == EM_RISCV && rel.expr == RE_RISCV_ADD) {
          if (ri + 1 < rels.size() && rels[ri + 1].offset == rel.offset) {
            const Relocation &sub = rels[ri + 1];
            uint64_t T = rel.sym ? rel.sym->getVA(ctx, rel.addend) : rel.addend;
            uint64_t B = sub.sym ? sub.sym->getVA(ctx, sub.addend) : sub.addend;
            uint32_t tc = fgkaslrTargetChunk(ctx, rel.sym, rel.addend, T);
            uint32_t bc = fgkaslrTargetChunk(ctx, sub.sym, sub.addend, B);
            if (tc != bc) {
              Err(ctx) << ehSec->getLocation(rel.offset)
                       << ": -z fgkaslr: difference relocation in .eh_frame "
                          "crosses chunks";
              return;
            }
            ++ri;
          }
          continue;
        }
        uint64_t placeOff = ehBaseOff + rel.offset;
        uint64_t placeVA = ehOutSec->addr + placeOff;
        uint8_t kind = FGK_NONE;
        int64_t placeAdj = 0;
        uint64_t targetVA = 0;
        uint32_t tc = FGK_CHUNK_NONE;
        if (!classifyAllocReloc(ctx, *ehSec, rel, placeVA, kind, placeAdj,
                                targetVA, tc))
          return;
        if (!kind)
          continue;
        if (isRelocPcRel(kind) &&
            !checkPcRelWorstCaseRange(ctx, fgk, ehSec, rel.offset, placeVA,
                                      FGK_CHUNK_NONE, targetVA, tc, kind))
          return;
        if (tc != FGK_CHUNK_NONE) {
          RawFgEntry ent{ehOutSec, placeOff, kind, tc, targetVA, placeVA};
          runtimeEntries.push_back(ent);
        }
      }
    }
  }

  // 4. Emit FG relocations for range-extension Thunks.
  fgkaslrClearThunkRelocs(ctx);
  for (OutputSection *osec : ctx.outputSections) {
    if (!(osec->flags & SHF_EXECINSTR))
      continue;
    for (SectionCommand *cmd : osec->commands) {
      auto *isd = dyn_cast<InputSectionDescription>(cmd);
      if (!isd)
        continue;
      for (auto &[ts, _] : isd->thunkSections)
        ts->recordFgkaslrRelocs();
    }
  }
  for (const FgkaslrThunkReloc &tr : fgk.thunkRelocs) {
    OutputSection *osec = tr.tsec->getParent();
    if (!osec)
      continue;
    uint32_t pc = fgkaslrGetSectionChunk(ctx, tr.tsec);
    uint64_t placeOff = tr.tsec->outSecOff + tr.offsetInThunkSec;
    uint64_t placeVA = osec->addr + placeOff;
    uint64_t targetVA = tr.dest->isInPlt(ctx) ? tr.dest->getPltVA(ctx)
                                              : tr.dest->getVA(ctx, tr.addend);
    uint32_t tc = tr.dest->isInPlt(ctx)
                      ? FGK_CHUNK_NONE
                      : fgkaslrTargetChunk(ctx, tr.dest, tr.addend, targetVA);
    bool pcRel = isRelocPcRel(tr.kind);
    bool moves = pcRel ? (pc != tc) : (tc != FGK_CHUNK_NONE);
    if (!moves)
      continue;
    if (pcRel &&
        !checkPcRelWorstCaseRange(ctx, fgk, tr.tsec, tr.offsetInThunkSec,
                                  placeVA, pc, targetVA, tc, tr.kind))
      return;
    RawFgEntry ent{osec, placeOff, tr.kind, tc, targetVA, placeVA};
    runtimeEntries.push_back(ent);
  }

  // 5. Dynamic relocations (.rela.dyn / .init.rela.dyn / .rela.plt) and RELR.
  uint8_t abs64Kind = abs64RelocKind(em);
  auto checkNoTableOverlapWithDynReloc = [&](uint64_t rOffset) -> bool {
    OutputSection *os = findAllocSectionForRange(ctx, rOffset, rOffset + 1);
    if (!os)
      return true;
    if (findTableRange(os, rOffset - os->addr, 8)) {
      Err(ctx) << "-z fgkaslr: dynamic relocation at 0x" << utohexstr(rOffset)
               << " overlaps a declared FG-KASLR table";
      return false;
    }
    return true;
  };

  auto scanDynRelaSec = [&](RelocationBaseSection *dynSec) -> bool {
    if (!dynSec || !dynSec->isNeeded() || !dynSec->getParent())
      return true;
    if (!ctx.arg.isRela) {
      Err(ctx) << "-z fgkaslr: SHT_REL dynamic relocations are not supported";
      return false;
    }
    dynSec->ensureRelsComputed();
    OutputSection *osec = dynSec->getParent();
    size_t idx = 0;
    for (const DynamicReloc &dr : llvm::concat<const DynamicReloc>(
             dynSec->relativeRelocs, dynSec->relocs)) {
      uint64_t entryOff = dynSec->outSecOff + idx * sizeof(Elf64_Rela);
      ++idx;
      if (!checkNoTableOverlapWithDynReloc(dr.r_offset))
        return false;

      // r_offset (+0): if relocated place lies in a randomized chunk c, fix up
      // r_offset with the architecture's 64-bit absolute relocation type.
      uint32_t pc = dr.inputSec ? fgkaslrGetSectionChunk(ctx, dr.inputSec)
                                : fgkaslrGetChunkOfVA(ctx, dr.r_offset);
      if (pc != FGK_CHUNK_NONE) {
        RawFgEntry ent{osec, entryOff,    abs64Kind,
                       pc,   dr.r_offset, osec->addr + entryOff};
        runtimeEntries.push_back(ent);
      }

      // r_addend (+16): skip symbolic dynamic relocations against symbol 0
      // (undefined weak) or against .dynsym (handled via .dynsym st_value).
      if (dr.needsDynSymIndex())
        continue;
      if (dr.getExpr() != R_ABS && dr.getExpr() != R_ADDEND)
        continue;
      uint64_t addVA = static_cast<uint64_t>(dr.addend);
      const Symbol *sym = (dr.sym == ctx.dummySym) ? nullptr : dr.sym;
      uint32_t tc = fgkaslrTargetChunk(
          ctx, sym, sym ? (dr.addend - int64_t(sym->getVA(ctx))) : dr.addend,
          addVA);
      if (tc != FGK_CHUNK_NONE) {
        RawFgEntry ent{osec, entryOff + 16, abs64Kind,
                       tc,   addVA,         osec->addr + entryOff + 16};
        runtimeEntries.push_back(ent);
      }
    }
    return true;
  };

  if (!scanDynRelaSec(ctx.in.relaDyn.get()) ||
      !scanDynRelaSec(ctx.in.relaPlt.get()))
    return;

  // Per-chunk SHT_RELR address words.
  auto scanRelrSec = [&](RelrBaseSection *baseSec) -> bool {
    if (!baseSec || !baseSec->isNeeded() || !baseSec->getParent())
      return true;
    auto *relrSec = static_cast<RelrSection<ELFT> *>(baseSec);
    for (const RelativeReloc &rr : relrSec->relocs)
      if (!checkNoTableOverlapWithDynReloc(rr.getOffset()))
        return false;
    OutputSection *osec = relrSec->getParent();
    ArrayRef<typename ELFT::Relr> words = relrSec->getRelrRelocs();
    for (size_t j = 0; j < words.size(); ++j) {
      uint64_t val = words[j];
      if (val & 1)
        continue; // bitmap or padding word
      uint32_t c = fgkaslrGetChunkOfVA(ctx, val);
      if (c != FGK_CHUNK_NONE) {
        uint64_t entryOff = relrSec->outSecOff + j * 8;
        RawFgEntry ent{osec, entryOff, abs64Kind,
                       c,    val,      osec->addr + entryOff};
        runtimeEntries.push_back(ent);
      }
    }
    return true;
  };

  if (!scanRelrSec(ctx.in.relrDyn.get()) ||
      !scanRelrSec(ctx.in.relrAuthDyn.get()))
    return;

  // 6. Symbol tables: .dynsym (runtime) and .symtab (file-only).
  auto scanSymTab = [&](SymbolTableBaseSection *stab, bool isRuntime) {
    if (!stab || !stab->isNeeded() || !stab->getParent())
      return;
    OutputSection *osec = stab->getParent();
    ArrayRef<SymbolTableEntry> syms = stab->getSymbols();
    for (size_t i = 0; i < syms.size(); ++i) {
      Symbol *sym = syms[i].sym;
      auto *ds = dyn_cast<Defined>(sym);
      if (!ds || !ds->section)
        continue;
      uint32_t tc = fgkaslrGetSectionChunk(ctx, ds->section);
      if (tc == FGK_CHUNK_NONE)
        continue;
      // Symbol index i + 1 (index 0 is STN_UNDEF); Elf64_Sym::st_value is at
      // +8.
      uint64_t stValOff = stab->outSecOff + (i + 1) * sizeof(Elf64_Sym) + 8;
      uint64_t stVal = ds->getVA(ctx);
      RawFgEntry ent{osec, stValOff, abs64Kind,
                     tc,   stVal,    isRuntime ? (osec->addr + stValOff) : 0};
      if (isRuntime)
        runtimeEntries.push_back(ent);
      else
        fileEntries.push_back(ent);
    }
  };
  scanSymTab(ctx.in.dynSymTab.get(), /*isRuntime=*/true);
  scanSymTab(ctx.in.symTab.get(), /*isRuntime=*/false);

  // 7. Verify BYADDR fields on all table descriptors against canonical bytes
  //    and static-relocation target chunks.
  for (uint32_t ti = 0; ti < tables.size(); ++ti) {
    const FgkTableDesc &td = tables[ti];
    if (td.count == 0)
      continue;
    bool anyByAddr = llvm::any_of(td.fields, [](const FgkFieldDesc &f) {
      return (f.flags & FGK_FF_BYADDR) != 0;
    });
    if (!anyByAddr)
      continue;

    uint64_t byteLen = td.count * td.entsize;
    std::vector<uint8_t> buf(byteLen, 0);
    renderOutputSectionSlice<ELFT>(ctx, td.osec, td.offset, byteLen, buf);
    uint64_t tabVA = td.osec->addr + td.offset;

    for (uint64_t ei = 0; ei < td.count; ++ei) {
      const uint8_t *entPtr = buf.data() + ei * td.entsize;
      uint64_t entVA = tabVA + ei * td.entsize;
      for (uint32_t fi = 0; fi < td.fields.size(); ++fi) {
        const FgkFieldDesc &fd = td.fields[fi];
        if (!(fd.flags & FGK_FF_BYADDR))
          continue;
        uint64_t fieldVA = entVA + fd.offset;
        uint64_t T = 0;
        switch (fd.kind) {
        case FGK_FK_REL32:
          T = fieldVA +
              static_cast<uint64_t>(static_cast<int64_t>(
                  static_cast<int32_t>(read32le(entPtr + fd.offset))));
          break;
        case FGK_FK_SOFF32:
          T = td.base +
              static_cast<uint64_t>(static_cast<int64_t>(
                  static_cast<int32_t>(read32le(entPtr + fd.offset))));
          break;
        case FGK_FK_UOFF32:
          T = td.base + read32le(entPtr + fd.offset);
          break;
        case FGK_FK_ABS32:
          T = read32le(entPtr + fd.offset);
          break;
        case FGK_FK_ABS64:
          T = read64le(entPtr + fd.offset);
          break;
        }
        uint32_t addrChunk = fgkaslrGetChunkOfVA(ctx, T);
        auto it = byAddrRelocChunks.find(makeByAddrKey(ti, ei, fi));
        if (it != byAddrRelocChunks.end() && it->second != addrChunk) {
          Err(ctx) << "-z fgkaslr: BYADDR field at 0x" << utohexstr(fieldVA)
                   << " in " << td.osec->name << " decodes to 0x"
                   << utohexstr(T) << " (chunk " << int(addrChunk)
                   << "), mismatching relocation target chunk "
                   << int(it->second);
          return;
        }
      }
    }
  }

  if (errCount(ctx))
    return;

  // 8. Build sectref table:
  //    [0] = .text (rand_sectref)
  //    then other referenced SHF_ALLOC OutputSections in sectionIndex order
  //    then referenced non-SHF_ALLOC OutputSections in sectionIndex order.
  DenseSet<OutputSection *> refSet;
  refSet.insert(fgk.textSec);
  for (const FgkTableDesc &td : tables) {
    refSet.insert(td.osec);
    for (const FgkCompanionDesc &cd : td.companions)
      refSet.insert(cd.osec);
  }
  for (const RawFgEntry &e : runtimeEntries)
    refSet.insert(e.osec);
  if (relaSec && relaSec->isNeeded())
    for (const RawFgEntry &e : fileEntries)
      refSet.insert(e.osec);

  SmallVector<OutputSection *, 0> allocSecs, nonAllocSecs;
  for (OutputSection *osec : ctx.outputSections) {
    if (osec == fgk.textSec || !refSet.contains(osec))
      continue;
    if (osec->flags & SHF_ALLOC)
      allocSecs.push_back(osec);
    else
      nonAllocSecs.push_back(osec);
  }

  SmallVector<OutputSection *, 0> sectrefSecs;
  sectrefSecs.push_back(fgk.textSec);
  sectrefSecs.append(allocSecs.begin(), allocSecs.end());
  sectrefSecs.append(nonAllocSecs.begin(), nonAllocSecs.end());
  if (sectrefSecs.size() > 0x1000000) {
    Err(ctx) << "-z fgkaslr: too many referenced sections (> 16777216)";
    return;
  }

  DenseMap<const OutputSection *, uint32_t> secToRef;
  for (uint32_t i = 0; i < sectrefSecs.size(); ++i)
    secToRef[sectrefSecs[i]] = i;

  // Build .gnu.fgkaslr string table (strtab[0] == '\0').
  SmallVector<uint8_t, 0> strtab;
  strtab.push_back(0);
  SmallVector<uint32_t, 0> sectrefNameOffs(sectrefSecs.size());
  for (uint32_t i = 0; i < sectrefSecs.size(); ++i) {
    sectrefNameOffs[i] = strtab.size();
    StringRef name = sectrefSecs[i]->name;
    strtab.append(name.begin(), name.end());
    strtab.push_back(0);
  }

  // Encode packed runtime stream.
  SmallVector<PackEnt, 0> packInput;
  packInput.reserve(runtimeEntries.size());
  for (const RawFgEntry &e : runtimeEntries)
    packInput.push_back({secToRef.lookup(e.osec), e.kind, 0, e.tchunk, e.offset,
                         e.target, e.placeVA});
  SmallVector<uint8_t, 0> packedBytes;
  if (!packInput.empty() &&
      !encodePackedStream(ctx, fgk, packInput, packedBytes))
    return;

  // Serialize sorted/unsorted table descriptors.
  SmallVector<uint8_t, 0> sortedBytes;
  for (const FgkTableDesc &td : tables) {
    size_t baseOff = sortedBytes.size();
    size_t fieldsLen = alignTo(td.fields.size() * 4, 8);
    size_t recLen = 40 + fieldsLen + td.companions.size() * 32;
    sortedBytes.resize(baseOff + recLen, 0);
    uint8_t *p = sortedBytes.data() + baseOff;
    write32le(p + 0, secToRef.lookup(td.osec));
    write32le(p + 4, td.entsize);
    write64le(p + 8, td.offset);
    write64le(p + 16, td.count);
    write64le(p + 24, td.base);
    write32le(p + 32, td.fields.size());
    write32le(p + 36, td.companions.size());
    uint8_t *fp = p + 40;
    for (const FgkFieldDesc &fd : td.fields) {
      write16le(fp + 0, fd.offset);
      fp[2] = fd.kind;
      fp[3] = fd.flags;
      fp += 4;
    }
    uint8_t *cp = p + 40 + fieldsLen;
    for (const FgkCompanionDesc &cd : td.companions) {
      write32le(cp + 0, secToRef.lookup(cd.osec));
      cp[4] = cd.kind;
      cp[5] = cd.width;
      cp[6] = cd.flags;
      cp[7] = cd.strideLog2;
      write64le(cp + 8, cd.offset);
      write64le(cp + 16, cd.size);
      write32le(cp + 24, cd.entsize);
      write32le(cp + 28, cd.stream);
      cp += 32;
    }
  }

  // Assemble .gnu.fgkaslr (184-byte struct fgk_hdr + chunks + sectrefs + sorted
  // + strtab + [8-byte align] + packed).
  constexpr uint64_t kHdrSize = 184;
  uint64_t chunksOff = kHdrSize;
  uint64_t sectrefsOff = chunksOff + uint64_t(fgk.slots.size()) * 8;
  uint64_t sortedOff = sectrefsOff + uint64_t(sectrefSecs.size()) * 24;
  uint64_t strtabOff = sortedOff + sortedBytes.size();
  uint64_t afterStrtab = strtabOff + strtab.size();
  uint64_t packedOff = packedBytes.empty() ? 0 : alignTo(afterStrtab, 8);
  uint64_t totalMetaSize = packedBytes.empty()
                               ? alignTo(afterStrtab, 8)
                               : (packedOff + packedBytes.size());

  metaSec->data.assign(totalMetaSize, 0);
  uint8_t *hdr = metaSec->data.data();
  write32le(hdr + 0, FGK_MAGIC);
  write16le(hdr + 4, FGK_VERSION);
  write16le(hdr + 6, 0); // flags
  write32le(hdr + 8, FGK_PRNG_CHACHA20_FY_V1);
  write32le(hdr + 12, 0); // rand_sectref (.text is sectref 0)
  write64le(hdr + 16, fgk.randStartVA);
  write64le(hdr + 24, fgk.randSize);
  write64le(hdr + 32, seedVaddr);
  write32le(hdr + 40, fgk.slots.size());
  write32le(hdr + 44, sectrefSecs.size());
  write32le(hdr + 48, tables.size());
  write32le(hdr + 52, 0); // reserved
  write64le(hdr + 56, chunksOff);
  write64le(hdr + 64, sectrefsOff);
  write64le(hdr + 72, sortedOff);
  write64le(hdr + 80, strtabOff);
  write64le(hdr + 88, strtab.size());
  write64le(hdr + 96, packedOff);
  write64le(hdr + 104, packedBytes.size());
  write64le(hdr + 112, packInput.size());
  // applied_seed[32] at +120 and canon_digest[32] at +152 remain zero.

  uint8_t *cp = metaSec->data.data() + chunksOff;
  for (const FgkaslrSlotInfo &slot : fgk.slots) {
    write32le(cp + 0, slot.firstGranule);
    write32le(cp + 4, slot.ngranules);
    cp += 8;
  }

  uint8_t *sp = metaSec->data.data() + sectrefsOff;
  for (uint32_t i = 0; i < sectrefSecs.size(); ++i) {
    OutputSection *os = sectrefSecs[i];
    bool isAlloc = (os->flags & SHF_ALLOC) != 0;
    write32le(sp + 0, sectrefNameOffs[i]);
    write32le(sp + 4, isAlloc ? FGK_SR_ALLOC : 0);
    write64le(sp + 8, isAlloc ? os->addr : 0);
    write64le(sp + 16, os->size);
    sp += 24;
  }

  if (!sortedBytes.empty())
    memcpy(metaSec->data.data() + sortedOff, sortedBytes.data(),
           sortedBytes.size());
  memcpy(metaSec->data.data() + strtabOff, strtab.data(), strtab.size());
  if (!packedBytes.empty())
    memcpy(metaSec->data.data() + packedOff, packedBytes.data(),
           packedBytes.size());

  metaSec->getParent()->size = metaSec->getSize();
  metaSec->getParent()->addralign = 8;

  // 9. Assemble file-only .gnu.fgkaslr.rela sorted by (sectref, r_offset).
  if (relaSec && relaSec->isNeeded() && relaSec->getParent()) {
    struct FileRela {
      uint32_t sr;
      RawFgEntry ent;
    };
    SmallVector<FileRela, 0> frelas;
    frelas.reserve(fileEntries.size());
    for (const RawFgEntry &e : fileEntries)
      frelas.push_back({secToRef.lookup(e.osec), e});
    llvm::sort(frelas, [](const FileRela &a, const FileRela &b) {
      return std::tie(a.sr, a.ent.offset) < std::tie(b.sr, b.ent.offset);
    });

    for (size_t i = 1; i < frelas.size(); ++i) {
      if (frelas[i].sr == frelas[i - 1].sr &&
          frelas[i].ent.offset <
              frelas[i - 1].ent.offset + relocWidth(frelas[i - 1].ent.kind)) {
        Err(ctx) << "-z fgkaslr: overlapping file-only FG relocations in "
                 << frelas[i].ent.osec->name << " at offset 0x"
                 << utohexstr(frelas[i].ent.offset);
        return;
      }
    }

    relaSec->data.assign(frelas.size() * 24, 0);
    uint8_t *rp = relaSec->data.data();
    for (const FileRela &fr : frelas) {
      uint64_t rInfo = (uint64_t(fr.ent.tchunk) << 32) |
                       ((uint64_t(fr.sr) & 0xffffffull) << 8) |
                       uint64_t(fr.ent.kind);
      write64le(rp + 0, fr.ent.offset);
      write64le(rp + 8, rInfo);
      write64le(rp + 16, fr.ent.target);
      rp += 24;
    }

    OutputSection *relaOut = relaSec->getParent();
    relaOut->size = relaSec->getSize();
    relaOut->entsize = sizeof(Elf64_Rela);
    relaOut->link = metaSec->getParent()->sectionIndex;
    relaOut->info = 0;
    relaOut->addralign = 8;
  }
}

template void elf::fgkaslrFinalize<ELF32LE>(Ctx &);
template void elf::fgkaslrFinalize<ELF32BE>(Ctx &);
template void elf::fgkaslrFinalize<ELF64LE>(Ctx &);
template void elf::fgkaslrFinalize<ELF64BE>(Ctx &);
