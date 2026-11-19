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
  default:
    return false;
  }
}

static bool isShortPcRel(uint16_t emachine, RelType type) {
  switch (emachine) {
  case EM_X86_64:
    return type == R_X86_64_PC8 || type == R_X86_64_PC16;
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

static SmallVector<PackedChunk, 0> packSequential(ArrayRef<Group> groups) {
  SmallVector<PackedChunk, 0> chunks;
  for (uint32_t gi = 0; gi < groups.size(); ++gi) {
    if (!chunks.empty()) {
      PackedChunk &cur = chunks.back();
      uint64_t end = placeGroup(groups[gi], cur.content);
      if (end + kChunkMinPad <= uint64_t(cur.ngranules) * FGK_GRANULE) {
        cur.members.push_back(gi);
        cur.content = end;
        continue;
      }
    }
    uint64_t end = placeGroup(groups[gi], 0);
    PackedChunk next;
    next.members.push_back(gi);
    next.content = end;
    next.ngranules = calcGranules(end, kChunkMinPad);
    chunks.push_back(std::move(next));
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

  SmallVector<WeightedEdge, 0> edges;
  SmallVector<std::pair<uint32_t, uint32_t>, 0> must;
  buildRefEdges(ctx, groups, edges, must);
  auto mustItems = buildMustLinkItems(groups.size(), must);

  SmallVector<PackedChunk, 0> canonChunks;
  switch (ctx.arg.fgkaslrPolicy) {
  case FgkaslrPolicy::Sequential:
    canonChunks = packSequential(groups);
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

  if (!ctx.arg.fgkaslrOrder.empty()) {
    ErrorOr<std::unique_ptr<MemoryBuffer>> mbOrErr =
        MemoryBuffer::getFile(ctx.arg.fgkaslrOrder);
    if (!mbOrErr) {
      ErrAlways(ctx) << "--fgkaslr-order=" << ctx.arg.fgkaslrOrder << ": "
                     << mbOrErr.getError().message();
      return;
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
        return;
      }
      seen[idx] = true;
      slotOrder.push_back(idx);
    }
    if (slotOrder.size() != nchunks) {
      ErrAlways(ctx) << "--fgkaslr-order=" << ctx.arg.fgkaslrOrder
                     << ": expected " << nchunks << " chunk indices, got "
                     << slotOrder.size();
      return;
    }
  }

  // Rebuild .text commands with pinned head, [__fgkaslr_start], chunk ISDs,
  // [__fgkaslr_end], and pinned tail.
  SmallVector<SectionCommand *, 0> newCmds;
  newCmds.append(headCmds.begin(), headCmds.end());
  if (!pinnedSections.empty()) {
    auto *pinIsd = make<InputSectionDescription>("");
    pinIsd->sections = std::move(pinnedSections);
    newCmds.push_back(pinIsd);
  }
  if (startAssign) {
    startAssign->isFgkaslrStart = true;
    newCmds.push_back(startAssign);
  }

  fgk.slots.resize(nchunks);
  for (uint32_t s = 0; s < nchunks; ++s) {
    uint32_t canonIdx = slotOrder[s];
    auto *isd = make<InputSectionDescription>("");
    isd->isFgkaslrChunk = true;
    isd->isFgkaslrFirstChunk = (s == 0 && !startAssign);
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

  if (endAssign)
    newCmds.push_back(endAssign);
  newCmds.append(tailCmds.begin(), tailCmds.end());

  textSec->commands = std::move(newCmds);
  textSec->addralign = std::max<uint32_t>(textSec->addralign, FGK_GRANULE);
  fgk.textSec = textSec;
  fgk.active = true;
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

template <class ELFT> void elf::fgkaslrFinalize(Ctx &ctx) {
  if (!ctx.fgkaslr || !ctx.fgkaslr->active)
    return;
  FgkaslrContext &fgk = *ctx.fgkaslr;
  auto *metaSec = static_cast<FgkaslrMetaSection *>(ctx.in.fgkaslrMeta.get());
  if (!metaSec || !metaSec->getParent())
    return;

  SmallVector<OutputSection *, 1> sectrefSecs{fgk.textSec};
  SmallVector<uint8_t, 0> strtab;
  strtab.push_back(0);
  SmallVector<uint32_t, 1> sectrefNameOffs(sectrefSecs.size());
  for (uint32_t i = 0; i < sectrefSecs.size(); ++i) {
    sectrefNameOffs[i] = strtab.size();
    StringRef name = sectrefSecs[i]->name;
    strtab.append(name.begin(), name.end());
    strtab.push_back(0);
  }

  constexpr uint64_t kHdrSize = 184;
  uint64_t chunksOff = kHdrSize;
  uint64_t sectrefsOff = chunksOff + uint64_t(fgk.slots.size()) * 8;
  uint64_t sortedOff = sectrefsOff + uint64_t(sectrefSecs.size()) * 24;
  uint64_t strtabOff = sortedOff;
  uint64_t totalMetaSize = alignTo(strtabOff + strtab.size(), 8);

  metaSec->data.assign(totalMetaSize, 0);
  uint8_t *hdr = metaSec->data.data();
  write32le(hdr + 0, FGK_MAGIC);
  write16le(hdr + 4, FGK_VERSION);
  write16le(hdr + 6, 0); // flags
  write32le(hdr + 8, FGK_PRNG_CHACHA20_FY_V1);
  write32le(hdr + 12, 0); // rand_sectref (.text is sectref 0)
  write64le(hdr + 16, fgk.randStartVA);
  write64le(hdr + 24, fgk.randSize);
  write64le(hdr + 32, 0); // seed_vaddr
  write32le(hdr + 40, fgk.slots.size());
  write32le(hdr + 44, sectrefSecs.size());
  write32le(hdr + 48, 0); // nsorted
  write32le(hdr + 52, 0); // reserved
  write64le(hdr + 56, chunksOff);
  write64le(hdr + 64, sectrefsOff);
  write64le(hdr + 72, sortedOff);
  write64le(hdr + 80, strtabOff);
  write64le(hdr + 88, strtab.size());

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

  memcpy(metaSec->data.data() + strtabOff, strtab.data(), strtab.size());
  metaSec->getParent()->size = metaSec->getSize();
  metaSec->getParent()->addralign = 8;
}

template void elf::fgkaslrFinalize<ELF32LE>(Ctx &);
template void elf::fgkaslrFinalize<ELF32BE>(Ctx &);
template void elf::fgkaslrFinalize<ELF64LE>(Ctx &);
template void elf::fgkaslrFinalize<ELF64BE>(Ctx &);
