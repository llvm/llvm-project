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

uint32_t elf::fgkaslrGetSectionChunk(const Ctx &ctx, const SectionBase *sec) {
  if (!ctx.fgkaslr || !ctx.fgkaslr->active || !sec)
    return FGK_CHUNK_NONE;
  auto it = ctx.fgkaslr->sectionToChunk.find(sec);
  return it != ctx.fgkaslr->sectionToChunk.end() ? it->second : FGK_CHUNK_NONE;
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

// Metadata & Packed Stream Emission ------------------------------------------

namespace {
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

static uint8_t abs64RelocKind(uint16_t em) {
  return em == EM_X86_64 ? FGK_ABS64 : FGK_NONE;
}

static unsigned relocWidth(uint8_t kind) {
  switch (kind) {
  case FGK_ABS64:
  case FGK_REL64:
    return 8;
  case FGK_ABS32:
  case FGK_REL32:
  case FGK_X86_64_32S:
    return 4;
  default:
    return 0;
  }
}

static bool isRelocPcRel(uint8_t kind) {
  return kind == FGK_REL32 || kind == FGK_REL64;
}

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

static bool overlapsRandRegion(const FgkaslrContext &fgk, uint64_t start,
                               uint64_t end) {
  return start < fgk.randStartVA + fgk.randSize && end > fgk.randStartVA;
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
  (void)kind;
  (void)placeVA;
  uint64_t lo = target, wlen = 1;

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

  for (const RelTy &rel : rels) {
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

    uint8_t kind = FGK_NONE;
    if (em == EM_X86_64) {
      if (type == R_X86_64_64)
        kind = FGK_ABS64;
      else if (type == R_X86_64_32)
        kind = FGK_ABS32;
      else if (type == R_X86_64_32S)
        kind = FGK_X86_64_32S;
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

  SmallVector<RawFgEntry, 0> runtimeEntries;
  SmallVector<RawFgEntry, 0> fileEntries;
  uint16_t em = ctx.arg.emachine;

  auto addRuntimeCandidate = [&](RawFgEntry ent) {
    bool moves = isRelocPcRel(ent.kind)
                     ? (fgkaslrGetChunkOfVA(ctx, ent.placeVA) != ent.tchunk)
                     : (ent.tchunk != FGK_CHUNK_NONE);
    if (moves)
      runtimeEntries.push_back(ent);
  };

  // 1. Scan SHF_ALLOC InputSections and non-SHF_ALLOC InputSections (.debug_*).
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
          if (isec == ctx.in.ehFrame.get() || isec == ctx.in.ehFrameHdr.get())
            continue;

          ArrayRef<Relocation> rels = isec->relocs();
          uint32_t pc = fgkaslrGetSectionChunk(ctx, isec);
          for (size_t ri = 0; ri < rels.size(); ++ri) {
            const Relocation &rel = rels[ri];
            if (rel.expr == R_NONE || rel.expr == R_RELAX_HINT)
              continue;

            // GOTOFF64 (sym + a - gotVA): .got never moves, so fold to
            // FGK_ABS64 with effective canonical target T - gotVA.
            if (rel.expr == R_GOTREL && em == EM_X86_64 &&
                rel.type == R_X86_64_GOTOFF64) {
              uint64_t T = rel.sym->getVA(ctx, rel.addend);
              uint32_t tc = fgkaslrTargetChunk(ctx, rel.sym, rel.addend, T);
              if (tc != FGK_CHUNK_NONE) {
                uint64_t off = isec->outSecOff + rel.offset;
                RawFgEntry ent{osec,
                               off,
                               FGK_ABS64,
                               tc,
                               T - ctx.in.got->getVA(),
                               osec->addr + off};
                addRuntimeCandidate(ent);
              }
              continue;
            }

            uint64_t origPlaceVA = osec->addr + isec->outSecOff + rel.offset;
            uint8_t kind = FGK_NONE;
            int64_t placeAdj = 0;
            uint64_t targetVA = 0;
            uint32_t tc = FGK_CHUNK_NONE;
            if (!classifyAllocReloc(ctx, *isec, rel, origPlaceVA, kind,
                                    placeAdj, targetVA, tc))
              return;
            if (!kind)
              continue;

            uint64_t finalOff = static_cast<uint64_t>(
                int64_t(isec->outSecOff + rel.offset) + placeAdj);
            uint64_t finalPlaceVA = osec->addr + finalOff;

            if (isRelocPcRel(kind) &&
                !checkPcRelWorstCaseRange(ctx, fgk, isec, rel.offset,
                                          finalPlaceVA, pc, targetVA, tc, kind))
              return;

            RawFgEntry ent{osec, finalOff, kind, tc, targetVA, finalPlaceVA};
            addRuntimeCandidate(ent);
          }
        }
      }
    } else {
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

  // 2. Scan .eh_frame relocations (CIE personality, FDE initial_location,
  // LSDA).
  if (ctx.in.ehFrame && ctx.in.ehFrame->isNeeded() &&
      ctx.in.ehFrame->getParent()) {
    OutputSection *ehOutSec = ctx.in.ehFrame->getParent();
    uint64_t ehBaseOff = ctx.in.ehFrame->outSecOff;
    for (EhInputSection *ehSec : ctx.in.ehFrame->sections) {
      if (!ehSec->isLive())
        continue;
      for (const Relocation &rel : ehSec->relocs()) {
        if (rel.expr == R_NONE)
          continue;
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
        if (tc != FGK_CHUNK_NONE)
          runtimeEntries.push_back(
              {ehOutSec, placeOff, kind, tc, targetVA, placeVA});
      }
    }
  }

  // 3. Dynamic relocations (.rela.dyn / .init.rela.dyn / .rela.plt).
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

      uint32_t pc = dr.inputSec ? fgkaslrGetSectionChunk(ctx, dr.inputSec)
                                : fgkaslrGetChunkOfVA(ctx, dr.r_offset);
      if (pc != FGK_CHUNK_NONE) {
        RawFgEntry ent;
        ent.osec = osec;
        ent.offset = entryOff;
        ent.placeVA = osec->addr + entryOff;
        ent.kind = abs64RelocKind(em);
        ent.tchunk = pc;
        ent.target = dr.r_offset;
        runtimeEntries.push_back(ent);
      }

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
        RawFgEntry ent;
        ent.osec = osec;
        ent.offset = entryOff + 16;
        ent.placeVA = osec->addr + entryOff + 16;
        ent.kind = abs64RelocKind(em);
        ent.tchunk = tc;
        ent.target = addVA;
        runtimeEntries.push_back(ent);
      }
    }
    return true;
  };

  if (!scanDynRelaSec(ctx.in.relaDyn.get()) ||
      !scanDynRelaSec(ctx.in.relaPlt.get()))
    return;

  // Per-chunk SHT_RELR address words.
  auto scanRelrSec = [&](RelrBaseSection *baseSec) {
    if (!baseSec || !baseSec->isNeeded() || !baseSec->getParent())
      return;
    auto *relrSec = static_cast<RelrSection<ELFT> *>(baseSec);
    OutputSection *osec = relrSec->getParent();
    ArrayRef<typename ELFT::Relr> words = relrSec->getRelrRelocs();
    for (size_t j = 0; j < words.size(); ++j) {
      uint64_t val = words[j];
      if (val & 1)
        continue; // bitmap or padding word
      uint32_t c = fgkaslrGetChunkOfVA(ctx, val);
      if (c != FGK_CHUNK_NONE) {
        uint64_t entryOff = relrSec->outSecOff + j * 8;
        RawFgEntry ent;
        ent.osec = osec;
        ent.offset = entryOff;
        ent.placeVA = osec->addr + entryOff;
        ent.kind = abs64RelocKind(em);
        ent.tchunk = c;
        ent.target = val;
        runtimeEntries.push_back(ent);
      }
    }
  };
  scanRelrSec(ctx.in.relrDyn.get());
  scanRelrSec(ctx.in.relrAuthDyn.get());

  // 4. Symbol tables: .dynsym (runtime) and .symtab (file-only).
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
      uint64_t stValOff = stab->outSecOff + (i + 1) * sizeof(Elf64_Sym) + 8;
      uint64_t stVal = ds->getVA(ctx);
      RawFgEntry ent;
      ent.osec = osec;
      ent.offset = stValOff;
      ent.placeVA = isRuntime ? (osec->addr + stValOff) : 0;
      ent.kind = abs64RelocKind(em);
      ent.tchunk = tc;
      ent.target = stVal;
      if (isRuntime)
        runtimeEntries.push_back(ent);
      else
        fileEntries.push_back(ent);
    }
  };
  scanSymTab(ctx.in.dynSymTab.get(), /*isRuntime=*/true);
  scanSymTab(ctx.in.symTab.get(), /*isRuntime=*/false);

  if (errCount(ctx))
    return;

  // 5. Build sectref table ([0] = .text, then referenced SHF_ALLOC sections,
  //    then referenced non-SHF_ALLOC sections).
  DenseSet<OutputSection *> refSet;
  refSet.insert(fgk.textSec);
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
    Err(ctx) << "-z fgkaslr: too many referenced output sections ("
             << sectrefSecs.size() << " > 16777216)";
    return;
  }

  DenseMap<const OutputSection *, uint32_t> secToRef;
  for (uint32_t i = 0; i < sectrefSecs.size(); ++i)
    secToRef[sectrefSecs[i]] = i;

  SmallVector<uint8_t, 0> strtab;
  strtab.push_back(0);
  SmallVector<uint32_t, 0> sectrefNameOffs(sectrefSecs.size());
  for (uint32_t i = 0; i < sectrefSecs.size(); ++i) {
    sectrefNameOffs[i] = strtab.size();
    StringRef name = sectrefSecs[i]->name;
    strtab.append(name.begin(), name.end());
    strtab.push_back(0);
  }

  SmallVector<PackEnt, 0> packInput;
  packInput.reserve(runtimeEntries.size());
  for (const RawFgEntry &e : runtimeEntries) {
    packInput.push_back({secToRef.lookup(e.osec), e.kind, 0, e.tchunk, e.offset,
                         e.target, e.placeVA});
  }
  SmallVector<uint8_t, 0> packedBytes;
  if (!packInput.empty() &&
      !encodePackedStream(ctx, fgk, packInput, packedBytes))
    return;

  constexpr uint64_t kHdrSize = 184;
  uint64_t chunksOff = kHdrSize;
  uint64_t sectrefsOff = chunksOff + uint64_t(fgk.slots.size()) * 8;
  uint64_t sortedOff = sectrefsOff + uint64_t(sectrefSecs.size()) * 24;
  uint64_t strtabOff = sortedOff;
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
  write32le(hdr + 48, 0); // nsorted
  write32le(hdr + 52, 0); // reserved
  write64le(hdr + 56, chunksOff);
  write64le(hdr + 64, sectrefsOff);
  write64le(hdr + 72, sortedOff);
  write64le(hdr + 80, strtabOff);
  write64le(hdr + 88, strtab.size());
  write64le(hdr + 96, packedOff);
  write64le(hdr + 104, packedBytes.size());
  write64le(hdr + 112, packInput.size());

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
