//===--- InfoByHwMode.h -----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Classes that implement data parameterized by HW modes for instruction
// selection. Currently it is ValueTypeByHwMode (parameterized ValueType),
// and RegSizeInfoByHwMode (parameterized register/spill size and alignment
// data).
//===----------------------------------------------------------------------===//

#ifndef LLVM_UTILS_TABLEGEN_COMMON_INFOBYHWMODE_H
#define LLVM_UTILS_TABLEGEN_COMMON_INFOBYHWMODE_H

#include "CodeGenHwModes.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SortedVectorMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/CodeGenTypes/MachineValueType.h"
#include "llvm/Support/Compiler.h"
#include <cassert>
#include <limits>
#include <map>
#include <string>
#include <tuple>

namespace llvm {

class CodeGenRegBank;
class CodeGenRegister;
class CodeGenRegisterClass;
class Record;
class raw_ostream;

template <typename InfoT, typename MapT = std::map<unsigned, InfoT>>
struct InfoByHwMode;

std::string getModeName(unsigned Mode);

enum : unsigned {
  DefaultMode = CodeGenHwModes::DefaultMode,
};

template <typename InfoByHwModeT>
void union_modes(const InfoByHwModeT &A, const InfoByHwModeT &B,
                 SmallVectorImpl<unsigned> &Modes) {
  auto AI = A.begin();
  auto BI = B.begin();

  // Skip default mode, but remember if we had one.
  bool HasDefault = false;
  if (AI != A.end() && AI->first == DefaultMode) {
    HasDefault = true;
    ++AI;
  }
  if (BI != B.end() && BI->first == DefaultMode) {
    HasDefault = true;
    ++BI;
  }

  while (AI != A.end()) {
    // If we're done with B, finish A.
    if (BI == B.end()) {
      for (; AI != A.end(); ++AI)
        Modes.push_back(AI->first);
      break;
    }

    if (BI->first < AI->first) {
      Modes.push_back(BI->first);
      ++BI;
    } else {
      Modes.push_back(AI->first);
      if (AI->first == BI->first)
        ++BI;
      ++AI;
    }
  }

  // Finish B.
  for (; BI != B.end(); ++BI)
    Modes.push_back(BI->first);

  // Make sure that the default mode is last on the list.
  if (HasDefault)
    Modes.push_back(DefaultMode);
}

template <typename InfoT, typename MapT> struct InfoByHwMode {
  using MapType = MapT;
  using PairType = typename MapType::value_type;
  using iterator = typename MapType::iterator;
  using const_iterator = typename MapType::const_iterator;

  explicit InfoByHwMode(const Record *Def = nullptr) : Def(Def) {};
  InfoByHwMode(const MapType &M) : Map(M) {}

  LLVM_ATTRIBUTE_ALWAYS_INLINE
  iterator begin() { return Map.begin(); }
  LLVM_ATTRIBUTE_ALWAYS_INLINE
  iterator end() { return Map.end(); }
  LLVM_ATTRIBUTE_ALWAYS_INLINE
  const_iterator begin() const { return Map.begin(); }
  LLVM_ATTRIBUTE_ALWAYS_INLINE
  const_iterator end() const { return Map.end(); }
  LLVM_ATTRIBUTE_ALWAYS_INLINE
  size_t size() const { return Map.size(); }
  LLVM_ATTRIBUTE_ALWAYS_INLINE
  bool empty() const { return Map.empty(); }

  LLVM_ATTRIBUTE_ALWAYS_INLINE
  bool hasMode(unsigned M) const { return Map.find(M) != Map.end(); }
  LLVM_ATTRIBUTE_ALWAYS_INLINE
  bool hasDefault() const {
    return !Map.empty() && Map.begin()->first == DefaultMode;
  }

  InfoT &get(unsigned Mode) {
    auto F = Map.find(Mode);
    if (F != Map.end())
      return F->second;

    // Copy and insert the default mode which should be first.
    assert(hasDefault());
    auto P = Map.try_emplace(Mode, Map.begin()->second);
    return P.first->second;
  }
  const InfoT &get(unsigned Mode) const {
    auto F = Map.find(Mode);
    if (F != Map.end())
      return F->second;
    // Get the default mode which should be first.
    F = Map.begin();
    assert(F != Map.end() && F->first == DefaultMode);
    return F->second;
  }

  LLVM_ATTRIBUTE_ALWAYS_INLINE
  bool isSimple() const {
    return Map.size() == 1 && Map.begin()->first == DefaultMode;
  }
  LLVM_ATTRIBUTE_ALWAYS_INLINE
  const InfoT &getSimple() const {
    assert(isSimple());
    return Map.begin()->second;
  }

  const Record *getRecord() const { return Def; }

protected:
  MapType Map;
  const Record *Def;
};

struct ValueTypeByHwMode : public InfoByHwMode<MVT> {
  ValueTypeByHwMode(const Record *R, const CodeGenHwModes &CGH);
  ValueTypeByHwMode(const Record *R, MVT T);
  ValueTypeByHwMode(MVT T) { Map.try_emplace(DefaultMode, T); }
  ValueTypeByHwMode() = default;

  bool operator==(const ValueTypeByHwMode &T) const;
  bool operator<(const ValueTypeByHwMode &T) const;

  bool isValid() const { return !Map.empty(); }
  MVT getType(unsigned Mode) const { return get(Mode); }
  void insertTypeForMode(unsigned Mode, MVT Type) {
    Map.try_emplace(Mode, Type);
  }

  static StringRef getMVTName(MVT T);
  void writeToStream(raw_ostream &OS) const;
  void dump() const;

  unsigned PtrAddrSpace = std::numeric_limits<unsigned>::max();
  bool isPointer() const {
    return PtrAddrSpace != std::numeric_limits<unsigned>::max();
  }
};

ValueTypeByHwMode getValueTypeByHwMode(const Record *Rec,
                                       const CodeGenHwModes &CGH);

raw_ostream &operator<<(raw_ostream &OS, const ValueTypeByHwMode &T);

struct RegSizeInfo {
  unsigned RegSize;
  unsigned SpillSize;
  unsigned SpillAlignment;

  RegSizeInfo(const Record *R);
  RegSizeInfo() = default;
  bool operator<(const RegSizeInfo &I) const;
  bool operator==(const RegSizeInfo &I) const {
    return std::tie(RegSize, SpillSize, SpillAlignment) ==
           std::tie(I.RegSize, I.SpillSize, I.SpillAlignment);
  }
  bool operator!=(const RegSizeInfo &I) const { return !(*this == I); }

  bool isSubClassOf(const RegSizeInfo &I) const;
  void writeToStream(raw_ostream &OS) const;
};

struct RegSizeInfoByHwMode : public InfoByHwMode<RegSizeInfo> {
  RegSizeInfoByHwMode(const Record *R, const CodeGenHwModes &CGH);
  RegSizeInfoByHwMode() = default;
  bool operator<(const RegSizeInfoByHwMode &VI) const;
  bool operator==(const RegSizeInfoByHwMode &VI) const;
  bool operator!=(const RegSizeInfoByHwMode &VI) const {
    return !(*this == VI);
  }

  bool isSubClassOf(const RegSizeInfoByHwMode &I) const;
  bool hasStricterSpillThan(const RegSizeInfoByHwMode &I) const;

  void writeToStream(raw_ostream &OS) const;

  void insertRegSizeForMode(unsigned Mode, RegSizeInfo Info) {
    Map.try_emplace(Mode, Info);
  }
};

raw_ostream &operator<<(raw_ostream &OS, const RegSizeInfo &T);
raw_ostream &operator<<(raw_ostream &OS, const RegSizeInfoByHwMode &T);

struct SubRegRange {
  uint32_t Size;
  uint32_t Offset;

  SubRegRange(const Record *R);
  SubRegRange(uint32_t Size, uint32_t Offset) : Size(Size), Offset(Offset) {}
};

struct SubRegRangeByHwMode : public InfoByHwMode<SubRegRange> {
  SubRegRangeByHwMode(const Record *R, const CodeGenHwModes &CGH);
  SubRegRangeByHwMode(SubRegRange Range) {
    Map.try_emplace(DefaultMode, Range);
  }
  SubRegRangeByHwMode() = default;

  void insertSubRegRangeForMode(unsigned Mode, SubRegRange Info) {
    Map.try_emplace(Mode, Info);
  }
};

struct EncodingInfoByHwMode : public InfoByHwMode<const Record *> {
  EncodingInfoByHwMode(const Record *R, const CodeGenHwModes &CGH);
  EncodingInfoByHwMode() = default;
};

struct RegClassByHwMode : public InfoByHwMode<const CodeGenRegisterClass *> {
public:
  RegClassByHwMode(const Record *R, const CodeGenRegBank &RegBank);
  RegClassByHwMode(const Record *R, const CodeGenRegisterClass &RC)
      : InfoByHwMode(R) {
    Map.try_emplace(DefaultMode, &RC);
  }

  RegClassByHwMode() = default;

  /// Return true if \p SubRC is a subclass of this in every mode they share.
  /// Returns false if they have no modes in common.
  bool hasSubClass(const RegClassByHwMode &SubRC) const;
};

struct RegisterByHwMode : public InfoByHwMode<const CodeGenRegister *> {
  RegisterByHwMode(const Record *R, CodeGenRegBank &RegBank);
  RegisterByHwMode() = default;
  /// Resolve the register by calling <target>::RegByHwMode::get<name>(HwMode).
  void emitResolverCall(raw_ostream &OS, const Twine &HwMode) const;

private:
  StringRef Namespace;
};

} // namespace llvm

#endif // LLVM_UTILS_TABLEGEN_COMMON_INFOBYHWMODE_H
