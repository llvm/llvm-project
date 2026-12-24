//===- offload-tblgen/RecordTypes.cpp - Offload record type wrappers -----===-//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <string>
#include <utility>

#include "llvm/Support/FormatVariadic.h"
#include "llvm/TableGen/Record.h"

namespace llvm {
namespace offload {
namespace tblgen {

class APIObject {
public:
  StringRef getName() const { return rec->getName(); }
  StringRef getDesc() const { return desc; }
  void setDesc(StringRef Desc) { desc = Desc.str(); }

protected:
  APIObject(const Record *rec)
      : rec(rec), desc(rec->getValueAsString("desc")) {}
  const Record *rec;

private:
  std::string desc;
};

class HandleRec : public APIObject {
public:
  explicit HandleRec(const Record *rec) : APIObject(rec) {};
};

class MacroRec : public APIObject {
public:
  explicit MacroRec(const Record *rec) : APIObject(rec) {
    auto Name = rec->getName();
    auto OpenBrace = Name.find_first_of("(");
    nameWithoutArgs = Name.substr(0, OpenBrace);
  }
  StringRef getName() const { return nameWithoutArgs; }
  StringRef getNameWithArgs() const { return rec->getName(); }

  std::optional<StringRef> getCondition() const {
    return rec->getValueAsOptionalString("condition");
  }
  StringRef getValue() const { return rec->getValueAsString("value"); }
  std::optional<StringRef> getAltValue() const {
    return rec->getValueAsOptionalString("alt_value");
  }

private:
  std::string nameWithoutArgs;
};

class TypedefRec : public APIObject {
public:
  explicit TypedefRec(const Record *rec) : APIObject(rec) {};

public:
  StringRef getValue() const { return rec->getValueAsString("value"); }
};

class EnumValueRec {
public:
  explicit EnumValueRec(const Record *rec)
      : rec(rec), desc(rec->getValueAsString("desc")) {}
  std::string getName() const { return rec->getValueAsString("name").upper(); }
  StringRef getDesc() const { return desc; }
  void setDesc(StringRef Desc) { desc = Desc.str(); }
  StringRef getTaggedType() const {
    return rec->getValueAsString("tagged_type");
  }

private:
  const Record *rec;
  std::string desc;
};

class EnumRec : public APIObject {
public:
  explicit EnumRec(const Record *rec) : APIObject(rec) {
    for (const auto *Val : rec->getValueAsListOfDefs("etors")) {
      vals.emplace_back(EnumValueRec{Val});
    }
  }
  std::vector<EnumValueRec> &getValues() { return vals; }
  const std::vector<EnumValueRec> &getValues() const { return vals; }

  std::string getEnumValNamePrefix() const {
    return StringRef(getName().str().substr(0, getName().str().length() - 2))
        .upper();
  }

  bool isTyped() const { return rec->getValueAsBit("is_typed"); }

  bool isBitField() const { return rec->getValueAsBit("is_bit_field"); }

  bool isNodiscard() const { return rec->getValueAsBit("nodiscard"); }

private:
  std::vector<EnumValueRec> vals;
};

class StructMemberRec {
public:
  explicit StructMemberRec(const Record *rec)
      : rec(rec), desc(rec->getValueAsString("desc")) {}
  StringRef getType() const { return rec->getValueAsString("type"); }
  StringRef getName() const { return rec->getValueAsString("name"); }
  StringRef getDesc() const { return desc; }
  void setDesc(StringRef Desc) { desc = Desc.str(); }
  bool isPointerType() const { return getType().ends_with('*'); }
  bool isHandleType() const { return getType().ends_with("_handle_t"); }

private:
  const Record *rec;
  std::string desc;
};

class StructRec : public APIObject {
public:
  explicit StructRec(const Record *rec) : APIObject(rec) {
    for (auto *Member : rec->getValueAsListOfDefs("all_members")) {
      members.emplace_back(StructMemberRec(Member));
    }
  }
  std::optional<StringRef> getBaseClass() const {
    return rec->getValueAsOptionalString("base_class");
  }
  std::vector<StructMemberRec> &getMembers() { return members; }
  const std::vector<StructMemberRec> &getMembers() const { return members; }

  bool isNodiscard() const { return rec->getValueAsBit("nodiscard"); }

private:
  std::vector<StructMemberRec> members;
};

class ParamRec {
public:
  explicit ParamRec(const Record *rec)
      : rec(rec), desc(rec->getValueAsString("desc")) {
    flags = rec->getValueAsBitsInit("flags");
    auto *Range = rec->getValueAsDef("range");
    auto RangeBegin = Range->getValueAsString("begin");
    auto RangeEnd = Range->getValueAsString("end");
    if (RangeBegin != "" && RangeEnd != "") {
      range = {RangeBegin, RangeEnd};
    } else {
      range = std::nullopt;
    }

    auto *TypeInfo = rec->getValueAsDef("type_info");
    auto TypeInfoEnum = TypeInfo->getValueAsString("enum");
    auto TypeInfoSize = TypeInfo->getValueAsString("size");
    if (TypeInfoEnum != "" && TypeInfoSize != "") {
      typeinfo = {TypeInfoEnum, TypeInfoSize};
    } else {
      typeinfo = std::nullopt;
    }
  }
  StringRef getName() const { return rec->getValueAsString("name"); }
  StringRef getType() const { return rec->getValueAsString("type"); }
  bool isPointerType() const { return getType().ends_with('*'); }
  bool isHandleType() const { return getType().ends_with("_handle_t"); }
  bool isFptrType() const { return getType().ends_with("_cb_t"); }
  StringRef getDesc() const { return desc; }
  void setDesc(StringRef Desc) { desc = Desc.str(); }
  bool getFlagBit(unsigned int Bit) const {
    if (auto *BitValue = dyn_cast<BitInit>(flags->getBit(Bit)))
      return BitValue->getValue();
    assert(false && "Parameter flags has no default or set value");
    return false;
  }
  bool isIn() const { return getFlagBit(0); }
  bool isOut() const { return getFlagBit(1); }
  bool isOpt() const { return getFlagBit(2); }

  const Record *getRec() const { return rec; }
  std::optional<std::pair<StringRef, StringRef>> getRange() const {
    return range;
  }

  std::optional<std::pair<StringRef, StringRef>> getTypeInfo() const {
    return typeinfo;
  }

  // Needed to check whether we're at the back of a vector of params
  bool operator!=(const ParamRec &p) const { return rec != p.getRec(); }

private:
  const Record *rec;
  std::string desc;
  const BitsInit *flags;
  std::optional<std::pair<StringRef, StringRef>> range;
  std::optional<std::pair<StringRef, StringRef>> typeinfo;
};

class ReturnRec {
public:
  ReturnRec(const Record *rec) : rec(rec) {}
  StringRef getValue() const { return rec->getValueAsString("value"); }
  // Strip the "OL_ERRC_" from the value, resulting in just "FOO" from
  // "OL_ERRC_FOO"
  StringRef getUnprefixedValue() const {
    constexpr const char *ERRC = "ERRC_";
    auto Start = getValue().find(ERRC) + strlen(ERRC);
    return getValue().substr(Start);
  }
  std::vector<StringRef> getConditions() const {
    return rec->getValueAsListOfStrings("conditions");
  }
  // A condition that is a single backticked C++ expression is a validation
  // check. Prose with several backticked spans is documentation only.
  static bool isValidationCondition(StringRef Condition) {
    return Condition.size() >= 2 && Condition.starts_with("`") &&
           Condition.ends_with("`") &&
           !Condition.drop_front().drop_back().contains('`');
  }

private:
  const Record *rec;
};

class FunctionRec : public APIObject {
public:
  FunctionRec(const Record *rec) : APIObject(rec) {
    for (auto &Ret : rec->getValueAsListOfDefs("all_returns"))
      rets.emplace_back(Ret);
    for (auto &Param : rec->getValueAsListOfDefs("params"))
      params.emplace_back(Param);
    for (StringRef Detail : rec->getValueAsListOfStrings("details"))
      details.push_back(Detail.str());
  }

  std::string getParamStructName() const {
    return llvm::formatv("{0}_params_t",
                         llvm::convertToSnakeFromCamelCase(getName()));
  }

  StringRef getClass() const { return rec->getValueAsString("api_class"); }
  const std::vector<ReturnRec> &getReturns() const { return rets; }
  std::vector<ParamRec> &getParams() { return params; }
  const std::vector<ParamRec> &getParams() const { return params; }
  std::vector<StringRef> getDetails() const {
    return {details.begin(), details.end()};
  }
  void setDetails(std::vector<std::string> Details) {
    details = std::move(Details);
  }
  std::vector<StringRef> getAnalogues() const {
    return rec->getValueAsListOfStrings("analogues");
  }
  bool isNodiscard() const { return rec->getValueAsBit("nodiscard"); }

private:
  std::vector<ReturnRec> rets;
  std::vector<ParamRec> params;
  std::vector<std::string> details;
};

class FptrTypedefRec : public APIObject {
public:
  explicit FptrTypedefRec(const Record *rec) : APIObject(rec) {
    for (auto &Param : rec->getValueAsListOfDefs("params"))
      params.emplace_back(Param);
  }
  StringRef getReturn() const { return rec->getValueAsString("return"); }
  std::vector<ParamRec> &getParams() { return params; }
  const std::vector<ParamRec> &getParams() const { return params; }

private:
  std::vector<ParamRec> params;
};

} // namespace tblgen
} // namespace offload
} // namespace llvm
