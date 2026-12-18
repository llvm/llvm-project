//===- OpRule.cpp - Declarative op rules ----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Each rule is parsed into a condition tree and described in Markdown. The
// requirement of a rule is split into conjuncts that are checked and reported
// separately, and the diagnostics reuse the Markdown text with names quoted.
//
//===----------------------------------------------------------------------===//

#include "mlir/TableGen/OpRule.h"
#include "mlir/TableGen/AttrOrTypeDef.h"
#include "mlir/TableGen/CodeGenHelpers.h"
#include "mlir/TableGen/EnumInfo.h"
#include "mlir/TableGen/Format.h"
#include "mlir/TableGen/Operator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/Record.h"

using namespace mlir;
using namespace mlir::tblgen;
using llvm::Record;

namespace {
/// A built-in leaf reads "<subject> is <values>", a `RuleLeaf` its summary.
struct Leaf {
  std::string cond;
  std::string subject;
  SmallVector<std::string> values;
  std::string summary;
  std::string errorMessage;
  /// Streams the actual value into a diagnostic, e.g. `"'rnd' = " << ...`.
  std::string actual;
};

struct Cond {
  enum class Kind { Leaf, And, Or, Not };
  Kind kind;
  Leaf leaf;
  std::vector<Cond> children;
};

/// A named argument, result, region, or successor of the op.
struct Arg {
  const NamedAttribute *attr = nullptr;
  const NamedProperty *prop = nullptr;
  const NamedTypeConstraint *value = nullptr;
  std::string getter;
};
} // namespace

//===----------------------------------------------------------------------===//
// Descriptions and diagnostics
//===----------------------------------------------------------------------===//

/// Joins `items` as "a", "a and b", or "a, b, and c".
static std::string joinList(ArrayRef<std::string> items,
                            StringRef conjunction) {
  if (items.size() <= 2)
    return llvm::join(items, (" " + conjunction + " ").str());
  return llvm::join(items.drop_back(), ", ") + ", " + conjunction.str() + " " +
         items.back();
}

/// Returns whether `cond` joins its parts with "and" once `negated` is pushed
/// into it, or std::nullopt if it has a single part.
static std::optional<bool> joinsWithAnd(const Cond &cond, bool negated) {
  if (cond.kind == Cond::Kind::Not)
    return joinsWithAnd(cond.children[0], !negated);
  if (cond.kind == Cond::Kind::Leaf)
    return std::nullopt;
  if (cond.children.size() == 1)
    return joinsWithAnd(cond.children[0], negated);
  return (cond.kind == Cond::Kind::And) != negated;
}

/// Describes `cond` in Markdown with `negated` pushed down to the leaves.
/// Built-in leaves read "must be" instead of "is" if `modal` is set.
static std::string describe(const Cond &cond, bool modal,
                            bool negated = false) {
  if (cond.kind == Cond::Kind::Not)
    return describe(cond.children[0], modal, !negated);
  if (cond.kind == Cond::Kind::Leaf) {
    const Leaf &leaf = cond.leaf;
    if (!leaf.summary.empty())
      return negated ? "not (" + leaf.summary + ")" : leaf.summary;
    StringRef verb = modal ? (negated ? "must not be" : "must be")
                           : (negated ? "is not" : "is");
    return leaf.subject + " " + verb.str() + " " + joinList(leaf.values, "or");
  }
  std::optional<bool> isAnd = joinsWithAnd(cond, negated);
  SmallVector<std::string> parts;
  for (const Cond &child : cond.children) {
    std::string part = describe(child, modal, negated);
    std::optional<bool> childIsAnd = joinsWithAnd(child, negated);
    parts.push_back(childIsAnd && childIsAnd != isAnd ? "(" + part + ")"
                                                      : part);
  }
  return joinList(parts, isAnd.value_or(true) ? "and" : "or");
}

/// Returns whether `cond` uses a `RuleLeaf`.
static bool hasRuleLeaf(const Cond &cond) {
  if (cond.kind == Cond::Kind::Leaf)
    return !cond.leaf.summary.empty();
  return llvm::any_of(cond.children, hasRuleLeaf);
}

/// Returns the C++ condition of `cond`.
static std::string lower(const Cond &cond) {
  if (cond.kind == Cond::Kind::Leaf)
    return cond.leaf.cond;
  if (cond.kind == Cond::Kind::Not)
    return "!(" + lower(cond.children[0]) + ")";
  if (cond.children.size() == 1)
    return lower(cond.children[0]);
  SmallVector<std::string> parts = llvm::map_to_vector(cond.children, lower);
  return "(" +
         llvm::join(parts, cond.kind == Cond::Kind::And ? " && " : " || ") +
         ")";
}

/// Splits `cond` into the conjuncts that are checked separately.
static void collectConjuncts(const Cond &cond, std::vector<Cond> &conjuncts,
                             bool negated = false) {
  if (cond.kind == Cond::Kind::Not)
    return collectConjuncts(cond.children[0], conjuncts, !negated);
  if (!joinsWithAnd(cond, negated).value_or(false)) {
    conjuncts.push_back(negated ? Cond{Cond::Kind::Not, {}, {cond}} : cond);
    return;
  }
  for (const Cond &child : cond.children)
    collectConjuncts(child, conjuncts, negated);
}

/// Collects the actual values of the leaves that must hold in `cond`.
static void collectActuals(const Cond &cond,
                           SmallVectorImpl<std::string> &actuals,
                           bool negated = false) {
  if (cond.kind == Cond::Kind::Not)
    return collectActuals(cond.children[0], actuals, !negated);
  for (const Cond &child : cond.children)
    collectActuals(child, actuals, negated);
  StringRef actual = cond.leaf.actual;
  if (!negated && !actual.empty() && !llvm::is_contained(actuals, actual))
    actuals.push_back(actual.str());
}

//===----------------------------------------------------------------------===//
// Leaves
//===----------------------------------------------------------------------===//

/// Returns whether `attr` may be absent.
static bool isOptional(const Attribute &attr) {
  return attr.isOptional() && !attr.hasDefaultValue();
}

/// Returns the guard under which the value of an attribute exists, which is
/// empty if it always does, and the C++ value.
static std::pair<std::string, std::string> attrValue(const Arg &arg) {
  if (isOptional(arg.attr->attr))
    return {arg.getter + "Attr()", "(*" + arg.getter + "())"};
  return {"", arg.getter + "()"};
}

/// Returns `guard && (a || b || ...)` for `conds`.
static std::string anyOf(StringRef guard, ArrayRef<std::string> conds) {
  std::string cond =
      conds.size() == 1 ? conds[0] : "(" + llvm::join(conds, " || ") + ")";
  return guard.empty() ? cond : ("(" + guard + " && " + cond + ")").str();
}

/// Returns `name` in backticks, which diagnostics turn into quotes.
static std::string backticked(StringRef name) {
  return ("`" + name + "`").str();
}

/// Returns `"<label>" << <expr>`.
static std::string streamed(const Twine &label, const Twine &expr) {
  return "\"" + escapeString(label.str()) + "\" << " + expr.str();
}

static std::optional<EnumInfo> getEnumInfo(const Record &def) {
  if (def.isSubClassOf("EnumAttrInfo"))
    return EnumInfo(def);
  if (const llvm::RecordVal *field = def.getValue("enum"))
    if (const auto *init = dyn_cast<llvm::DefInit>(field->getValue()))
      if (init->getDef()->isSubClassOf("EnumInfo"))
        return EnumInfo(init->getDef());
  return std::nullopt;
}

/// Returns whether `type` is a C++ integer type.
static bool isIntegerCppType(StringRef type) {
  type = type.trim();
  type.consume_front("::");
  type.consume_front("std::");
  return llvm::is_contained({"int8_t", "int16_t", "int32_t", "int64_t",
                             "uint8_t", "uint16_t", "uint32_t", "uint64_t",
                             "int", "unsigned", "size_t"},
                            type);
}

/// Returns whether `arg` is a unit or bool attribute or property.
static bool isBool(const Arg &arg) {
  if (arg.attr) {
    StringRef storage = arg.attr->attr.getBaseAttr().getStorageType();
    return storage == "::mlir::UnitAttr" || storage == "::mlir::BoolAttr";
  }
  return arg.prop && arg.prop->prop.getInterfaceType().trim() == "bool";
}

//===----------------------------------------------------------------------===//
// RuleParser
//===----------------------------------------------------------------------===//

namespace {
class RuleParser {
public:
  explicit RuleParser(const Operator &op);

  /// Starts parsing `rule`, which errors point at.
  void beginRule(const Record *r) {
    rule = r;
    methodName = "";
  }
  [[noreturn]] void fail(const Twine &message) const;
  Cond parseCond(const Record *pred);
  /// Builds the diagnostic for a violated `conjunct` of the current rule,
  /// where `when` describes the condition of the rule.
  std::string diagnose(const Cond &conjunct, const std::string &when) const;
  /// The method that checks the current rule, or null for the op verifier.
  OpRuleMethod *getMethod();

  std::vector<OpRuleMethod> methods;
  llvm::SetVector<StringRef> cppIncludes;

private:
  const FmtContext &getContext(StringRef method) const {
    return method.empty() ? ctx : methodContexts.find(method)->second;
  }
  FmtOrigin getOrigin(const Record *def, StringRef purpose) const;
  std::string buildDiagnostic(StringRef message) const;
  const Arg &resolve(StringRef name) const;
  void declareMethod(const Record *leafDef);
  Leaf parseLeaf(const Record *def);
  Leaf parseRuleLeaf(const Record *def);
  Leaf parseAttrOf(const Record *def, StringRef name);
  Leaf parseIsSet(StringRef name, const Arg &arg) const;
  Leaf parseHasType(const Record *def, StringRef name, const Arg &arg);
  Leaf parseSizeInRange(const Record *def, StringRef name,
                        const Arg &arg) const;

  const Operator &op;
  FmtContext ctx;
  llvm::StringMap<Arg> args;
  llvm::StringMap<FmtContext> methodContexts;
  const Record *rule = nullptr;
  StringRef methodName;
};
} // namespace

RuleParser::RuleParser(const Operator &op) : op(op) {
  ctx.addSubst("_op", "(*this->getOperation())");
  auto add = [&](StringRef name) -> Arg & {
    Arg &arg = args[name];
    arg.getter = op.getGetterName(name);
    ctx.addSubst(name, arg.getter + "()");
    return arg;
  };
  for (const NamedAttribute &attr : op.getAttributes())
    add(attr.name).attr = &attr;
  for (const NamedProperty &prop : op.getProperties())
    add(prop.name).prop = &prop;
  for (const NamedTypeConstraint &operand : op.getOperands())
    if (!operand.name.empty())
      add(operand.name).value = &operand;
  for (const NamedTypeConstraint &result : op.getResults())
    if (!result.name.empty())
      add(result.name).value = &result;
  for (const NamedRegion &region : op.getRegions())
    if (!region.name.empty())
      add(region.name);
  for (const NamedSuccessor &successor : op.getSuccessors())
    if (!successor.name.empty())
      add(successor.name);
}

void RuleParser::fail(const Twine &message) const {
  llvm::PrintFatalError(rule->getLoc(), "in rules of '" +
                                            op.getOperationName() +
                                            "': " + message);
}

FmtOrigin RuleParser::getOrigin(const Record *def, StringRef purpose) const {
  return FmtOrigin::at(def->getLoc(), purpose)
      .withUse(op.getLoc(), "operation '" + op.getOperationName() + "'");
}

/// Builds `emitOpError(...)` for the Markdown `message`, where each `{{expr}}`
/// streams the C++ expression `expr`.
std::string RuleParser::buildDiagnostic(StringRef message) const {
  std::string diag;
  do {
    auto [text, rest] = message.split("{{");
    auto [expr, tail] = rest.split("}}");
    std::string str = text.str();
    llvm::replace(str, '`', '\'');
    str = "\"" + escapeString(str) + "\"";
    if (diag.empty())
      diag = "emitOpError(" + str + ")";
    else if (!text.empty())
      diag += " << " + str;
    if (!expr.trim().empty())
      diag += " << " + tgfmtOrFatal(getOrigin(rule, "rule message"),
                                    expr.trim(), getContext(methodName));
    message = tail;
  } while (!message.empty());
  return diag;
}

std::string RuleParser::diagnose(const Cond &conjunct,
                                 const std::string &when) const {
  StringRef message = rule->getValueAsString("message");
  if (!message.empty())
    return buildDiagnostic(message);
  if (conjunct.kind == Cond::Kind::Leaf && !conjunct.leaf.errorMessage.empty())
    return buildDiagnostic(conjunct.leaf.errorMessage + when);
  if (hasRuleLeaf(conjunct))
    return buildDiagnostic("failed to verify that " +
                           describe(conjunct, /*modal=*/false) + when);
  std::string text = describe(conjunct, /*modal=*/true) + when;
  SmallVector<std::string> actuals;
  collectActuals(conjunct, actuals);
  if (actuals.empty())
    return buildDiagnostic(text);
  return buildDiagnostic(text + ", but got ") + " << " +
         llvm::join(actuals, " << \", \" << ");
}

OpRuleMethod *RuleParser::getMethod() {
  auto it = llvm::find_if(
      methods, [&](const OpRuleMethod &m) { return m.name == methodName; });
  return it == methods.end() ? nullptr : &*it;
}

const Arg &RuleParser::resolve(StringRef name) const {
  auto it = args.find(name);
  if (it == args.end())
    fail("unknown argument or result '" + name + "'");
  return it->second;
}

void RuleParser::declareMethod(const Record *leafDef) {
  const llvm::DagInit *dag = leafDef->getValueAsDag("verifyMethodArgs");
  std::vector<std::pair<std::string, std::string>> params;
  for (unsigned i = 0, e = dag->getNumArgs(); i < e; ++i) {
    const auto *type = dyn_cast<llvm::StringInit>(dag->getArg(i));
    StringRef name = dag->getArgNameStr(i);
    if (!type || name.empty())
      fail("expected (ins \"<C++ type>\":$name, ...) as the verifyMethodArgs "
           "of '" +
           methodName + "'");
    params.emplace_back(type->getValue().trim().str(), name.str());
  }
  if (OpRuleMethod *method = getMethod()) {
    if (method->params != params)
      fail("the leaves of '" + methodName +
           "' have different verifyMethodArgs");
    return;
  }
  FmtContext &methodCtx = methodContexts[methodName] = ctx;
  for (const auto &[type, name] : params)
    methodCtx.addSubst(name, name);
  methods.push_back({methodName.str(), std::move(params), {}});
}

Cond RuleParser::parseCond(const Record *pred) {
  if (pred->isSubClassOf("RulePred"))
    return {Cond::Kind::Leaf, parseLeaf(pred), {}};
  if (!pred->isSubClassOf("CombinedPred"))
    fail("'" + pred->getType()->getAsString() +
         "' is not a rule condition (wrap C++ predicates in a RuleLeaf)");
  std::optional<Cond::Kind> kind =
      llvm::StringSwitch<std::optional<Cond::Kind>>(
          pred->getValueAsDef("kind")->getName())
          .Case("PredCombinerAnd", Cond::Kind::And)
          .Case("PredCombinerOr", Cond::Kind::Or)
          .Case("PredCombinerNot", Cond::Kind::Not)
          .Default(std::nullopt);
  if (!kind)
    fail("only And, Or, and Neg can combine rule conditions");
  Cond cond{*kind, {}, {}};
  for (const Record *child : pred->getValueAsListOfDefs("children"))
    cond.children.push_back(parseCond(child));
  return cond;
}

Leaf RuleParser::parseLeaf(const Record *def) {
  if (def->isSubClassOf("RuleLeaf"))
    return parseRuleLeaf(def);
  StringRef name = def->getValueAsString("argName");
  if (def->isSubClassOf("AttrOf"))
    return parseAttrOf(def, name);
  const Arg &arg = resolve(name);
  if (def->isSubClassOf("IsSet"))
    return parseIsSet(name, arg);
  if (def->isSubClassOf("HasType"))
    return parseHasType(def, name, arg);
  if (def->isSubClassOf("SizeInRange"))
    return parseSizeInRange(def, name, arg);
  fail("unknown rule leaf '" + def->getType()->getAsString() + "'");
}

Leaf RuleParser::parseRuleLeaf(const Record *def) {
  Leaf leaf;
  leaf.summary = def->getValueAsString("summary").trim().str();
  leaf.errorMessage = def->getValueAsString("errorMessage").trim().str();
  StringRef leafMethod = def->getValueAsString("verifyMethodName");
  if (!leafMethod.empty()) {
    if (!methodName.empty() && methodName != leafMethod)
      fail("a rule cannot use the leaves of both '" + methodName + "' and '" +
           leafMethod + "'");
    methodName = leafMethod;
    declareMethod(def);
  }
  leaf.cond = "(" +
              tgfmtOrFatal(getOrigin(def, "rule leaf predicate"),
                           def->getValueAsString("predicate").trim(),
                           getContext(leafMethod)) +
              ")";
  return leaf;
}

Leaf RuleParser::parseAttrOf(const Record *def, StringRef name) {
  StringRef argName, paramName;
  std::tie(argName, paramName) = name.split('.');
  const Arg &arg = resolve(argName);
  std::string guard, value;
  StringRef cppType;
  std::optional<EnumInfo> enumInfo;
  if (!paramName.empty()) {
    // A parameter of an AttrDef attribute, e.g. `shape.m`.
    if (!arg.attr ||
        !arg.attr->attr.getBaseAttr().getDef().isSubClassOf("AttrDef"))
      fail("'" + argName + "' is not an attribute defined with AttrDef");
    AttrDef attrDef(&arg.attr->attr.getBaseAttr().getDef());
    ArrayRef<AttrOrTypeParameter> params = attrDef.getParameters();
    const auto *param = llvm::find_if(
        params, [&](const auto &p) { return p.getName() == paramName; });
    if (param == params.end())
      fail("'" + paramName + "' is not a parameter of '" + argName + "'");
    value = arg.getter + "Attr()";
    if (isOptional(arg.attr->attr))
      guard = value;
    value += "." + param->getAccessorName() + "()";
    cppType = param->getCppType();
  } else if (arg.attr) {
    Attribute attr = arg.attr->attr.getBaseAttr();
    enumInfo = getEnumInfo(attr.getDef());
    std::tie(guard, value) = attrValue(arg);
    cppType = attr.getReturnType();
  } else if (arg.prop) {
    enumInfo = getEnumInfo(arg.prop->prop.getDef());
    value = arg.getter + "()";
    cppType = arg.prop->prop.getInterfaceType();
  }
  bool isAPInt = cppType.contains("APInt");
  if (!enumInfo && !isAPInt && !isIntegerCppType(cppType))
    fail("AttrOf expects an enum or integer attribute, property, or "
         "parameter, but got '" +
         name + "'");

  Leaf leaf;
  leaf.subject = backticked(name);
  SmallVector<std::string> conds;
  std::vector<EnumCase> cases;
  if (enumInfo)
    cases = enumInfo->getAllCases();
  for (StringRef allowed : def->getValueAsListOfStrings("allowedValues")) {
    if (enumInfo) {
      auto it = llvm::find_if(cases, [&](const EnumCase &c) {
        return c.getStr() == allowed || c.getSymbol() == allowed;
      });
      if (it == cases.end())
        fail("'" + allowed + "' is not a case of '" +
             enumInfo->getEnumClassName() + "'");
      leaf.values.push_back(it->getStr().str());
      conds.push_back(value + " == " + enumInfo->getQualifiedName() +
                      "::" + it->getSymbol().str());
      continue;
    }
    int64_t integer;
    if (allowed.trim().getAsInteger(10, integer))
      fail("'" + allowed + "' is not an integer");
    leaf.values.push_back(std::to_string(integer));
    conds.push_back("static_cast<int64_t>(" + value +
                    (isAPInt ? ".getSExtValue()" : "") +
                    ") == " + std::to_string(integer));
  }
  leaf.cond = anyOf(guard, conds);
  // An absent optional value has nothing to print.
  if (!guard.empty())
    return leaf;
  if (enumInfo)
    value = (enumInfo->getCppNamespace() +
             "::" + enumInfo->getSymbolToStringFnName() + "(" + value + ")")
                .str();
  else if (isAPInt)
    value += ".getSExtValue()";
  leaf.actual = streamed("'" + name + "' = ", value);
  return leaf;
}

Leaf RuleParser::parseIsSet(StringRef name, const Arg &arg) const {
  bool isFlag = isBool(arg);
  Leaf leaf;
  leaf.subject = backticked(name);
  leaf.values = {isFlag ? "set" : "present"};
  if (isFlag) {
    leaf.cond = arg.getter + "()";
    // An optional BoolAttr reads as std::optional<bool>.
    if (arg.attr && isOptional(arg.attr->attr) &&
        arg.attr->attr.getBaseAttr().getStorageType() == "::mlir::BoolAttr")
      leaf.cond =
          "(" + arg.getter + "Attr() && " + arg.getter + "Attr().getValue())";
  } else if (arg.attr && isOptional(arg.attr->attr)) {
    leaf.cond = "static_cast<bool>(" + arg.getter + "Attr())";
  } else if (arg.prop &&
             arg.prop->prop.getInterfaceType().contains("std::optional<")) {
    leaf.cond = arg.getter + "().has_value()";
  } else if (arg.value && arg.value->isOptional()) {
    leaf.cond = "static_cast<bool>(" + arg.getter + "())";
  } else if (arg.value && arg.value->isVariadic()) {
    leaf.cond = "!" + arg.getter + "().empty()";
  } else {
    fail("IsSet expects a bool or optional argument, or a variadic operand or "
         "result, but got '" +
         name + "'");
  }
  return leaf;
}

Leaf RuleParser::parseHasType(const Record *def, StringRef name,
                              const Arg &arg) {
  Leaf leaf;
  std::string guard, type, label;
  if (arg.attr && arg.attr->attr.getBaseAttr().isTypeAttr()) {
    std::tie(guard, type) = attrValue(arg);
    leaf.subject = backticked(name);
    label = "'" + name.str() + "' = ";
  } else if (arg.value && !arg.value->isVariadic()) {
    if (arg.value->isOptional())
      guard = arg.getter + "()";
    type = arg.getter + "().getType()";
    leaf.subject = "the type of " + backticked(name);
    label = "'" + name.str() + "' of type ";
  } else {
    fail("HasType expects a type attribute or a non-variadic operand or "
         "result, but got '" +
         name + "'");
  }
  SmallVector<std::string> conds;
  for (const Record *typeDef : def->getValueAsListOfDefs("allowedTypes")) {
    Constraint constraint(typeDef);
    FmtContext typeCtx;
    typeCtx.withSelf(type);
    conds.push_back(
        "(" +
        tgfmtOrFatal(getConstraintFmtOrigin(constraint, op, "type constraint"),
                     constraint.getConditionTemplate(), typeCtx) +
        ")");
    leaf.values.push_back(constraint.getSummary().str());
    cppIncludes.insert_range(constraint.getCppIncludes());
  }
  leaf.cond = anyOf(guard, conds);
  if (guard.empty())
    leaf.actual = streamed(label, type);
  return leaf;
}

Leaf RuleParser::parseSizeInRange(const Record *def, StringRef name,
                                  const Arg &arg) const {
  std::string size;
  if (arg.value && arg.value->isVariadic()) {
    size = arg.getter + "().size()";
  } else if (arg.attr &&
             arg.attr->attr.getBaseAttr().getStorageType().ends_with(
                 "ArrayAttr")) {
    std::string attr = arg.getter + "Attr()";
    size = isOptional(arg.attr->attr)
               ? "(" + attr + " ? " + attr + ".size() : 0)"
               : attr + ".size()";
  } else {
    fail("SizeInRange expects a variadic operand or result or an array "
         "attribute, but got '" +
         name + "'");
  }
  size = "static_cast<int64_t>(" + size + ")";
  std::string min = std::to_string(def->getValueAsInt("minSize"));
  std::string max = std::to_string(def->getValueAsInt("maxSize"));

  Leaf leaf;
  leaf.subject = "the size of " + backticked(name);
  if (min == max) {
    leaf.values = {min};
    leaf.cond = size + " == " + min;
  } else {
    leaf.values = {"between " + min + " and " + max};
    leaf.cond = "(" + size + " >= " + min + " && " + size + " <= " + max + ")";
  }
  leaf.actual = streamed("'" + name + "' with ", size + " << \" elements\"");
  return leaf;
}

//===----------------------------------------------------------------------===//
// OpRules
//===----------------------------------------------------------------------===//

OpRules::OpRules(const Operator &op) {
  if (!op.getDef().getValue("rules"))
    return;
  RuleParser parser(op);
  for (const Record *rule : op.getDef().getValueAsListOfDefs("rules")) {
    parser.beginRule(rule);
    std::optional<Cond> cond;
    if (rule->isSubClassOf("When"))
      cond = parser.parseCond(rule->getValueAsDef("condition"));
    else if (!rule->isSubClassOf("Require"))
      parser.fail("'" + rule->getType()->getAsString() + "' is not a rule");
    Cond req = parser.parseCond(rule->getValueAsDef("requirement"));

    std::string when = cond ? " when " + describe(*cond, /*modal=*/false) : "";
    std::string doc = describe(req, /*modal=*/!hasRuleLeaf(req)) + when + ".";
    doc[0] = llvm::toUpper(doc[0]);
    docs.push_back(std::move(doc));

    // A rule that uses a deferred leaf is checked by the method of that leaf.
    OpRuleMethod *method = parser.getMethod();
    std::vector<OpRuleCheck> &target = method ? method->checks : checks;
    std::vector<Cond> conjuncts;
    collectConjuncts(req, conjuncts);
    for (const Cond &conjunct : conjuncts) {
      std::string failCondition = conjunct.kind == Cond::Kind::Not
                                      ? lower(conjunct.children[0])
                                      : "!(" + lower(conjunct) + ")";
      if (cond)
        failCondition = lower(*cond) + " && " + failCondition;
      target.push_back(
          {std::move(failCondition), parser.diagnose(conjunct, when)});
    }
  }
  methods = std::move(parser.methods);
  llvm::append_range(cppIncludes, parser.cppIncludes);
}
