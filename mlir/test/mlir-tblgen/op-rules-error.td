// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR1 %s 2>&1 | FileCheck --check-prefix=ERROR1 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR2 %s 2>&1 | FileCheck --check-prefix=ERROR2 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR3 %s 2>&1 | FileCheck --check-prefix=ERROR3 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR4 %s 2>&1 | FileCheck --check-prefix=ERROR4 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR5 %s 2>&1 | FileCheck --check-prefix=ERROR5 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR6 %s 2>&1 | FileCheck --check-prefix=ERROR6 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR7 %s 2>&1 | FileCheck --check-prefix=ERROR7 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR8 %s 2>&1 | FileCheck --check-prefix=ERROR8 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR9 %s 2>&1 | FileCheck --check-prefix=ERROR9 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR10 %s 2>&1 | FileCheck --check-prefix=ERROR10 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR11 %s 2>&1 | FileCheck --check-prefix=ERROR11 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR12 %s 2>&1 | FileCheck --check-prefix=ERROR12 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR13 %s 2>&1 | FileCheck --check-prefix=ERROR13 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR14 %s 2>&1 | FileCheck --check-prefix=ERROR14 %s
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR15 %s 2>&1 | FileCheck --check-prefix=ERROR15 %s

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/OpRules.td"

def Test_Dialect : Dialect {
  let name = "test";
  let cppNamespace = "foobar";
}

def ModeA : I32EnumAttrCase<"A", 0, "a">;
def ModeB : I32EnumAttrCase<"B", 1, "b">;
def Mode : I32EnumAttr<"Mode", "mode", [ModeA, ModeB]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::foobar";
}
def ModeAttr : EnumAttr<Test_Dialect, Mode, "mode">;

def ParamsAttr : AttrDef<Test_Dialect, "Params"> {
  let mnemonic = "params";
  let hasCustomAssemblyFormat = 1;
  let parameters = (ins "int":$width);
}

class RulesOp<list<OpRule> opRules> : Op<Test_Dialect, "rules"> {
  let arguments = (ins ModeAttr:$mode, UnitAttr:$flag, I32Attr:$width,
                       ParamsAttr:$params, AnyType:$input);
  let rules = opRules;
}

class Limit<code pred, string desc> : RuleLeaf<pred, desc> {
  let verifyMethodName = "verifyLimits";
  let verifyMethodArgs = (ins "int":$limit);
}

#ifdef ERROR1
// ERROR1: error: in rules of 'test.rules': unknown argument or result 'flags'
def UnknownName : RulesOp<[Require<IsSet<"flags">>]>;
#endif

#ifdef ERROR2
// ERROR2: error: in rules of 'test.rules': 'c' is not a case of 'Mode'
def UnknownCase : RulesOp<[Require<AttrOf<"mode", ["c"]>>]>;
#endif

#ifdef ERROR3
// ERROR3: error: in rules of 'test.rules': 'a' is not an integer
def NotAnInteger : RulesOp<[Require<AttrOf<"width", ["a"]>>]>;
#endif

#ifdef ERROR4
// ERROR4: error: in rules of 'test.rules': AttrOf expects an enum or integer attribute, property, or parameter, but got 'input'
def NotEnumOrInt : RulesOp<[Require<AttrOf<"input", ["a"]>>]>;
#endif

#ifdef ERROR5
// ERROR5: error: in rules of 'test.rules': IsSet expects a bool or optional argument, or a variadic operand or result, but got 'mode'
def NotSettable : RulesOp<[Require<IsSet<"mode">>]>;
#endif

#ifdef ERROR6
// ERROR6: error: in rules of 'test.rules': HasType expects a type attribute or a non-variadic operand or result, but got 'width'
def NotTyped : RulesOp<[Require<HasType<"width", [I32]>>]>;
#endif

#ifdef ERROR7
// ERROR7: error: in rules of 'test.rules': SizeInRange expects a variadic operand or result or an array attribute, but got 'input'
def NotSized : RulesOp<[Require<SizeInRange<"input", 1, 2>>]>;
#endif

#ifdef ERROR8
// ERROR8: error: in rules of 'test.rules': 'depth' is not a parameter of 'params'
def UnknownParam : RulesOp<[Require<AttrOf<"params.depth", ["1"]>>]>;
#endif

#ifdef ERROR9
// ERROR9: error: in rules of 'test.rules': 'width' is not an attribute defined with AttrDef
def NotAttrDef : RulesOp<[Require<AttrOf<"width.value", ["1"]>>]>;
#endif

#ifdef ERROR10
// ERROR10: error: in rules of 'test.rules': 'CPred' is not a rule condition (wrap C++ predicates in a RuleLeaf)
def BareCPred : RulesOp<[Require<CPred<"true">>]>;
#endif

#ifdef ERROR11
// ERROR11: error: in rules of 'test.rules': only And, Or, and Neg can combine rule conditions
def BadCombiner : RulesOp<[Require<Concat<"", IsSet<"flag">, "">>]>;
#endif

#ifdef ERROR12
// ERROR12: error: cannot substitute '$widht' while formatting rule leaf predicate: missing named binding
def UnknownPlaceholder : RulesOp<[Require<RuleLeaf<"$widht < 4",
                                                   "`width` is small">>]>;
#endif

#ifdef ERROR13
// ERROR13: error: in rules of 'test.rules': expected (ins "<C++ type>":$name, ...) as the verifyMethodArgs of 'verifyLimits'
def NonStringLeaf : Limit<"$width < $limit", "`width` is small"> {
  let verifyMethodArgs = (ins I32:$limit);
}
def NonStringArg : RulesOp<[Require<NonStringLeaf>]>;
#endif

#ifdef ERROR14
// ERROR14: error: in rules of 'test.rules': the leaves of 'verifyLimits' have different verifyMethodArgs
def OtherArgsLeaf : Limit<"$width < $max", "`width` is below the maximum"> {
  let verifyMethodArgs = (ins "int":$max);
}
def DifferentArgs : RulesOp<[
  Require<Limit<"$width < $limit", "`width` is small">>,
  Require<OtherArgsLeaf>,
]>;
#endif

#ifdef ERROR15
// ERROR15: error: in rules of 'test.rules': a rule cannot use the leaves of both 'verifyLimits' and 'verifyOther'
def OtherMethodLeaf : RuleLeaf<"$flag", "`flag` is set"> {
  let verifyMethodName = "verifyOther";
}
def TwoMethods : RulesOp<[
  Require<And<[Limit<"$width < $limit", "`width` is small">,
               OtherMethodLeaf]>>,
]>;
#endif
