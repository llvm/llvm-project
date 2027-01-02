// RUN: not mlir-tblgen -print-records -I %S/../../include %s 2>&1 | FileCheck %s

include "mlir/IR/OpBase.td"

def Test_Dialect : Dialect {
  let name = "test";
}

// CHECK: error: assertion failed: 'results' must have 'outs' directive
// CHECK: error: assertion failed: 'regions' must have 'region' directive
// CHECK: error: assertion failed: 'successors' must have 'successor' directive
def WrongDirectives : Op<Test_Dialect, "wrong_directives"> {
  let results = (ins);
  let regions = (successor);
  let successors = (region);
}

// CHECK: error: assertion failed: expected 'ins' in builders
def WrongBuilderDirective : TypeBuilder<(outs)>;

// CHECK: error: assertion failed: builder parameters must have a name
def UnnamedBuilderParameter : AttrBuilder<(ins "int":$x, "int")>;

// CHECK: error: assertion failed: all parameters must have a name
def UnnamedParameter : TypeDef<Test_Dialect, "UnnamedParameter"> {
  let typeName = "test.unnamed";
  let parameters = (ins "int", "int":$y);
}

// CHECK: error: assertion failed: discardable attributes must be named
def UnnamedDiscardableAttr : Dialect {
  let name = "unnamed";
  let discardableAttrs = (ins "IntegerAttr");
}
