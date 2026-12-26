// RUN: mlir-opt -split-input-file --mlgo-add-reflection-map="included-field-attrs=emitc.field_ref" -verify-diagnostics %s

emitc.class @foo_pointer_fields {
  // expected-error @below {{reflected field 'scalar_i64' has pointer type '!emitc.ptr<i64>', which has no inline storage for reflectionMap; model inputs must have static rank >= 1 (e.g. shape (1,) instead of ())}}
  emitc.field @fieldName0 : !emitc.ptr<i64> {emitc.field_ref = ["scalar_i64"]}
  emitc.field @fieldName1 : !emitc.array<1xf32> {emitc.field_ref = ["valid_f32"]}
  // expected-error @below {{reflected field 'scalar_f32' has pointer type '!emitc.ptr<f32>', which has no inline storage for reflectionMap; model inputs must have static rank >= 1 (e.g. shape (1,) instead of ())}}
  emitc.field @fieldName2 : !emitc.ptr<f32> {emitc.field_ref = ["scalar_f32"]}
  emitc.func @bar() {
    return
  }
}
