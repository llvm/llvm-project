// RUN: mlir-opt %s -cse | FileCheck %s

// CHECK-LABEL: @swapped_and
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[AND:.*]] = llvm.and %[[A]], %[[B]] : i32
// CHECK-NEXT: llvm.add %[[AND]], %[[AND]] : i32
llvm.func @swapped_and(%a: i32, %b: i32) -> i32 {
  %0 = llvm.and %a, %b : i32
  %1 = llvm.and %b, %a : i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_or
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[OR:.*]] = llvm.or %[[A]], %[[B]] : i32
// CHECK-NEXT: llvm.add %[[OR]], %[[OR]] : i32
llvm.func @swapped_or(%a: i32, %b: i32) -> i32 {
  %0 = llvm.or %a, %b : i32
  %1 = llvm.or %b, %a : i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_xor
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[XOR:.*]] = llvm.xor %[[A]], %[[B]] : i32
// CHECK-NEXT: llvm.add %[[XOR]], %[[XOR]] : i32
llvm.func @swapped_xor(%a: i32, %b: i32) -> i32 {
  %0 = llvm.xor %a, %b : i32
  %1 = llvm.xor %b, %a : i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_fadd
// CHECK-SAME: %[[A:.*]]: f32, %[[B:.*]]: f32
// CHECK-NEXT: %[[ADD:.*]] = llvm.fadd %[[A]], %[[B]] : f32
// CHECK-NEXT: llvm.fadd %[[ADD]], %[[ADD]] : f32
llvm.func @swapped_fadd(%a: f32, %b: f32) -> f32 {
  %0 = llvm.fadd %a, %b : f32
  %1 = llvm.fadd %b, %a : f32
  %2 = llvm.fadd %0, %1 : f32
  llvm.return %2 : f32
}

// CHECK-LABEL: @swapped_fmul
// CHECK-SAME: %[[A:.*]]: f32, %[[B:.*]]: f32
// CHECK-NEXT: %[[MUL:.*]] = llvm.fmul %[[A]], %[[B]] : f32
// CHECK-NEXT: llvm.fadd %[[MUL]], %[[MUL]] : f32
llvm.func @swapped_fmul(%a: f32, %b: f32) -> f32 {
  %0 = llvm.fmul %a, %b : f32
  %1 = llvm.fmul %b, %a : f32
  %2 = llvm.fadd %0, %1 : f32
  llvm.return %2 : f32
}

// CHECK-LABEL: @swapped_smax
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.smax(%[[A]], %[[B]]) : (i32, i32) -> i32
// CHECK-NEXT: llvm.add %[[R]], %[[R]] : i32
llvm.func @swapped_smax(%a: i32, %b: i32) -> i32 {
  %0 = llvm.intr.smax(%a, %b) : (i32, i32) -> i32
  %1 = llvm.intr.smax(%b, %a) : (i32, i32) -> i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_smin
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.smin(%[[A]], %[[B]]) : (i32, i32) -> i32
// CHECK-NEXT: llvm.add %[[R]], %[[R]] : i32
llvm.func @swapped_smin(%a: i32, %b: i32) -> i32 {
  %0 = llvm.intr.smin(%a, %b) : (i32, i32) -> i32
  %1 = llvm.intr.smin(%b, %a) : (i32, i32) -> i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_umax
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.umax(%[[A]], %[[B]]) : (i32, i32) -> i32
// CHECK-NEXT: llvm.add %[[R]], %[[R]] : i32
llvm.func @swapped_umax(%a: i32, %b: i32) -> i32 {
  %0 = llvm.intr.umax(%a, %b) : (i32, i32) -> i32
  %1 = llvm.intr.umax(%b, %a) : (i32, i32) -> i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_umin
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.umin(%[[A]], %[[B]]) : (i32, i32) -> i32
// CHECK-NEXT: llvm.add %[[R]], %[[R]] : i32
llvm.func @swapped_umin(%a: i32, %b: i32) -> i32 {
  %0 = llvm.intr.umin(%a, %b) : (i32, i32) -> i32
  %1 = llvm.intr.umin(%b, %a) : (i32, i32) -> i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_sadd_sat
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.sadd.sat(%[[A]], %[[B]]) : (i32, i32) -> i32
// CHECK-NEXT: llvm.add %[[R]], %[[R]] : i32
llvm.func @swapped_sadd_sat(%a: i32, %b: i32) -> i32 {
  %0 = llvm.intr.sadd.sat(%a, %b) : (i32, i32) -> i32
  %1 = llvm.intr.sadd.sat(%b, %a) : (i32, i32) -> i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_uadd_sat
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.uadd.sat(%[[A]], %[[B]]) : (i32, i32) -> i32
// CHECK-NEXT: llvm.add %[[R]], %[[R]] : i32
llvm.func @swapped_uadd_sat(%a: i32, %b: i32) -> i32 {
  %0 = llvm.intr.uadd.sat(%a, %b) : (i32, i32) -> i32
  %1 = llvm.intr.uadd.sat(%b, %a) : (i32, i32) -> i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_smulh
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.smulh(%[[A]], %[[B]]) : (i32, i32) -> i32
// CHECK-NEXT: llvm.add %[[R]], %[[R]] : i32
llvm.func @swapped_smulh(%a: i32, %b: i32) -> i32 {
  %0 = llvm.intr.smulh(%a, %b) : (i32, i32) -> i32
  %1 = llvm.intr.smulh(%b, %a) : (i32, i32) -> i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_umulh
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.umulh(%[[A]], %[[B]]) : (i32, i32) -> i32
// CHECK-NEXT: llvm.add %[[R]], %[[R]] : i32
llvm.func @swapped_umulh(%a: i32, %b: i32) -> i32 {
  %0 = llvm.intr.umulh(%a, %b) : (i32, i32) -> i32
  %1 = llvm.intr.umulh(%b, %a) : (i32, i32) -> i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_sadd_with_overflow
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[R:.*]] = "llvm.intr.sadd.with.overflow"(%[[A]], %[[B]]) : (i32, i32) -> !llvm.struct<(i32, i1)>
// CHECK-NEXT: %[[V:.*]] = llvm.extractvalue %[[R]][0] : !llvm.struct<(i32, i1)>
// CHECK-NEXT: llvm.add %[[V]], %[[V]] : i32
llvm.func @swapped_sadd_with_overflow(%a: i32, %b: i32) -> i32 {
  %0 = "llvm.intr.sadd.with.overflow"(%a, %b) : (i32, i32) -> !llvm.struct<(i32, i1)>
  %1 = "llvm.intr.sadd.with.overflow"(%b, %a) : (i32, i32) -> !llvm.struct<(i32, i1)>
  %2 = llvm.extractvalue %0[0] : !llvm.struct<(i32, i1)>
  %3 = llvm.extractvalue %1[0] : !llvm.struct<(i32, i1)>
  %4 = llvm.add %2, %3 : i32
  llvm.return %4 : i32
}

// CHECK-LABEL: @swapped_uadd_with_overflow
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[R:.*]] = "llvm.intr.uadd.with.overflow"(%[[A]], %[[B]]) : (i32, i32) -> !llvm.struct<(i32, i1)>
// CHECK-NEXT: %[[V:.*]] = llvm.extractvalue %[[R]][0] : !llvm.struct<(i32, i1)>
// CHECK-NEXT: llvm.add %[[V]], %[[V]] : i32
llvm.func @swapped_uadd_with_overflow(%a: i32, %b: i32) -> i32 {
  %0 = "llvm.intr.uadd.with.overflow"(%a, %b) : (i32, i32) -> !llvm.struct<(i32, i1)>
  %1 = "llvm.intr.uadd.with.overflow"(%b, %a) : (i32, i32) -> !llvm.struct<(i32, i1)>
  %2 = llvm.extractvalue %0[0] : !llvm.struct<(i32, i1)>
  %3 = llvm.extractvalue %1[0] : !llvm.struct<(i32, i1)>
  %4 = llvm.add %2, %3 : i32
  llvm.return %4 : i32
}

// CHECK-LABEL: @swapped_smul_with_overflow
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[R:.*]] = "llvm.intr.smul.with.overflow"(%[[A]], %[[B]]) : (i32, i32) -> !llvm.struct<(i32, i1)>
// CHECK-NEXT: %[[V:.*]] = llvm.extractvalue %[[R]][0] : !llvm.struct<(i32, i1)>
// CHECK-NEXT: llvm.add %[[V]], %[[V]] : i32
llvm.func @swapped_smul_with_overflow(%a: i32, %b: i32) -> i32 {
  %0 = "llvm.intr.smul.with.overflow"(%a, %b) : (i32, i32) -> !llvm.struct<(i32, i1)>
  %1 = "llvm.intr.smul.with.overflow"(%b, %a) : (i32, i32) -> !llvm.struct<(i32, i1)>
  %2 = llvm.extractvalue %0[0] : !llvm.struct<(i32, i1)>
  %3 = llvm.extractvalue %1[0] : !llvm.struct<(i32, i1)>
  %4 = llvm.add %2, %3 : i32
  llvm.return %4 : i32
}

// CHECK-LABEL: @swapped_umul_with_overflow
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[R:.*]] = "llvm.intr.umul.with.overflow"(%[[A]], %[[B]]) : (i32, i32) -> !llvm.struct<(i32, i1)>
// CHECK-NEXT: %[[V:.*]] = llvm.extractvalue %[[R]][0] : !llvm.struct<(i32, i1)>
// CHECK-NEXT: llvm.add %[[V]], %[[V]] : i32
llvm.func @swapped_umul_with_overflow(%a: i32, %b: i32) -> i32 {
  %0 = "llvm.intr.umul.with.overflow"(%a, %b) : (i32, i32) -> !llvm.struct<(i32, i1)>
  %1 = "llvm.intr.umul.with.overflow"(%b, %a) : (i32, i32) -> !llvm.struct<(i32, i1)>
  %2 = llvm.extractvalue %0[0] : !llvm.struct<(i32, i1)>
  %3 = llvm.extractvalue %1[0] : !llvm.struct<(i32, i1)>
  %4 = llvm.add %2, %3 : i32
  llvm.return %4 : i32
}

// CHECK-LABEL: @swapped_maxnum
// CHECK-SAME: %[[A:.*]]: f32, %[[B:.*]]: f32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.maxnum(%[[A]], %[[B]]) : (f32, f32) -> f32
// CHECK-NEXT: llvm.fadd %[[R]], %[[R]] : f32
llvm.func @swapped_maxnum(%a: f32, %b: f32) -> f32 {
  %0 = llvm.intr.maxnum(%a, %b) : (f32, f32) -> f32
  %1 = llvm.intr.maxnum(%b, %a) : (f32, f32) -> f32
  %2 = llvm.fadd %0, %1 : f32
  llvm.return %2 : f32
}

// CHECK-LABEL: @swapped_minnum
// CHECK-SAME: %[[A:.*]]: f32, %[[B:.*]]: f32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.minnum(%[[A]], %[[B]]) : (f32, f32) -> f32
// CHECK-NEXT: llvm.fadd %[[R]], %[[R]] : f32
llvm.func @swapped_minnum(%a: f32, %b: f32) -> f32 {
  %0 = llvm.intr.minnum(%a, %b) : (f32, f32) -> f32
  %1 = llvm.intr.minnum(%b, %a) : (f32, f32) -> f32
  %2 = llvm.fadd %0, %1 : f32
  llvm.return %2 : f32
}

// CHECK-LABEL: @swapped_maximum
// CHECK-SAME: %[[A:.*]]: f32, %[[B:.*]]: f32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.maximum(%[[A]], %[[B]]) : (f32, f32) -> f32
// CHECK-NEXT: llvm.fadd %[[R]], %[[R]] : f32
llvm.func @swapped_maximum(%a: f32, %b: f32) -> f32 {
  %0 = llvm.intr.maximum(%a, %b) : (f32, f32) -> f32
  %1 = llvm.intr.maximum(%b, %a) : (f32, f32) -> f32
  %2 = llvm.fadd %0, %1 : f32
  llvm.return %2 : f32
}

// CHECK-LABEL: @swapped_minimum
// CHECK-SAME: %[[A:.*]]: f32, %[[B:.*]]: f32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.minimum(%[[A]], %[[B]]) : (f32, f32) -> f32
// CHECK-NEXT: llvm.fadd %[[R]], %[[R]] : f32
llvm.func @swapped_minimum(%a: f32, %b: f32) -> f32 {
  %0 = llvm.intr.minimum(%a, %b) : (f32, f32) -> f32
  %1 = llvm.intr.minimum(%b, %a) : (f32, f32) -> f32
  %2 = llvm.fadd %0, %1 : f32
  llvm.return %2 : f32
}

// CHECK-LABEL: @swapped_maximumnum
// CHECK-SAME: %[[A:.*]]: f32, %[[B:.*]]: f32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.maximumnum(%[[A]], %[[B]]) : (f32, f32) -> f32
// CHECK-NEXT: llvm.fadd %[[R]], %[[R]] : f32
llvm.func @swapped_maximumnum(%a: f32, %b: f32) -> f32 {
  %0 = llvm.intr.maximumnum(%a, %b) : (f32, f32) -> f32
  %1 = llvm.intr.maximumnum(%b, %a) : (f32, f32) -> f32
  %2 = llvm.fadd %0, %1 : f32
  llvm.return %2 : f32
}

// CHECK-LABEL: @swapped_minimumnum
// CHECK-SAME: %[[A:.*]]: f32, %[[B:.*]]: f32
// CHECK-NEXT: %[[R:.*]] = llvm.intr.minimumnum(%[[A]], %[[B]]) : (f32, f32) -> f32
// CHECK-NEXT: llvm.fadd %[[R]], %[[R]] : f32
llvm.func @swapped_minimumnum(%a: f32, %b: f32) -> f32 {
  %0 = llvm.intr.minimumnum(%a, %b) : (f32, f32) -> f32
  %1 = llvm.intr.minimumnum(%b, %a) : (f32, f32) -> f32
  %2 = llvm.fadd %0, %1 : f32
  llvm.return %2 : f32
}

llvm.func @__gxx_personality_v0(...) -> i32

// CHECK-LABEL: @eh_typeid_for_cse
// CHECK-SAME: %[[TYPEINFO:.*]]: !llvm.ptr
// CHECK-NEXT: %[[ID:.*]] = llvm.intr.eh.typeid.for %[[TYPEINFO]] : (!llvm.ptr) -> i32
// CHECK-NEXT: llvm.add %[[ID]], %[[ID]] : i32
llvm.func @eh_typeid_for_cse(%typeinfo: !llvm.ptr) -> i32
    attributes {personality = @__gxx_personality_v0} {
  %0 = llvm.intr.eh.typeid.for %typeinfo : (!llvm.ptr) -> i32
  %1 = llvm.intr.eh.typeid.for %typeinfo : (!llvm.ptr) -> i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}
