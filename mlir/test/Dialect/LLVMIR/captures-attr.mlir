// RUN: mlir-opt %s -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: llvm.func @captures(
// CHECK-SAME: !llvm.ptr {llvm.captures = #llvm.captures<none>}
// CHECK-SAME: !llvm.ptr {llvm.captures = #llvm.captures<address>}
// CHECK-SAME: !llvm.ptr {llvm.captures = #llvm.captures<address_is_null>}
// CHECK-SAME: !llvm.ptr {llvm.captures = #llvm.captures<read_provenance>}
// CHECK-SAME: !llvm.ptr {llvm.captures = #llvm.captures<provenance>}
// CHECK-SAME: !llvm.ptr {llvm.captures = #llvm.captures<address, provenance>}
// CHECK-SAME: !llvm.ptr {llvm.captures = #llvm.captures<address_is_null, read_provenance>}
// CHECK-SAME: !llvm.ptr {llvm.captures = #llvm.captures<address, provenance>}
// CHECK-SAME: !llvm.ptr {llvm.captures = #llvm.captures<ret: address, provenance>}
// CHECK-SAME: !llvm.ptr {llvm.captures = #llvm.captures<address_is_null, ret: address>}
// CHECK-SAME: !llvm.ptr {llvm.captures = #llvm.captures<address>}
llvm.func @captures(
    !llvm.ptr {llvm.captures = #llvm.captures<none>},
    !llvm.ptr {llvm.captures = #llvm.captures<address>},
    !llvm.ptr {llvm.captures = #llvm.captures<address_is_null>},
    !llvm.ptr {llvm.captures = #llvm.captures<read_provenance>},
    !llvm.ptr {llvm.captures = #llvm.captures<provenance>},
    !llvm.ptr {llvm.captures = #llvm.captures<provenance, address>},
    !llvm.ptr {llvm.captures = #llvm.captures<address_is_null, read_provenance>},
    !llvm.ptr {llvm.captures = #llvm.captures<address, read_provenance, provenance>},
    !llvm.ptr {llvm.captures = #llvm.captures<ret: address, provenance>},
    !llvm.ptr {llvm.captures = #llvm.captures<address_is_null, ret: address>},
    !llvm.ptr {llvm.captures = #llvm.captures<address, ret: address>}) -> !llvm.ptr

// CHECK: llvm.func @subset(!llvm.ptr {llvm.captures = #llvm.captures<address, ret: address_is_null>})
llvm.func @subset(!llvm.ptr {llvm.captures = #llvm.captures<address, ret: address_is_null>})

// -----

// The deprecated spelling is preserved until LLVM IR export.
// CHECK-LABEL: llvm.func @legacy(!llvm.ptr {llvm.nocapture, llvm.readonly})
llvm.func @legacy(!llvm.ptr {llvm.nocapture, llvm.readonly})
// CHECK-LABEL: llvm.func @caller(
// CHECK-SAME: !llvm.ptr {llvm.nocapture}
llvm.func @caller(%p: !llvm.ptr {llvm.nocapture}) {
  // CHECK: llvm.call @legacy({{.*}}) : (!llvm.ptr {llvm.nocapture}) -> ()
  llvm.call @legacy(%p) : (!llvm.ptr {llvm.nocapture}) -> ()
  llvm.return
}

// -----

// expected-error@below {{expected one of 'none', 'address', 'address_is_null', 'provenance' or 'read_provenance'}}
llvm.func @invalid_component(!llvm.ptr {llvm.captures = #llvm.captures<all>})

// -----

// expected-error@below {{cannot use 'none' with other component}}
llvm.func @invalid_none(!llvm.ptr {llvm.captures = #llvm.captures<address, none>})

// -----

// expected-error@below {{duplicate 'ret' location}}
llvm.func @invalid_ret(!llvm.ptr {llvm.captures = #llvm.captures<ret: address, ret: provenance>})

// -----

// expected-error@below {{return-only capture components require a pointer result}}
llvm.func @void_result(!llvm.ptr {llvm.captures = #llvm.captures<ret: address>})

// -----

// expected-error@below {{return-only capture components require a pointer result}}
llvm.func @integer_result(!llvm.ptr {llvm.captures = #llvm.captures<address_is_null, ret: address>}) -> i64

// -----

// expected-error@below {{llvm.captures and llvm.nocapture cannot be used on the same argument}}
llvm.func @conflict(!llvm.ptr {llvm.captures = #llvm.captures<address>, llvm.nocapture})

// -----

llvm.func @callee(!llvm.ptr)
llvm.func @caller(%p: !llvm.ptr) {
  // expected-error@below {{llvm.captures and llvm.nocapture cannot be used on the same argument}}
  llvm.call @callee(%p) : (!llvm.ptr {llvm.nocapture, llvm.captures = #llvm.captures<address>}) -> ()
  llvm.return
}

// -----

llvm.func @indirect(%fn: !llvm.ptr, %p: !llvm.ptr) {
  // expected-error@below {{return-only capture components require a pointer result}}
  llvm.call %fn(%p) : !llvm.ptr, (!llvm.ptr {llvm.captures = #llvm.captures<ret: provenance>}) -> ()
  llvm.return
}

// -----

llvm.func @personality(...) -> i32
llvm.func @callee(!llvm.ptr)
llvm.func @invoke(%p: !llvm.ptr) attributes {personality = @personality} {
  // expected-error@below {{llvm.captures and llvm.nocapture cannot be used on the same argument}}
  llvm.invoke @callee(%p) to ^done unwind ^unwind : (!llvm.ptr {llvm.captures = #llvm.captures<none>, llvm.nocapture}) -> ()
^unwind:
  %exc = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.return
^done:
  llvm.return
}

// -----

llvm.func @callee(!llvm.ptr)
llvm.func @invalid_captures(%p: !llvm.ptr) {
  // expected-error@below {{"llvm.captures" should be a captures attribute}}
  llvm.call @callee(%p) : (!llvm.ptr {llvm.captures}) -> ()
  llvm.return
}

// -----

llvm.func @callee(!llvm.ptr)
llvm.func @invalid_nocapture(%p: !llvm.ptr) {
  // expected-error@below {{"llvm.nocapture" should be a unit attribute}}
  llvm.call @callee(%p) : (!llvm.ptr {llvm.nocapture = i32}) -> ()
  llvm.return
}

// -----

llvm.func @conflicting_intrinsic_captures(%dst: !llvm.ptr, %src: !llvm.ptr, %len: i32) {
  // expected-error @below{{llvm.captures and llvm.nocapture cannot be used on the same argument}}
  "llvm.intr.memcpy"(%dst, %src, %len) <{arg_attrs = [{llvm.captures = #llvm.captures<address>, llvm.nocapture}, {}, {}], isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i32) -> ()
  llvm.return
}
