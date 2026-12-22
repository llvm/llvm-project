; RUN: not llubi --verbose --entry-function=param_none < %s 2>&1 | FileCheck %s --check-prefix=PARAM-NONE
; RUN: not llubi --verbose --entry-function=param_read < %s 2>&1 | FileCheck %s --check-prefix=PARAM-READ
; RUN: llubi --verbose --entry-function=param_prov < %s 2>&1 | FileCheck %s --check-prefix=PARAM-PROV
; RUN: not llubi --verbose --entry-function=callsite_none_oracle_prov < %s 2>&1 | FileCheck %s --check-prefix=CALLSITE-NONE

target datalayout = "e-p:64:64:64"

@a = global [16 x i8] zeroinitializer, align 16

define internal i64 @oracle_ptrtoint_cnone(ptr captures(address) %q) memory(argmem: read) nounwind nosync willreturn "oracle-function" {
  %i = ptrtoint ptr %q to i64
  ret i64 %i
}

define void @param_none() {
; PARAM-NONE: Entering function: param_none
; PARAM-NONE-NEXT: Entering function: oracle_ptrtoint_cnone
; PARAM-NONE-NEXT:   ptr %q = ptr 0x10 [@a]
; PARAM-NONE-NEXT:   %i = ptrtoint ptr %q to i64 => i64 16
; PARAM-NONE-NEXT:   ret i64 %i
; PARAM-NONE-NEXT: Exiting function: oracle_ptrtoint_cnone
; PARAM-NONE-NEXT:   %r = call <16 x i8> (ptr, i1, ...) @llvm.speculative.load.v16i8.p0(ptr @a, i1 false, ptr @oracle_ptrtoint_cnone, ptr @a) => {{.*}}
; PARAM-NONE-NEXT:   %p = inttoptr i64 16 to ptr => ptr 0x10 [wildcard]
; PARAM-NONE-NEXT: Stacktrace:
; PARAM-NONE-NEXT: #0   %v = load i8, ptr %p, align 1 at @param_none <stdin>:{{[0-9]+}}
; PARAM-NONE-NEXT: Immediate UB detected: Invalid memory access via ptr 0x10 [wildcard]: missing ref capability.
; PARAM-NONE-NEXT: error: Execution of function 'param_none' failed.
  %r = call <16 x i8> (ptr, i1, ...) @llvm.speculative.load.v16i8.p0(ptr @a, i1 false, ptr @oracle_ptrtoint_cnone, ptr @a)
  %p = inttoptr i64 16 to ptr
  %v = load i8, ptr %p
  ret void
}

define internal i64 @oracle_ptrtoint_read(ptr captures(address, read_provenance) %q) memory(argmem: read) nounwind nosync willreturn "oracle-function" {
  %i = ptrtoint ptr %q to i64
  ret i64 %i
}

define void @param_read() {
; PARAM-READ: Entering function: param_read
; PARAM-READ-NEXT: Entering function: oracle_ptrtoint_read
; PARAM-READ-NEXT:   ptr %q = ptr 0x10 [@a]
; PARAM-READ-NEXT:   %i = ptrtoint ptr %q to i64 => i64 16
; PARAM-READ-NEXT:   ret i64 %i
; PARAM-READ-NEXT: Exiting function: oracle_ptrtoint_read
; PARAM-READ-NEXT:   %r = call <16 x i8> (ptr, i1, ...) @llvm.speculative.load.v16i8.p0(ptr @a, i1 false, ptr @oracle_ptrtoint_read, ptr @a) => {{.*}}
; PARAM-READ-NEXT:   %p = inttoptr i64 16 to ptr => ptr 0x10 [wildcard]
; PARAM-READ-NEXT:   %v = load i8, ptr %p, align 1 => i8 0
; PARAM-READ-NEXT: Stacktrace:
; PARAM-READ-NEXT: #0   store i8 1, ptr %p, align 1 at @param_read <stdin>:{{[0-9]+}}
; PARAM-READ-NEXT: Immediate UB detected: Invalid memory access via ptr 0x10 [wildcard]: missing mod capability.
; PARAM-READ-NEXT: error: Execution of function 'param_read' failed.
  %r = call <16 x i8> (ptr, i1, ...) @llvm.speculative.load.v16i8.p0(ptr @a, i1 false, ptr @oracle_ptrtoint_read, ptr @a)
  %p = inttoptr i64 16 to ptr
  %v = load i8, ptr %p
  store i8 1, ptr %p
  ret void
}

define internal i64 @oracle_ptrtoint_prov(ptr %q) memory(argmem: read) nounwind nosync willreturn "oracle-function" {
  %i = ptrtoint ptr %q to i64
  ret i64 %i
}

define void @param_prov() {
; PARAM-PROV: Entering function: param_prov
; PARAM-PROV-NEXT: Entering function: oracle_ptrtoint_prov
; PARAM-PROV-NEXT:   ptr %q = ptr 0x10 [@a]
; PARAM-PROV-NEXT:   %i = ptrtoint ptr %q to i64 => i64 16
; PARAM-PROV-NEXT:   ret i64 %i
; PARAM-PROV-NEXT: Exiting function: oracle_ptrtoint_prov
; PARAM-PROV-NEXT:   %r = call <16 x i8> (ptr, i1, ...) @llvm.speculative.load.v16i8.p0(ptr @a, i1 false, ptr @oracle_ptrtoint_prov, ptr @a) => {{.*}}
; PARAM-PROV-NEXT:   %p = inttoptr i64 16 to ptr => ptr 0x10 [wildcard]
; PARAM-PROV-NEXT:   %v = load i8, ptr %p, align 1 => i8 0
; PARAM-PROV-NEXT:   store i8 1, ptr %p, align 1
; PARAM-PROV-NEXT:   ret void
; PARAM-PROV-NEXT: Exiting function: param_prov
  %r = call <16 x i8> (ptr, i1, ...) @llvm.speculative.load.v16i8.p0(ptr @a, i1 false, ptr @oracle_ptrtoint_prov, ptr @a)
  %p = inttoptr i64 16 to ptr
  %v = load i8, ptr %p
  store i8 1, ptr %p
  ret void
}

; The call-site capture restriction must be intersected with the oracle
; parameter attributes.
define void @callsite_none_oracle_prov() {
; CALLSITE-NONE: Entering function: callsite_none_oracle_prov
; CALLSITE-NONE-NEXT: Entering function: oracle_ptrtoint_prov
; CALLSITE-NONE-NEXT:   ptr %q = ptr 0x10 [@a]
; CALLSITE-NONE-NEXT:   %i = ptrtoint ptr %q to i64 => i64 16
; CALLSITE-NONE-NEXT:   ret i64 %i
; CALLSITE-NONE-NEXT: Exiting function: oracle_ptrtoint_prov
; CALLSITE-NONE-NEXT:   %r = call <16 x i8> (ptr, i1, ...) @llvm.speculative.load.v16i8.p0(ptr @a, i1 false, ptr @oracle_ptrtoint_prov, ptr captures(address) @a) => {{.*}}
; CALLSITE-NONE-NEXT:   %p = inttoptr i64 16 to ptr => ptr 0x10 [wildcard]
; CALLSITE-NONE-NEXT: Stacktrace:
; CALLSITE-NONE-NEXT: #0   %v = load i8, ptr %p, align 1 at @callsite_none_oracle_prov <stdin>:{{[0-9]+}}
; CALLSITE-NONE-NEXT: Immediate UB detected: Invalid memory access via ptr 0x10 [wildcard]: missing ref capability.
; CALLSITE-NONE-NEXT: error: Execution of function 'callsite_none_oracle_prov' failed.
  %r = call <16 x i8> (ptr, i1, ...) @llvm.speculative.load.v16i8.p0(ptr @a, i1 false, ptr @oracle_ptrtoint_prov, ptr captures(address) @a)
  %p = inttoptr i64 16 to ptr
  %v = load i8, ptr %p
  ret void
}
