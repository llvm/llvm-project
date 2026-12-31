; The goal of this test case is to check that cases covered by pointers/PtrCast-in-OpSpecConstantOp.ll and
; pointers/PtrCast-null-in-OpSpecConstantOp.ll (that is OpSpecConstantOp with ptr-cast operation) correctly
; work also for function pointers.

; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv32-unknown-unknown %s -o - --spirv-ext=+SPV_INTEL_function_pointers | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32-unknown-unknown %s -o - -filetype=obj --spirv-ext=+SPV_INTEL_function_pointers | spirv-val %}

; CHECK-DAG: OpName %[[#FOO:]] "foo"
; CHECK-DAG: OpName %[[#BAR:]] "bar"
; CHECK-DAG: OpName %[[#BAZ:]] "baz"
; CHECK-DAG: OpName %[[#QUX:]] "qux"
; CHECK-DAG: %[[#CHAR:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#GENPTR:]] = OpTypePointer Generic %[[#CHAR]]
; CHECK-DAG: %[[#CODEPTR:]] = OpTypePointer CodeSectionINTEL %[[#CHAR]]
; CHECK-DAG: %[[#CWPTR:]] = OpTypePointer CrossWorkgroup %[[#CHAR]]
; CHECK-DAG: %[[#NULL:]] = OpConstantNull %[[#GENPTR]]
; CHECK-DAG: %[[#FOOPTR:]] = OpConstantFunctionPointerINTEL %[[#]] %[[#FOO]]
; CHECK-DAG: %[[#FOOCHAR:]] = OpSpecConstantOp %[[#CODEPTR]] Bitcast %[[#FOOPTR]]
; CHECK-DAG: %[[#FOOGEN:]] = OpSpecConstantOp %[[#GENPTR]] PtrCastToGeneric %[[#FOOCHAR]]
; CHECK-DAG: %[[#BARPTR:]] = OpConstantFunctionPointerINTEL %[[#]] %[[#BAR]]
; CHECK-DAG: %[[#BARCHAR:]] = OpSpecConstantOp %[[#CODEPTR]] Bitcast %[[#BARPTR]]
; CHECK-DAG: %[[#BARGEN:]] = OpSpecConstantOp %[[#GENPTR]] PtrCastToGeneric %[[#BARCHAR]]
; CHECK-DAG: %[[#]] = OpSpecConstantComposite %[[#]] %[[#NULL]] %[[#FOOGEN]] %[[#BARGEN]]
; CHECK-DAG: %[[#]] = OpSpecConstantComposite %[[#]] %[[#NULL]] %[[#BARGEN]] %[[#FOOGEN]]
; CHECK-DAG: %[[#BAZPTR:]] = OpConstantFunctionPointerINTEL %[[#]] %[[#BAZ]]
; CHECK-DAG: %[[#BAZCHAR:]] = OpSpecConstantOp %[[#CODEPTR]] Bitcast %[[#BAZPTR]]
; CHECK-DAG: %[[#BAZGEN:]] = OpSpecConstantOp %[[#GENPTR]] PtrCastToGeneric %[[#BAZCHAR]]
; CHECK-DAG: %[[#BAZCW:]] = OpSpecConstantOp %[[#CWPTR]] GenericCastToPtr %[[#BAZGEN]]
; CHECK-DAG: %[[#QUXPTR:]] = OpConstantFunctionPointerINTEL %[[#]] %[[#QUX]]
; CHECK-DAG: %[[#QUXCHAR:]] = OpSpecConstantOp %[[#CODEPTR]] Bitcast %[[#QUXPTR]]
; CHECK-DAG: %[[#]] = OpSpecConstantComposite %[[#]] %[[#BAZCW]] %[[#QUXCHAR]]
; CHECK-COUNT-2: OpBitcast

@G1 = addrspace(1) constant { [3 x ptr addrspace(4)] } { [3 x ptr addrspace(4)] [ptr addrspace(4) null, ptr addrspace(4) addrspacecast (ptr @foo to ptr addrspace(4)), ptr addrspace(4) addrspacecast (ptr @bar to ptr addrspace(4))] }
@G2 = addrspace(1) constant { [3 x ptr addrspace(4)] } { [3 x ptr addrspace(4)] [ptr addrspace(4) addrspacecast (ptr null to ptr addrspace(4)), ptr addrspace(4) addrspacecast (ptr @bar to ptr addrspace(4)), ptr addrspace(4) addrspacecast (ptr @foo to ptr addrspace(4))] }
@G3 = addrspace(1) constant { ptr addrspace(1), ptr addrspace(9) } { ptr addrspace(1) addrspacecast (ptr @baz to ptr addrspace(1)), ptr addrspace(9) addrspacecast (ptr @qux to ptr addrspace(9)) }

@G_r1_foo = global ptr addrspace(4) null
@G_r2_foo = global ptr addrspace(4) null
@G_r1_bar = global ptr addrspace(4) null

define void @foo(ptr addrspace(4) %p) {
entry:
  %r1 = addrspacecast ptr @foo to ptr addrspace(4)
  store ptr addrspace(4) %r1, ptr @G_r1_foo
  %r2 = addrspacecast ptr null to ptr addrspace(4)
  store ptr addrspace(4) %r2, ptr @G_r2_foo
  ret void
}

define void @bar(ptr addrspace(4) %p) {
entry:
  %r1 = addrspacecast ptr @bar to ptr addrspace(4)
  store ptr addrspace(4) %r1, ptr @G_r1_bar
  ret void
}

define void @baz(ptr addrspace(4) %p) {
  ret void
}

define void @qux(ptr addrspace(4) %p) {
  ret void
}
