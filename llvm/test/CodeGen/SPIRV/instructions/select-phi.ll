; This test case checks how phi-nodes with different operand types select
; a result type. Majority of operands makes it i8* in this case.

; RUN: llc -O0 -mtriple=spirv32-unknown-unknown %s -o - | FileCheck %s
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s

; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32-unknown-unknown --spirv-translator-compatibility-mode %s -o - -filetype=obj | spirv-val %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32-unknown-unknown %s -o - -filetype=obj | spirv-val %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-translator-compatibility-mode %s -o - -filetype=obj | spirv-val %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: %[[#Char:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#Long:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#Array:]] = OpTypeArray %[[#Long]] %[[#]]
; CHECK-DAG: %[[#Struct:]] = OpTypeStruct %[[#Array]]
; CHECK-DAG: %[[#StructPtr:]] = OpTypePointer Function %[[#Struct]]
; CHECK-DAG: %[[#CharPtr:]] = OpTypePointer Function %[[#Char]]

; CHECK: %[[#Branch1:]] = OpLabel
; CHECK: %[[#Res1:]] = OpVariable %[[#StructPtr]] Function
; CHECK: %[[#Res1Casted:]] = OpBitcast %[[#CharPtr]] %[[#Res1]]
; CHECK: OpBranchConditional %[[#]] %[[#]] %[[#Branch2:]]
; CHECK: %[[#Res2:]] = OpInBoundsPtrAccessChain %[[#CharPtr]] %[[#]] %[[#]]
; CHECK: OpBranchConditional %[[#]] %[[#]] %[[#BranchSelect:]]
; CHECK: %[[#SelectRes:]] = OpSelect %[[#CharPtr]] %[[#]] %[[#]] %[[#]]
; CHECK: OpLabel
; CHECK: OpPhi %[[#CharPtr]] %[[#Res1Casted]] %[[#Branch1]] %[[#Res2]] %[[#Branch2]] %[[#SelectRes]] %[[#BranchSelect]]

%struct = type { %array }
%array = type { [1 x i64] }
%array3 = type { [3 x i32] }

define spir_kernel void @foo(ptr addrspace(1) noundef align 1 %arg1, ptr noundef byval(%struct) align 8 %arg2, i1 noundef zeroext %expected) {
entry:
  %agg = alloca %array3, align 8
  %r0 = load i64, ptr %arg2, align 8
  %add.ptr = getelementptr inbounds i8, ptr %agg, i64 12
  %r1 = load i32, ptr %agg, align 4
  %tobool0 = icmp slt i32 %r1, 0
  br i1 %tobool0, label %exit, label %sw1

sw1:                            ; preds = %entry
  %incdec1 = getelementptr inbounds i8, ptr %agg, i64 4
  %r2 = load i32, ptr %incdec1, align 4
  %tobool1 = icmp slt i32 %r2, 0
  br i1 %tobool1, label %exit, label %sw2

sw2:                            ; preds = %sw1
  %incdec2 = getelementptr inbounds i8, ptr %agg, i64 8
  %r3 = load i32, ptr %incdec2, align 4
  %tobool2 = icmp slt i32 %r3, 0
  %spec.select = select i1 %tobool2, ptr %incdec2, ptr %add.ptr
  br label %exit

exit: ; preds = %sw2, %sw1, %entry
  %retval.0 = phi ptr [ %agg, %entry ], [ %incdec1, %sw1 ], [ %spec.select, %sw2 ]
  %add.ptr.i = getelementptr inbounds i8, ptr addrspace(1) %arg1, i64 %r0
  %r4 = icmp eq ptr %retval.0, %add.ptr
  %cmp = xor i1 %r4, %expected
  %frombool6.i = zext i1 %cmp to i8
  store i8 %frombool6.i, ptr addrspace(1) %add.ptr.i, align 1
  %r5 = icmp eq ptr %add.ptr, %retval.0
  ret void
}

; A call result selected with a local address keeps its OpFunctionCall type.
; CHECK-LABEL: Begin function select_call_result
; CHECK: %[[SelVar:.*]] = OpVariable %[[#]]
; CHECK: %[[SelCall:.*]] = OpFunctionCall %[[#]]
; CHECK: %[[SelBCast1:.*]] = OpBitcast %[[SelPtr:.*]] %[[SelCall]]
; CHECK: %[[SelBCast2:.*]] = OpBitcast %[[SelPtr]] %[[SelCall]]
; CHECK: %[[SelCast:.*]] = OpPtrCastToGeneric %[[SelPtr]] %[[SelVar]]
; CHECK: %[[Sel:.*]] = OpSelect %[[SelPtr]] %[[#]] %[[SelCast]] %[[SelBCast1]]
; CHECK: OpPtrEqual %[[#]] %[[Sel]] %[[SelBCast2]]

declare spir_func ptr addrspace(4) @f()
define spir_func i1 @select_call_result(i1 %c) {
entry:
  %a = alloca ptr addrspace(4), align 8
  %x = call spir_func ptr addrspace(4) @f()
  %ac = addrspacecast ptr %a to ptr addrspace(4)
  %s = select i1 %c, ptr addrspace(4) %ac, ptr addrspace(4) %x
  %r = icmp eq ptr addrspace(4) %s, %x
  ret i1 %r
}
