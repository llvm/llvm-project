// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=OGCG
// RUN: %clang_cc1 -std=c++20 -triple amdgpu-amd-amdhsa -fclangir -emit-cir %s -o %t-amdgpu.cir
// RUN: FileCheck --input-file=%t-amdgpu.cir %s --check-prefix=AMDGPU-CIR
// RUN: %clang_cc1 -std=c++20 -triple amdgpu-amd-amdhsa -fclangir -emit-llvm %s -o %t-amdgpu-cir.ll
// RUN: FileCheck --input-file=%t-amdgpu-cir.ll %s --check-prefix=AMDGPU-LLVM
// RUN: %clang_cc1 -std=c++20 -triple amdgpu-amd-amdhsa -emit-llvm %s -o %t-amdgpu.ll
// RUN: FileCheck --input-file=%t-amdgpu.ll %s --check-prefix=AMDGPU-OGCG

template <class T> void consume(T);

void incomplete_array_temporary(long x) {
  consume((int[])(char)x);
}

// CIR-LABEL: cir.func {{.*}} @_Z26incomplete_array_temporaryl
// CIR:         %[[TMP:.*]] = cir.alloca "ref.tmp0" {{.*}} : !cir.ptr<!cir.array<!s32i x 1>>
// CIR:         %[[INCOMPLETE:.*]] = cir.cast bitcast %[[TMP]] : !cir.ptr<!cir.array<!s32i x 1>> -> !cir.ptr<!cir.array<!s32i x 0>>
// CIR-NEXT:    %[[DECAY:.*]] = cir.cast array_to_ptrdecay %[[INCOMPLETE]] : !cir.ptr<!cir.array<!s32i x 0>> -> !cir.ptr<!s32i>
// CIR-NEXT:    cir.call @{{.*}}(%[[DECAY]])

// LLVM-LABEL: define {{.*}} void @_Z26incomplete_array_temporaryl
// LLVM:         %[[TMP:.*]] = alloca [1 x i32], align 4
// LLVM:         store i32 {{.*}}, ptr {{.*}}, align 4
// LLVM-NEXT:    %[[DECAY:.*]] = getelementptr inbounds i8, ptr %[[TMP]], i64 0
// LLVM-NEXT:    call void @{{.*}}(ptr noundef %[[DECAY]])

// OGCG-LABEL: define {{.*}} void @_Z26incomplete_array_temporaryl
// OGCG:         %[[TMP:.*]] = alloca [1 x i32], align 4
// OGCG:         store i32 {{.*}}, ptr %[[TMP]], align 4
// OGCG-NEXT:    %[[DECAY:.*]] = getelementptr inbounds i8, ptr %[[TMP]], i64 0
// OGCG-NEXT:    call void @{{.*}}(ptr noundef %[[DECAY]])

void local_array() {
  int arr[4];
  consume(arr);
}

// CIR-LABEL: cir.func {{.*}} @_Z11local_arrayv
// CIR:         %[[ARR:.*]] = cir.alloca "arr" {{.*}} : !cir.ptr<!cir.array<!s32i x 4>>
// CIR-NEXT:    %[[DECAY:.*]] = cir.cast array_to_ptrdecay %[[ARR]] : !cir.ptr<!cir.array<!s32i x 4>> -> !cir.ptr<!s32i>
// CIR-NEXT:    cir.call @{{.*}}(%[[DECAY]])

// LLVM-LABEL: define {{.*}} void @_Z11local_arrayv
// LLVM:         %[[ARR:.*]] = alloca [4 x i32], align 16
// LLVM-NEXT:    %[[DECAY:.*]] = getelementptr inbounds i8, ptr %[[ARR]], i64 0
// LLVM-NEXT:    call void @{{.*}}(ptr noundef %[[DECAY]])

// OGCG-LABEL: define {{.*}} void @_Z11local_arrayv
// OGCG:         %[[ARR:.*]] = alloca [4 x i32], align 16
// OGCG-NEXT:    %[[DECAY:.*]] = getelementptr inbounds i8, ptr %[[ARR]], i64 0
// OGCG-NEXT:    call void @{{.*}}(ptr noundef %[[DECAY]])

void pointer_to_array(int (*p)[4]) {
  consume(*p);
}

// CIR-LABEL: cir.func {{.*}} @_Z16pointer_to_arrayPA4_i
// CIR:         %[[P:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!cir.array<!s32i x 4>>>, !cir.ptr<!cir.array<!s32i x 4>>
// CIR-NEXT:    %[[DECAY:.*]] = cir.cast array_to_ptrdecay %[[P]] : !cir.ptr<!cir.array<!s32i x 4>> -> !cir.ptr<!s32i>
// CIR-NEXT:    cir.call @{{.*}}(%[[DECAY]])

// LLVM-LABEL: define {{.*}} void @_Z16pointer_to_arrayPA4_i
// LLVM:         %[[P:.*]] = load ptr, ptr %{{.*}}, align 8
// LLVM-NEXT:    %[[DECAY:.*]] = getelementptr inbounds i8, ptr %[[P]], i64 0
// LLVM-NEXT:    call void @{{.*}}(ptr noundef %[[DECAY]])

// OGCG-LABEL: define {{.*}} void @_Z16pointer_to_arrayPA4_i
// OGCG:         %[[P:.*]] = load ptr, ptr %{{.*}}, align 8
// OGCG-NEXT:    %[[DECAY:.*]] = getelementptr inbounds i8, ptr %[[P]], i64 0
// OGCG-NEXT:    call void @{{.*}}(ptr noundef %[[DECAY]])

void addrspace_array(__attribute__((address_space(1))) int (*p)[4]) {
  consume(*p);
}

// AMDGPU-CIR-LABEL: cir.func {{.*}} @_Z15addrspace_arrayPA4_U3AS1i
// AMDGPU-CIR:         %[[P:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!cir.array<!s32i x 4>, target_address_space(1)>>, !cir.ptr<!cir.array<!s32i x 4>, target_address_space(1)>
// AMDGPU-CIR-NEXT:    %[[DECAY:.*]] = cir.cast array_to_ptrdecay %[[P]] : !cir.ptr<!cir.array<!s32i x 4>, target_address_space(1)> -> !cir.ptr<!s32i, target_address_space(1)>
// AMDGPU-CIR-NEXT:    cir.call @{{.*}}(%[[DECAY]])

// AMDGPU-LLVM-LABEL: define {{.*}} void @_Z15addrspace_arrayPA4_U3AS1i
// AMDGPU-LLVM:         %[[P:.*]] = load ptr addrspace(1), ptr %{{.*}}, align 8
// AMDGPU-LLVM-NEXT:    %[[DECAY:.*]] = getelementptr inbounds i8, ptr addrspace(1) %[[P]], i64 0
// AMDGPU-LLVM-NEXT:    call void @{{.*}}(ptr addrspace(1) noundef %[[DECAY]])

// AMDGPU-OGCG-LABEL: define {{.*}} void @_Z15addrspace_arrayPA4_U3AS1i
// AMDGPU-OGCG:         %[[P:.*]] = load ptr addrspace(1), ptr %{{.*}}, align 8
// AMDGPU-OGCG-NEXT:    %[[DECAY:.*]] = getelementptr inbounds i8, ptr addrspace(1) %[[P]], i64 0
// AMDGPU-OGCG-NEXT:    call void @{{.*}}(ptr addrspace(1) noundef %[[DECAY]])
