// RUN: %clang_cc1 -triple amdgpu-amd-amdhsa -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple amdgpu-amd-amdhsa -fclangir -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple amdgpu-amd-amdhsa -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=OGCG

// Test that address spaces are preserved through array-to-pointer decay
// and array element access on AMDGPU, where globals are in AS 1.

int globalArr[10] = {0};

// OGCG emits the wrappers after all other functions, so its checks come last.
// CIR emits them first, in reverse declaration order.

thread_local int globalTls;

// An explicit address space stays on the wrapper return type, as in classic
// CodeGen.
__attribute__((address_space(1))) thread_local int explicitTls;

// A language address space is lowered to the target one.
__attribute__((opencl_global)) thread_local int langTls;

// CIR-LABEL: cir.func{{.*}} @_ZTW7langTls() -> !cir.ptr<!s32i, target_address_space(1)>
// CIR:         %[[TLS:.*]] = cir.get_global thread_local @langTls : !cir.ptr<!s32i, target_address_space(1)>
// CIR-NEXT:    cir.return %[[TLS]] : !cir.ptr<!s32i, target_address_space(1)>

// CIR-LABEL: cir.func{{.*}} @_ZTW11explicitTls() -> !cir.ptr<!s32i, target_address_space(1)>
// CIR:         %[[TLS:.*]] = cir.get_global thread_local @explicitTls : !cir.ptr<!s32i, target_address_space(1)>
// CIR-NEXT:    cir.return %[[TLS]] : !cir.ptr<!s32i, target_address_space(1)>

// CIR-LABEL: cir.func{{.*}} @_ZTW9globalTls() -> !cir.ptr<!s32i>
// CIR:         %[[TLS:.*]] = cir.get_global thread_local @globalTls : !cir.ptr<!s32i, target_address_space(1)>
// CIR-NEXT:    %[[FLAT:.*]] = cir.cast address_space %[[TLS]] : !cir.ptr<!s32i, target_address_space(1)> -> !cir.ptr<!s32i>
// CIR-NEXT:    cir.return %[[FLAT]] : !cir.ptr<!s32i>

// LLVM-LABEL: define weak_odr hidden ptr addrspace(1) @_ZTW7langTls()
// LLVM:         %[[TLS:.*]] = call ptr addrspace(1) @llvm.threadlocal.address.p1(ptr addrspace(1) @langTls)
// LLVM-NEXT:    ret ptr addrspace(1) %[[TLS]]

// LLVM-LABEL: define weak_odr hidden ptr addrspace(1) @_ZTW11explicitTls()
// LLVM:         %[[TLS:.*]] = call ptr addrspace(1) @llvm.threadlocal.address.p1(ptr addrspace(1) @explicitTls)
// LLVM-NEXT:    ret ptr addrspace(1) %[[TLS]]

// LLVM-LABEL: define weak_odr hidden ptr @_ZTW9globalTls()
// LLVM:         %[[TLS:.*]] = call ptr addrspace(1) @llvm.threadlocal.address.p1(ptr addrspace(1) @globalTls)
// LLVM-NEXT:    %[[FLAT:.*]] = addrspacecast ptr addrspace(1) %[[TLS]] to ptr
// LLVM-NEXT:    ret ptr %[[FLAT]]

// A dynamic initializer stores through the flat address of the global, as in
// classic CodeGen.

int f();
int dyn = f();

// CIR:       cir.func {{.*}}@__cxx_global_var_init
// CIR:         %[[DYN:.*]] = cir.get_global @dyn : !cir.ptr<!s32i, target_address_space(1)>
// CIR-NEXT:    %[[FLAT:.*]] = cir.cast address_space %[[DYN]] : !cir.ptr<!s32i, target_address_space(1)> -> !cir.ptr<!s32i>
// CIR:         cir.store align(4) %{{.*}}, %[[FLAT]] : !s32i, !cir.ptr<!s32i>

// LLVM:        store i32 %{{.*}}, ptr addrspacecast (ptr addrspace(1) @dyn to ptr), align 4
// OGCG:        store i32 %{{.*}}, ptr addrspacecast (ptr addrspace(1) @dyn to ptr), align 4

void takes_ptr(int *p);

// The address of the global is cast to the declared (flat) address space
// before the array decays.

// CIR-LABEL: cir.func{{.*}} @_Z17pass_global_arrayv()
// CIR:         %[[ARR:.*]] = cir.get_global @globalArr : !cir.ptr<!cir.array<!s32i x 10>, target_address_space(1)>
// CIR-NEXT:    %[[FLAT:.*]] = cir.cast address_space %[[ARR]] : !cir.ptr<!cir.array<!s32i x 10>, target_address_space(1)> -> !cir.ptr<!cir.array<!s32i x 10>>
// CIR-NEXT:    %[[DECAY:.*]] = cir.cast array_to_ptrdecay %[[FLAT]] : !cir.ptr<!cir.array<!s32i x 10>> -> !cir.ptr<!s32i>
// CIR-NEXT:    cir.call @_Z9takes_ptrPi(%[[DECAY]])

// LLVM-LABEL: define{{.*}} void @_Z17pass_global_arrayv()
// LLVM:         call void @_Z9takes_ptrPi(ptr noundef addrspacecast (ptr addrspace(1) @globalArr to ptr))

// OGCG-LABEL: define{{.*}} void @_Z17pass_global_arrayv()
// OGCG:         call void @_Z9takes_ptrPi(ptr noundef addrspacecast (ptr addrspace(1) @globalArr to ptr))
void pass_global_array() {
  takes_ptr(globalArr);
}

// Indexing goes through the flat address, as in classic CodeGen.

// CIR-LABEL: cir.func{{.*}} @_Z18index_global_arrayi
// CIR:         %[[ARR:.*]] = cir.get_global @globalArr : !cir.ptr<!cir.array<!s32i x 10>, target_address_space(1)>
// CIR-NEXT:    %[[FLAT:.*]] = cir.cast address_space %[[ARR]] : !cir.ptr<!cir.array<!s32i x 10>, target_address_space(1)> -> !cir.ptr<!cir.array<!s32i x 10>>
// CIR:         %[[ELEM:.*]] = cir.get_element inbounds %[[FLAT]][%{{.*}} : !s64i] : !cir.ptr<!cir.array<!s32i x 10>> -> !cir.ptr<!s32i>
// CIR-NEXT:    %{{.*}} = cir.load align(4) %[[ELEM]] : !cir.ptr<!s32i>, !s32i

// LLVM-LABEL: define{{.*}} i32 @_Z18index_global_arrayi
// LLVM:         %[[GEP:.*]] = getelementptr inbounds [4 x i8], ptr addrspacecast (ptr addrspace(1) @globalArr to ptr), i64 %{{.*}}
// LLVM-NEXT:    %{{.*}} = load i32, ptr %[[GEP]], align 4

// OGCG-LABEL: define{{.*}} i32 @_Z18index_global_arrayi
// OGCG:         getelementptr inbounds [4 x i8], ptr addrspacecast (ptr addrspace(1) @globalArr to ptr)
// OGCG:         load i32, ptr %{{.*}}, align 4
int index_global_array(int i) {
  return globalArr[i];
}

// CIR-LABEL: cir.func{{.*}} @_Z16read_explicitTlsv()
// CIR:         %[[ADDR:.*]] = cir.call @_ZTW11explicitTls() : () -> !cir.ptr<!s32i, target_address_space(1)>
// CIR-NEXT:    %{{.*}} = cir.load align(4) %[[ADDR]] : !cir.ptr<!s32i, target_address_space(1)>, !s32i

// LLVM-LABEL: define{{.*}} i32 @_Z16read_explicitTlsv()
// LLVM:         %[[ADDR:.*]] = call ptr addrspace(1) @_ZTW11explicitTls()
// LLVM-NEXT:    %{{.*}} = load i32, ptr addrspace(1) %[[ADDR]], align 4

// OGCG-LABEL: define{{.*}} i32 @_Z16read_explicitTlsv()
// OGCG:         %[[ADDR:.*]] = call align 4 ptr addrspace(1) @llvm.threadlocal.address.p1(ptr addrspace(1) align 4 @explicitTls)
// OGCG-NEXT:    %{{.*}} = load i32, ptr addrspace(1) %[[ADDR]], align 4
int read_explicitTls() {
  return explicitTls;
}

// CIR-LABEL: cir.func{{.*}} @_Z12read_langTlsv()
// CIR:         %[[ADDR:.*]] = cir.call @_ZTW7langTls() : () -> !cir.ptr<!s32i, target_address_space(1)>
// CIR-NEXT:    %{{.*}} = cir.load align(4) %[[ADDR]] : !cir.ptr<!s32i, target_address_space(1)>, !s32i

// LLVM-LABEL: define{{.*}} i32 @_Z12read_langTlsv()
// LLVM:         %[[ADDR:.*]] = call ptr addrspace(1) @_ZTW7langTls()
// LLVM-NEXT:    %{{.*}} = load i32, ptr addrspace(1) %[[ADDR]], align 4

// OGCG-LABEL: define{{.*}} i32 @_Z12read_langTlsv()
// OGCG:         %[[ADDR:.*]] = call align 4 ptr addrspace(1) @llvm.threadlocal.address.p1(ptr addrspace(1) align 4 @langTls)
// OGCG-NEXT:    %{{.*}} = load i32, ptr addrspace(1) %[[ADDR]], align 4
int read_langTls() {
  return langTls;
}

// OGCG-LABEL: define weak_odr hidden noundef ptr @_ZTW9globalTls()
// OGCG:         %[[TLS:.*]] = call align 4 ptr addrspace(1) @llvm.threadlocal.address.p1(ptr addrspace(1) align 4 @globalTls)
// OGCG-NEXT:    %[[FLAT:.*]] = addrspacecast ptr addrspace(1) %[[TLS]] to ptr
// OGCG-NEXT:    ret ptr %[[FLAT]]

// OGCG-LABEL: define weak_odr hidden noundef ptr addrspace(1) @_ZTW11explicitTls()
// OGCG:         %[[TLS:.*]] = call align 4 ptr addrspace(1) @llvm.threadlocal.address.p1(ptr addrspace(1) align 4 @explicitTls)
// OGCG-NEXT:    ret ptr addrspace(1) %[[TLS]]

// OGCG-LABEL: define weak_odr hidden noundef ptr addrspace(1) @_ZTW7langTls()
// OGCG:         %[[TLS:.*]] = call align 4 ptr addrspace(1) @llvm.threadlocal.address.p1(ptr addrspace(1) align 4 @langTls)
// OGCG-NEXT:    ret ptr addrspace(1) %[[TLS]]
