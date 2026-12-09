// RUN: %clang_cc1 -std=c++11 -triple x86_64-unknown-linux-gnu -Wno-unused-value -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -std=c++11 -triple x86_64-unknown-linux-gnu -Wno-unused-value -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -std=c++11 -triple x86_64-unknown-linux-gnu -Wno-unused-value -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=OGCG
// RUN: %clang_cc1 -std=c++11 -triple powerpc64le-linux-gnu -mabi=ieeelongdouble -fclangir -emit-llvm %s -o %t-ppc-ieee128-cir.ll
// RUN: FileCheck --input-file=%t-ppc-ieee128-cir.ll %s -check-prefix=PPC-IEEE128
// RUN: %clang_cc1 -std=c++11 -triple powerpc64le-linux-gnu -mabi=ieeelongdouble -emit-llvm %s -o %t-ppc-ieee128.ll
// RUN: FileCheck --input-file=%t-ppc-ieee128.ll %s -check-prefix=PPC-IEEE128
// RUN: %clang_cc1 -std=c++11 -triple powerpc64le-linux-gnu -fclangir -emit-llvm %s -o %t-ppc-cir.ll
// RUN: FileCheck --input-file=%t-ppc-cir.ll %s -check-prefix=PPC-DEFAULT
// RUN: %clang_cc1 -std=c++11 -triple powerpc64le-linux-gnu -emit-llvm %s -o %t-ppc.ll
// RUN: FileCheck --input-file=%t-ppc.ll %s -check-prefix=PPC-DEFAULT
// RUN: %clang_cc1 -std=c++11 -triple amdgcn-amd-amdhsa -fclangir -disable-llvm-passes -emit-llvm %s -o %t-amdgcn-cir.ll
// RUN: FileCheck --input-file=%t-amdgcn-cir.ll %s -check-prefix=AMDGPU
// RUN: %clang_cc1 -std=c++11 -triple amdgcn-amd-amdhsa -disable-llvm-passes -emit-llvm %s -o %t-amdgcn.ll
// RUN: FileCheck --input-file=%t-amdgcn.ll %s -check-prefix=AMDGPU
// RUN: %clang_cc1 -std=c++11 -triple spirv64-amd-amdhsa -fclangir -disable-llvm-passes -emit-llvm %s -o %t-spirv-amd-cir.ll
// RUN: FileCheck --input-file=%t-spirv-amd-cir.ll %s -check-prefix=AMDGPU
// RUN: %clang_cc1 -std=c++11 -triple spirv64-amd-amdhsa -disable-llvm-passes -emit-llvm %s -o %t-spirv-amd.ll
// RUN: FileCheck --input-file=%t-spirv-amd.ll %s -check-prefix=AMDGPU

// CIR: cir.global "private" constant cir_private dso_local unnamed_addr @".str" = #cir.const_array<"%s" : !cir.array<!s8i x 2>, trailing_zeros> : !cir.array<!s8i x 3> 
// CIR: cir.global "private" constant cir_private dso_local unnamed_addr @".str.1" = #cir.const_array<"%s %d\0A" : !cir.array<!s8i x 6>, trailing_zeros> : !cir.array<!s8i x 7>
// LLVM: @.str = private unnamed_addr constant [3 x i8] c"%s\00"
// LLVM: @.str.1 = private unnamed_addr constant [7 x i8] c"%s %d\0A\00"
// OGCG: @.str = private unnamed_addr constant [3 x i8] c"%s\00"
// OGCG: @.str.1 = private unnamed_addr constant [7 x i8] c"%s %d\0A\00"

void func(char const * const str, int i) {
  __builtin_printf(nullptr);
  __builtin_printf("%s", str);
  __builtin_printf("%s %d\n", str, i);
}

// CIR: cir.func{{.*}} @_Z4funcPKci(%[[arg0:.+]]: !cir.ptr<!s8i>{{.*}}, %[[arg1:.+]]: !s32i
// CIR:   %[[str_ptr:.+]] = cir.alloca "str" {{.*}} init const : !cir.ptr<!cir.ptr<!s8i>>
// CIR:   %[[i_ptr:.+]] = cir.alloca "i" {{.*}} init : !cir.ptr<!s32i>
// CIR:   cir.store %[[arg0]], %[[str_ptr]] : !cir.ptr<!s8i>, !cir.ptr<!cir.ptr<!s8i>>
// CIR:   cir.store %[[arg1]], %[[i_ptr]] : !s32i, !cir.ptr<!s32i>
// CIR:   %[[null_ptr:.+]] = cir.const #cir.ptr<null> : !cir.ptr<!s8i>
// CIR:   %[[printf_result1:.+]] = cir.call @printf(%[[null_ptr]]) nothrow : (!cir.ptr<!s8i> {llvm.noundef}) -> !s32i
// CIR:   %[[str_fmt_global:.+]] = cir.get_global @".str" : !cir.ptr<!cir.array<!s8i x 3>>
// CIR:   %[[str_fmt_ptr:.+]] = cir.cast array_to_ptrdecay %[[str_fmt_global]] : !cir.ptr<!cir.array<!s8i x 3>> -> !cir.ptr<!s8i>
// CIR:   %[[str_val:.+]] = cir.load{{.*}} %[[str_ptr]] : !cir.ptr<!cir.ptr<!s8i>>, !cir.ptr<!s8i>
// CIR:   %[[printf_result2:.+]] = cir.call @printf(%[[str_fmt_ptr]], %[[str_val]]) nothrow : (!cir.ptr<!s8i> {llvm.noundef}, !cir.ptr<!s8i> {llvm.noundef}) -> !s32i
// CIR:   %[[full_fmt_global:.+]] = cir.get_global @".str.1" : !cir.ptr<!cir.array<!s8i x 7>>
// CIR:   %[[full_fmt_ptr:.+]] = cir.cast array_to_ptrdecay %[[full_fmt_global]] : !cir.ptr<!cir.array<!s8i x 7>> -> !cir.ptr<!s8i>
// CIR:   %[[str_val2:.+]] = cir.load{{.*}} %[[str_ptr]] : !cir.ptr<!cir.ptr<!s8i>>, !cir.ptr<!s8i>
// CIR:   %[[i_val:.+]] = cir.load{{.*}} %[[i_ptr]] : !cir.ptr<!s32i>, !s32i
// CIR:   %[[printf_result3:.+]] = cir.call @printf(%[[full_fmt_ptr]], %[[str_val2]], %[[i_val]]) nothrow : (!cir.ptr<!s8i> {llvm.noundef}, !cir.ptr<!s8i> {llvm.noundef}, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.return

// CIR: cir.func{{.*}} @printf(!cir.ptr<!s8i> {{.*}}, ...) -> !s32i

// LLVM: define{{.*}} void @_Z4funcPKci(ptr noundef %[[arg0:.+]], i32 noundef %[[arg1:.+]])
// LLVM:   %[[str_ptr:.+]] = alloca ptr
// LLVM:   %[[i_ptr:.+]] = alloca i32
// LLVM:   store ptr %[[arg0]], ptr %[[str_ptr]]{{.*}}
// LLVM:   store i32 %[[arg1]], ptr %[[i_ptr]]{{.*}}
// LLVM:   %[[printf_result1:.+]] = call i32 (ptr, ...) @printf(ptr noundef null)
// LLVM:   %[[str_val:.+]] = load ptr, ptr %[[str_ptr]]{{.*}}
// LLVM:   %[[printf_result2:.+]] = call i32 (ptr, ...) @printf(ptr noundef @.str, ptr noundef %[[str_val]])
// LLVM:   %[[str_val2:.+]] = load ptr, ptr %[[str_ptr]]{{.*}}
// LLVM:   %[[i_val:.+]] = load i32, ptr %[[i_ptr]]{{.*}}
// LLVM:   %[[printf_result3:.+]] = call i32 (ptr, ...) @printf(ptr noundef @.str.1, ptr noundef %[[str_val2]], i32 noundef %[[i_val]])
// LLVM:   ret void

// OGCG: define{{.*}} void @_Z4funcPKci(ptr noundef %[[arg0:.+]], i32 noundef %[[arg1:.+]])
// OGCG:   %[[str_ptr:.+]] = alloca ptr
// OGCG:   %[[i_ptr:.+]] = alloca i32
// OGCG:   store ptr %[[arg0]], ptr %[[str_ptr]]{{.*}}
// OGCG:   store i32 %[[arg1]], ptr %[[i_ptr]]{{.*}}
// OGCG:   %[[printf_result1:.+]] = call i32 (ptr, ...) @printf(ptr noundef null)
// OGCG:   %[[str_val:.+]] = load ptr, ptr %[[str_ptr]]{{.*}}
// OGCG:   %[[printf_result2:.+]] = call i32 (ptr, ...) @printf(ptr noundef @.str, ptr noundef %[[str_val]])
// OGCG:   %[[str_val2:.+]] = load ptr, ptr %[[str_ptr]]{{.*}}
// OGCG:   %[[i_val:.+]] = load i32, ptr %[[i_ptr]]{{.*}}
// OGCG:   %[[printf_result3:.+]] = call i32 (ptr, ...) @printf(ptr noundef @.str.1, ptr noundef %[[str_val2]], i32 noundef %[[i_val]])
// OGCG:   ret void

// On PPC64 with IEEE 128-bit long double, the printf family of library
// builtins is redirected to the *ieee128 entry points. With the default
// (IBM double-double) long double the plain names are used.
char buf[20];

extern "C" void test_ppc_printf() { __builtin_printf("hi"); }
// PPC-IEEE128-LABEL: define {{.*}}void @test_ppc_printf(
// PPC-IEEE128:         call {{.*}}i32 (ptr, ...) @__printfieee128(
// PPC-DEFAULT-LABEL: define {{.*}}void @test_ppc_printf(
// PPC-DEFAULT:         call {{.*}}i32 (ptr, ...) @printf(

extern "C" void test_ppc_sprintf() { __builtin_sprintf(buf, "hi"); }
// PPC-IEEE128-LABEL: define {{.*}}void @test_ppc_sprintf(
// PPC-IEEE128:         call {{.*}}i32 (ptr, ptr, ...) @__sprintfieee128(
// PPC-DEFAULT-LABEL: define {{.*}}void @test_ppc_sprintf(
// PPC-DEFAULT:         call {{.*}}i32 (ptr, ptr, ...) @sprintf(

extern "C" void test_ppc_snprintf() { __builtin_snprintf(buf, 20, "hi"); }
// PPC-IEEE128-LABEL: define {{.*}}void @test_ppc_snprintf(
// PPC-IEEE128:         call {{.*}}i32 (ptr, i64, ptr, ...) @__snprintfieee128(
// PPC-DEFAULT-LABEL: define {{.*}}void @test_ppc_snprintf(
// PPC-DEFAULT:         call {{.*}}i32 (ptr, i64, ptr, ...) @snprintf(

// On AMDGPU only HIP uses the device printf runtime, other languages call printf.
extern "C" void test_amdgpu_printf() { __builtin_printf("hi"); }
// AMDGPU-LABEL: define {{.*}}void @test_amdgpu_printf(
// AMDGPU:         call {{.*}}i32 (ptr{{.*}}, ...) @printf(
