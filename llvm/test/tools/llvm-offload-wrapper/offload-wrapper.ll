; REQUIRES: x86-registered-target
; RUN: llvm-offload-wrapper --triple=x86_64-unknown-linux-gnu -kind=openmp %s -o %t.bc
; RUN: llvm-dis %t.bc -o - | FileCheck %s --check-prefix=OMP
; RUN: llc --filetype=obj %t.bc -o %t.o
; RUN: llvm-readelf --sections %t.o | FileCheck %s --check-prefix=OMP-SECTION

; OMP-SECTION: llvm_offload_entries PROGBITS {{.*}} AR

;      OMP: @__start_llvm_offload_entries = external hidden constant [0 x %struct.__tgt_offload_entry]
; OMP-NEXT: @__stop_llvm_offload_entries = external hidden constant [0 x %struct.__tgt_offload_entry]
; OMP-NEXT: @__dummy.llvm_offload_entries = internal constant [0 x %struct.__tgt_offload_entry] zeroinitializer, section "llvm_offload_entries", align 8
; OMP-NEXT: @llvm.used = appending global [1 x ptr] [ptr @__dummy.llvm_offload_entries], section "llvm.metadata"
; OMP-NEXT: @.llvm_offloading.device_image = internal unnamed_addr constant [[[SIZE:[0-9]+]] x i8] c"{{.*}}", section ".llvm.offloading", align 8
; OMP-NEXT: @.llvm_offloading.device_images = internal unnamed_addr constant [1 x %__tgt_device_image] [%__tgt_device_image { ptr @.llvm_offloading.device_image, ptr getelementptr (i8, ptr @.llvm_offloading.device_image, i64 [[SIZE]]), ptr @__start_llvm_offload_entries, ptr @__stop_llvm_offload_entries }]
; OMP-NEXT: @.llvm_offloading.descriptor = internal constant %__tgt_bin_desc { i32 1, ptr @.llvm_offloading.device_images, ptr @__start_llvm_offload_entries, ptr @__stop_llvm_offload_entries }
; OMP-NEXT: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 101, ptr @.llvm_offloading.descriptor_reg, ptr null }]

;      OMP: define internal void @.llvm_offloading.descriptor_reg() section ".text.startup" {
; OMP-NEXT: entry:
; OMP-NEXT:   call void @__tgt_register_lib(ptr @.llvm_offloading.descriptor)
; OMP-NEXT:   %0 = call i32 @atexit(ptr @.llvm_offloading.descriptor_unreg)
; OMP-NEXT:   ret void
; OMP-NEXT: }

;      OMP: define internal void @.llvm_offloading.descriptor_unreg() section ".text.startup" {
; OMP-NEXT: entry:
; OMP-NEXT:   call void @__tgt_unregister_lib(ptr @.llvm_offloading.descriptor)
; OMP-NEXT:   ret void
; OMP-NEXT: }

; RUN: llvm-offload-wrapper --triple=x86_64-unknown-linux-gnu -kind=hip %s -o %t.bc
; RUN: llvm-dis %t.bc -o - | FileCheck %s --check-prefix=HIP

;      HIP: @__start_llvm_offload_entries = external hidden constant [0 x %struct.__tgt_offload_entry]
; HIP-NEXT: @__stop_llvm_offload_entries = external hidden constant [0 x %struct.__tgt_offload_entry]
; HIP-NEXT: @__dummy.llvm_offload_entries = internal constant [0 x %struct.__tgt_offload_entry] zeroinitializer, section "llvm_offload_entries", align 8
; HIP-NEXT: @llvm.used = appending global [1 x ptr] [ptr @__dummy.llvm_offload_entries], section "llvm.metadata"
; HIP-NEXT: @.fatbin_image = internal constant {{.*}}, section ".hip_fatbin"
; HIP-NEXT: @.fatbin_wrapper = internal constant %fatbin_wrapper { i32 1212764230, i32 1, ptr @.fatbin_image, ptr null }, section ".hipFatBinSegment", no_sanitize_address, no_sanitize_hwaddress, align 8
; HIP-NEXT: @.hip.binary_handle = internal global ptr null
; HIP-NEXT: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 101, ptr @.hip.fatbin_reg, ptr null }]

;      HIP: define internal void @.hip.fatbin_reg() section ".text.startup" {
; HIP-NEXT: entry:
; HIP-NEXT:   %0 = call ptr @__hipRegisterFatBinary(ptr @.fatbin_wrapper)
; HIP-NEXT:   store ptr %0, ptr @.hip.binary_handle, align 8
; HIP-NEXT:   call void @.hip.globals_reg(ptr %0)
; HIP-NEXT:   %1 = call i32 @atexit(ptr @.hip.fatbin_unreg)
; HIP-NEXT:   ret void
; HIP-NEXT: }

;      HIP: define internal void @.hip.fatbin_unreg() section ".text.startup" {
; HIP-NEXT: entry:
; HIP-NEXT:   %0 = load ptr, ptr @.hip.binary_handle, align 8
; HIP-NEXT:   call void @__hipUnregisterFatBinary(ptr %0)
; HIP-NEXT:   ret void
; HIP-NEXT: }

; RUN: llvm-offload-wrapper --triple=x86_64-pc-windows-msvc -kind=hip %s -o %t.coff.bc
; RUN: llvm-dis %t.coff.bc -o - | FileCheck %s --check-prefix=HIP-COFF

; HIP-COFF: @__start_llvm_offload_entries = weak_odr hidden constant [1 x %struct.__tgt_offload_entry] zeroinitializer, section "llvm_offload_entries$OA"
; HIP-COFF-NEXT: @__stop_llvm_offload_entries = weak_odr hidden constant [1 x %struct.__tgt_offload_entry] zeroinitializer, section "llvm_offload_entries$OZ"
; HIP-COFF: icmp ne ptr getelementptr inbounds ([1 x %struct.__tgt_offload_entry], ptr @__start_llvm_offload_entries, i32 0, i32 1), @__stop_llvm_offload_entries
; HIP-COFF: phi ptr [ getelementptr inbounds ([1 x %struct.__tgt_offload_entry], ptr @__start_llvm_offload_entries, i32 0, i32 1), %entry ]

; RUN: llvm-offload-wrapper --triple=x86_64-apple-macosx10.15.0 -kind=hip %s -o %t.bc
; RUN: llvm-dis %t.bc -o - | FileCheck %s --check-prefix=HIP-MACHO

;      HIP-MACHO: @"\01section$start$__LLVM$offload_entries" = external hidden constant [0 x %struct.__tgt_offload_entry]
; HIP-MACHO-NEXT: @"\01section$end$__LLVM$offload_entries" = external hidden constant [0 x %struct.__tgt_offload_entry]
; HIP-MACHO-NEXT: @"__dummy.__LLVM,offload_entries" = internal constant [0 x %struct.__tgt_offload_entry] zeroinitializer, section "__LLVM,offload_entries", align 8
; HIP-MACHO-NEXT: @llvm.used = appending global [1 x ptr] [ptr @"__dummy.__LLVM,offload_entries"], section "llvm.metadata"
; HIP-MACHO-NEXT: @.fatbin_image = internal constant {{.*}}, section "__HIP,__hip_fatbin"
; HIP-MACHO-NEXT: @.fatbin_wrapper = internal constant %fatbin_wrapper { i32 1212764230, i32 1, ptr @.fatbin_image, ptr null }, section "__HIP,__fatbin", no_sanitize_address, no_sanitize_hwaddress, align 8
; HIP-MACHO-NEXT: @.hip.binary_handle = internal global ptr null
; HIP-MACHO-NEXT: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 101, ptr @.hip.fatbin_reg, ptr null }]

;      HIP-MACHO: define internal void @.hip.fatbin_reg() section "__TEXT,__StaticInit" {
; HIP-MACHO-NEXT: entry:
; HIP-MACHO-NEXT:   %0 = call ptr @__hipRegisterFatBinary(ptr @.fatbin_wrapper)
; HIP-MACHO-NEXT:   store ptr %0, ptr @.hip.binary_handle, align 8
; HIP-MACHO-NEXT:   call void @.hip.globals_reg(ptr %0)
; HIP-MACHO-NEXT:   %1 = call i32 @atexit(ptr @.hip.fatbin_unreg)
; HIP-MACHO-NEXT:   ret void
; HIP-MACHO-NEXT: }

;      HIP-MACHO: define internal void @.hip.fatbin_unreg() section "__TEXT,__StaticInit" {
; HIP-MACHO-NEXT: entry:
; HIP-MACHO-NEXT:   %0 = load ptr, ptr @.hip.binary_handle, align 8
; HIP-MACHO-NEXT:   call void @__hipUnregisterFatBinary(ptr %0)
; HIP-MACHO-NEXT:   ret void
; HIP-MACHO-NEXT: }

; RUN: llvm-offload-wrapper --triple=x86_64-unknown-linux-gnu -kind=cuda %s -o %t.bc
; RUN: llvm-dis %t.bc -o - | FileCheck %s --check-prefix=CUDA

;      CUDA: @__start_llvm_offload_entries = external hidden constant [0 x %struct.__tgt_offload_entry]
; CUDA-NEXT: @__stop_llvm_offload_entries = external hidden constant [0 x %struct.__tgt_offload_entry]
; CUDA-NEXT: @__dummy.llvm_offload_entries = internal constant [0 x %struct.__tgt_offload_entry] zeroinitializer, section "llvm_offload_entries", align 8
; CUDA-NEXT: @llvm.used = appending global [1 x ptr] [ptr @__dummy.llvm_offload_entries], section "llvm.metadata"
; CUDA-NEXT: @.fatbin_image = internal constant {{.*}}, section ".nv_fatbin"
; CUDA-NEXT: @.fatbin_wrapper = internal constant %fatbin_wrapper { i32 1180844977, i32 1, ptr @.fatbin_image, ptr null }, section ".nvFatBinSegment", no_sanitize_address, no_sanitize_hwaddress, align 8
; CUDA-NEXT: @.cuda.binary_handle = internal global ptr null
; CUDA-NEXT: @__cuda_managed_rt_module_inited = internal global i8 0
; CUDA-NEXT: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 101, ptr @.cuda.fatbin_reg, ptr null }]

;      CUDA: define internal void @.cuda.fatbin_reg() section ".text.startup" {
; CUDA-NEXT: entry:
; CUDA-NEXT:   %0 = call ptr @__cudaRegisterFatBinary(ptr @.fatbin_wrapper)
; CUDA-NEXT:   store ptr %0, ptr @.cuda.binary_handle, align 8
; CUDA-NEXT:   call void @.cuda.globals_reg(ptr %0)
; CUDA-NEXT:   call void @__cudaRegisterFatBinaryEnd(ptr %0)
; CUDA-NEXT:   %1 = call i32 @atexit(ptr @.cuda.fatbin_unreg)
; CUDA-NEXT:   ret void
; CUDA-NEXT: }

;      CUDA: define internal void @.cuda.fatbin_unreg() section ".text.startup" {
; CUDA-NEXT: entry:
; CUDA-NEXT:   %0 = load ptr, ptr @.cuda.binary_handle, align 8
; CUDA-NEXT:   call void @__cudaUnregisterFatBinary(ptr %0)
; CUDA-NEXT:   ret void
; CUDA-NEXT: }

; The hidden slow path of clang's per-TU lazy managed runtime initializer.
;      CUDA: define hidden i8 @__cuda_init_managed_rt_module() #[[INIT_ATTR:[0-9]+]] {
; CUDA-NEXT: entry:
; CUDA-NEXT:   %0 = load atomic i8, ptr @__cuda_managed_rt_module_inited acquire, align 1
; CUDA-NEXT:   %1 = icmp ne i8 %0, 0
; CUDA-NEXT:   br i1 %1, label %exit, label %init

; CUDA:      init:
; CUDA-NEXT:   %2 = load ptr, ptr @.cuda.binary_handle, align 8
; CUDA-NEXT:   %3 = call i8 @__cudaInitModule(ptr %2)
; CUDA-NEXT:   store atomic i8 %3, ptr @__cuda_managed_rt_module_inited release, align 1
; CUDA-NEXT:   br label %exit

; CUDA:      exit:
; CUDA-NEXT:   %4 = phi i8 [ %0, %entry ], [ %3, %init ]
; CUDA-NEXT:   ret i8 %4
; CUDA-NEXT: }
; CUDA: attributes #[[INIT_ATTR]] = { nounwind }

; RUN: llvm-offload-wrapper --triple=x86_64-unknown-linux-gnu -kind=sycl %s -o %t.bc
; RUN: llvm-dis %t.bc -o - | FileCheck %s --check-prefix=SYCL

;      SYCL: @.sycl_offloading.binary = internal unnamed_addr constant [[[SIZE:[0-9]+]] x i8] c"{{.*}}", section ".llvm.offloading"
; SYCL-NEXT: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 101, ptr @sycl.descriptor_reg, ptr null }]

;      SYCL: define internal void @sycl.descriptor_reg() section ".text.startup" {
; SYCL-NEXT: entry:
; SYCL-NEXT:   call void @__sycl_register_lib(ptr @.sycl_offloading.binary, i64 [[SIZE]])
; SYCL-NEXT:   %0 = call i32 @atexit(ptr @sycl.descriptor_unreg)
; SYCL-NEXT:   ret void
; SYCL-NEXT: }

;      SYCL: define internal void @sycl.descriptor_unreg() section ".text.startup" {
; SYCL-NEXT: entry:
; SYCL-NEXT:   call void @__sycl_unregister_lib(ptr @.sycl_offloading.binary, i64 [[SIZE]])
; SYCL-NEXT:   ret void
; SYCL-NEXT: }

; RUN: llvm-offload-wrapper --triple=x86_64-unknown-linux-gnu -kind=openmp --relocatable %s -o %t.bc
; RUN: llvm-dis %t.bc -o - | FileCheck %s --check-prefix=OMP-RELOCATABLE

; OMP-RELOCATABLE: @.llvm_offloading.device_image = internal unnamed_addr constant [{{[0-9]+}} x i8] c"{{.*}}", section ".llvm.offloading.relocatable", align 8

; RUN: llvm-offload-wrapper --triple=x86_64-unknown-linux-gnu -kind=sycl --relocatable %s -o %t.bc
; RUN: llvm-dis %t.bc -o - | FileCheck %s --check-prefix=SYCL-RELOCATABLE

; SYCL-RELOCATABLE: @.sycl_offloading.binary = internal unnamed_addr constant [{{[0-9]+}} x i8] c"{{.*}}", section ".sycl_fatbin"

; RUN: llvm-offload-wrapper --triple=x86_64-unknown-linux-gnu -kind=openacc %s -o %t.bc
; RUN: llvm-dis %t.bc -o - | FileCheck %s --check-prefix=ACC

;      ACC: @.llvm_offloading.descriptor = internal constant %__tgt_bin_desc { i32 1, ptr @.llvm_offloading.device_images, ptr @__start_llvm_offload_entries, ptr @__stop_llvm_offload_entries }
;      ACC: define internal void @.llvm_offloading.descriptor_reg() section ".text.startup" {
; ACC-NEXT: entry:
; ACC-NEXT:   call void @__tgt_acc_register_lib(ptr @.llvm_offloading.descriptor)
; ACC-NEXT:   %0 = call i32 @atexit(ptr @.llvm_offloading.descriptor_unreg)
; ACC-NEXT:   ret void
; ACC-NEXT: }

;      ACC: define internal void @.llvm_offloading.descriptor_unreg() section ".text.startup" {
; ACC-NEXT: entry:
; ACC-NEXT:   call void @__tgt_acc_unregister_lib(ptr @.llvm_offloading.descriptor)
; ACC-NEXT:   ret void
; ACC-NEXT: }
