// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

typedef decltype(sizeof(0)) size_t;
namespace std { enum class align_val_t : size_t {}; }

struct X {
  virtual ~X();
  void operator delete(void *);
  int a;
};

// Sized global operator delete; the class-specific operator delete is ignored.
void global_delete_virtual(X *xp) { ::delete xp; }

// CIR: cir.func {{.*}} @_Z21global_delete_virtualP1X
// CIR:   %[[XP:.*]] = cir.load{{.*}} %{{.*}} : !cir.ptr<!cir.ptr<!rec_X>>, !cir.ptr<!rec_X>
// CIR:   cir.if %{{.*}} {
// CIR:     %[[VPTR_ADDR:.*]] = cir.vtable.get_vptr %[[XP]] : !cir.ptr<!rec_X> -> !cir.ptr<!cir.vptr>
// CIR:     %[[VPTR:.*]] = cir.load{{.*}} %[[VPTR_ADDR]] : !cir.ptr<!cir.vptr>, !cir.vptr
// CIR:     %[[OFF:.*]] = cir.vtable.get_offset inbounds %[[VPTR]][-2] : !cir.vptr -> !s64i
// CIR:     %[[BYTES:.*]] = cir.cast bitcast %[[XP]] : !cir.ptr<!rec_X> -> !cir.ptr<!u8i>
// CIR:     %[[COMPLETE:.*]] = cir.ptr_stride inbounds %[[BYTES]], %[[OFF]] : (!cir.ptr<!u8i>, !s64i) -> !cir.ptr<!u8i>
// CIR:     cir.cleanup.scope {
// CIR:       %[[VPTR2_ADDR:.*]] = cir.vtable.get_vptr %[[XP]] : !cir.ptr<!rec_X> -> !cir.ptr<!cir.vptr>
// CIR:       %[[VPTR2:.*]] = cir.load{{.*}} %[[VPTR2_ADDR]] : !cir.ptr<!cir.vptr>, !cir.vptr
// CIR:       %[[DTOR:.*]] = cir.vtable.get_virtual_fn %[[VPTR2]][0] : !cir.vptr -> !cir.ptr<!cir.func<(!cir.ptr<!rec_X>)>>
// CIR:       cir.call %[[DTOR]](%[[XP]]) nothrow : (!cir.ptr<!cir.func<(!cir.ptr<!rec_X>)>>, !cir.ptr<!rec_X> {llvm.align = 8 : i64, llvm.dead_on_return = 12 : i64, llvm.dereferenceable = 12 : i64, llvm.nonnull, llvm.noundef}) -> ()
// CIR:       cir.yield
// CIR:     } cleanup normal {
// CIR:       %[[DEL_ARG:.*]] = cir.cast bitcast %[[COMPLETE]] : !cir.ptr<!u8i> -> !cir.ptr<!void>
// CIR:       %[[SIZE:.*]] = cir.const #cir.int<16> : !u64i
// CIR:       cir.call @_ZdlPvm(%[[DEL_ARG]], %[[SIZE]]) nothrow {builtin} : (!cir.ptr<!void> {llvm.allocptr, llvm.noundef}, !u64i {llvm.noundef}) -> ()

// LLVM: define dso_local void @_Z21global_delete_virtualP1X(ptr noundef %{{.*}})
// LLVM:   %[[XP:.*]] = load ptr, ptr %{{.*}}
// LLVM:   %[[VPTR:.*]] = load ptr, ptr %[[XP]]
// LLVM:   %[[OFF_ADDR:.*]] = getelementptr inbounds i8, ptr %[[VPTR]], i64 -16
// LLVM:   %[[OFF:.*]] = load i64, ptr %[[OFF_ADDR]], align 8
// LLVM:   %[[COMPLETE:.*]] = getelementptr inbounds i8, ptr %[[XP]], i64 %[[OFF]]
// LLVM:   %[[VPTR2:.*]] = load ptr, ptr %[[XP]]
// LLVM:   %[[DTOR_ADDR:.*]] = getelementptr inbounds i8, ptr %[[VPTR2]], i64 0
// LLVM:   %[[DTOR:.*]] = load ptr, ptr %[[DTOR_ADDR]]
// LLVM:   call void %[[DTOR]](ptr noundef nonnull align 8 dead_on_return(12) dereferenceable(12) %[[XP]])
// LLVM:   call void @_ZdlPvm(ptr allocptr noundef %[[COMPLETE]], i64 noundef 16)

// Over-aligned class: the aligned, sized global operator delete is used.
struct alignas(32) Y {
  virtual ~Y();
  int a;
};

void global_delete_virtual_aligned(Y *yp) { ::delete yp; }

// CIR: cir.func {{.*}} @_Z29global_delete_virtual_alignedP1Y
// CIR:     %[[YOFF:.*]] = cir.vtable.get_offset inbounds %{{.*}}[-2] : !cir.vptr -> !s64i
// CIR:     %[[YCOMPLETE:.*]] = cir.ptr_stride inbounds %{{.*}}, %[[YOFF]] : (!cir.ptr<!u8i>, !s64i) -> !cir.ptr<!u8i>
// CIR:     cir.cleanup.scope {
// CIR:       cir.vtable.get_virtual_fn %{{.*}}[0] : !cir.vptr -> !cir.ptr<!cir.func<(!cir.ptr<!rec_Y>)>>
// CIR:     } cleanup normal {
// CIR:       %[[YARG:.*]] = cir.cast bitcast %[[YCOMPLETE]] : !cir.ptr<!u8i> -> !cir.ptr<!void>
// CIR:       %[[A_SIZE:.*]] = cir.const #cir.int<32> : !u64i
// CIR:       %[[A_ALIGN:.*]] = cir.const #cir.int<32> : !u64i
// CIR:       cir.call @_ZdlPvmSt11align_val_t(%[[YARG]], %[[A_SIZE]], %[[A_ALIGN]]) nothrow {builtin} : (!cir.ptr<!void> {llvm.allocptr, llvm.noundef}, !u64i {llvm.noundef}, !u64i {llvm.noundef}) -> ()

// LLVM: define dso_local void @_Z29global_delete_virtual_alignedP1Y(ptr noundef %{{.*}})
// LLVM:   %[[YP:.*]] = load ptr, ptr %{{.*}}
// LLVM:   %[[YVPTR:.*]] = load ptr, ptr %[[YP]], align 32
// LLVM:   %[[YOFF_ADDR:.*]] = getelementptr inbounds i8, ptr %[[YVPTR]], i64 -16
// LLVM:   %[[YOFF:.*]] = load i64, ptr %[[YOFF_ADDR]], align 8
// LLVM:   %[[YCOMPLETE:.*]] = getelementptr inbounds i8, ptr %[[YP]], i64 %[[YOFF]]
// LLVM:   call void %{{.*}}(ptr noundef nonnull align 32 dead_on_return(12) dereferenceable(12) %[[YP]])
// LLVM:   call void @_ZdlPvmSt11align_val_t(ptr allocptr noundef %[[YCOMPLETE]], i64 noundef 32, i64 noundef 32)

