; RUN: not llubi --verbose --entry-function=invalid_align_nonnull < %s 2>&1 | FileCheck %s --check-prefix=UB
; RUN: not llubi --verbose --entry-function=allocsize_without_allockind < %s 2>&1 | FileCheck %s --check-prefix=UNREC
; RUN: not llubi --verbose --entry-function=alloc_without_init_kind < %s 2>&1 | FileCheck %s --check-prefix=UNREC
; RUN: not llubi --verbose --entry-function=alloc_without_allocsize < %s 2>&1 | FileCheck %s --check-prefix=UNREC
; RUN: not llubi --verbose --entry-function=aligned_without_allocalign < %s 2>&1 | FileCheck %s --check-prefix=UNREC
; RUN: not llubi --verbose --entry-function=free_without_allocptr < %s 2>&1 | FileCheck %s --check-prefix=UNREC
; RUN: not llubi --verbose --entry-function=nobuiltin_direct_call < %s 2>&1 | FileCheck %s --check-prefix=UNREC

; UB: Immediate UB detected:
; UNREC: Unrecognized instruction:

declare noundef nonnull ptr @_ZnwmSt11align_val_t(i64 noundef, i64 allocalign noundef) nobuiltin allocsize(0)
declare ptr @only_allocsize(i64) allocsize(0)
declare ptr @no_init_kind(i64) allockind("alloc") allocsize(0)
declare ptr @no_allocsize(i64) allockind("alloc,uninitialized")
declare ptr @aligned_missing_param(i64, i64) allockind("alloc,uninitialized,aligned") allocsize(0)
declare void @free_missing_allocptr(ptr) allockind("free")
declare ptr @nobuiltin_alloc(i64) nobuiltin allockind("alloc,uninitialized") allocsize(0)

define i32 @invalid_align_nonnull() {
  %p = call noalias noundef nonnull ptr @_ZnwmSt11align_val_t(i64 noundef 8, i64 allocalign noundef 0) #0
  ret i32 0
}

define i32 @allocsize_without_allockind() {
  %p = call ptr @only_allocsize(i64 8)
  ret i32 0
}

define i32 @alloc_without_init_kind() {
  %p = call ptr @no_init_kind(i64 8)
  ret i32 0
}

define i32 @alloc_without_allocsize() {
  %p = call ptr @no_allocsize(i64 8)
  ret i32 0
}

define i32 @aligned_without_allocalign() {
  %p = call ptr @aligned_missing_param(i64 8, i64 16)
  ret i32 0
}

define i32 @free_without_allocptr() {
  call void @free_missing_allocptr(ptr null)
  ret i32 0
}

define i32 @nobuiltin_direct_call() {
  %p = call ptr @nobuiltin_alloc(i64 8)
  ret i32 0
}

attributes #0 = { builtin allockind("alloc,uninitialized,aligned") allocsize(0) "alloc-family"="_ZnwmSt11align_val_t" }
