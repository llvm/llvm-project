; RUN: opt -passes=sandbox-vectorizer -sbvec-passes="seed-collection(stores,loads)<bundle-vec(bottom-up),load-store-vec>" -sbvec-vec-reg-bits=1024 -disable-output -sb-print-after-all %s 2>&1 | FileCheck %s

define void @foo(ptr %ptr) {
  %ptr0 = getelementptr inbounds i32, ptr %ptr, i64 0
  %ptr1 = getelementptr inbounds i32, ptr %ptr, i64 1
  %ld0 = load i32, ptr %ptr0, align 4
  %ld1 = load i32, ptr %ptr1, align 4
  store i32 %ld0, ptr %ptr0, align 4
  store i32 %ld1, ptr %ptr1, align 4
  ret void
}

; CHECK: ; *** IR Dump After bundle-vec on Region !0 of foo ***
; CHECK-NEXT: void @foo(ptr %ptr) {
; CHECK-NEXT:   %ptr0 = getelementptr inbounds i32, ptr %ptr, i64 0
; CHECK-NEXT:   %VecL = load <2 x i32>, ptr %ptr0, align 4, !sandboxvec !0
; CHECK-NEXT:   store <2 x i32> %VecL, ptr %ptr0, align 4, !sandboxvec !0
; CHECK-NEXT:   ret void
; CHECK-NEXT: }

; CHECK: ; *** IR Dump After load-store-vec on Region !0 of foo ***
; CHECK-NEXT: void @foo(ptr %ptr) {
; CHECK-NEXT:   %ptr0 = getelementptr inbounds i32, ptr %ptr, i64 0
; CHECK-NEXT:   %VecL = load <2 x i32>, ptr %ptr0, align 4, !sandboxvec !0
; CHECK-NEXT:   store <2 x i32> %VecL, ptr %ptr0, align 4, !sandboxvec !0
; CHECK-NEXT:   ret void
; CHECK-NEXT: }

; CHECK: ; *** IR Dump After seed-collection on foo ***
; CHECK-NEXT: void @foo(ptr %ptr) {
; CHECK-NEXT:   %ptr0 = getelementptr inbounds i32, ptr %ptr, i64 0
; CHECK-NEXT:   %VecL = load <2 x i32>, ptr %ptr0, align 4, !sandboxvec !0
; CHECK-NEXT:   store <2 x i32> %VecL, ptr %ptr0, align 4, !sandboxvec !0
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
