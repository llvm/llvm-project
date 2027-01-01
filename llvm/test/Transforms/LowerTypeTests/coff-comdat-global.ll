; REQUIRES: x86-registered-target
; RUN: opt -S -passes=lowertypetests %s | FileCheck %s

;; The pass changes a COMDAT only for COFF.
; RUN: opt -S -passes=lowertypetests -mtriple=x86_64-unknown-linux-gnu %s | FileCheck %s --check-prefix=ELF

;; The code generator must accept the module. Before the correction, llc
;; stopped with this message:
;;
;;   LLVM ERROR: Associative COMDAT symbol 'vt2' is not a key for its COMDAT.
; RUN: opt -passes=lowertypetests %s | llc -filetype=null

target datalayout = "e-p:64:64"
target triple = "x86_64-pc-windows-msvc"

;; To lower a type test, the pass moves each global variable that has the type
;; identifier of the test into a private combined global. An alias into the
;; combined global gets the name of the variable. The combined global is in no
;; COMDAT. For COFF, the key of a COMDAT is the global value that has the name
;; of the COMDAT. The key, or the object that the key is an alias of, must be a
;; member of the COMDAT. If this member moves, the pass must remove the COMDAT
;; from each member that stays.

;; $key4 and $other keep their keys. All the other COMDATs have no member in
;; the output.
; CHECK-NOT: = comdat
; CHECK: $key4 = comdat any
; CHECK-NOT: = comdat
; CHECK: $other = comdat any
; CHECK-NOT: = comdat

$vt1 = comdat any
$vt2 = comdat nodeduplicate
$"??_7B@@6B@" = comdat largest
$key4 = comdat any
$vt5 = comdat any
$vt6 = comdat any
$other = comdat any
$vt8 = comdat any

;; Case 1: the key moves. A private member stays.
; CHECK: @member1 = private global i8 1{{$}}
; ELF: @member1 = private global i8 1, comdat($vt1){{$}}
@vt1 = linkonce_odr constant [1 x ptr] [ptr @f], comdat, !type !0
@member1 = private global i8 1, comdat($vt1)

;; Case 2: the key has internal linkage and moves. Members with internal,
;; external and weak linkage stay. The function @func2 is also a member.
; CHECK-NEXT: @internal2 = internal global i8 2{{$}}
; CHECK-NEXT: @external2 = global i8 2{{$}}
; CHECK-NEXT: @weak2 = weak_odr global i8 2{{$}}
; ELF-NEXT: @internal2 = internal global i8 2, comdat($vt2){{$}}
; ELF-NEXT: @external2 = global i8 2, comdat($vt2){{$}}
; ELF-NEXT: @weak2 = weak_odr global i8 2, comdat($vt2){{$}}
@vt2 = internal constant [1 x ptr] [ptr @f], comdat, !type !1
@internal2 = internal global i8 2, comdat($vt2)
@external2 = global i8 2, comdat($vt2)
@weak2 = weak_odr global i8 2, comdat($vt2)

;; Case 3: the key is an alias of a private variable, and the variable moves.
;; The Microsoft ABI makes such a key for a virtual table that has RTTI data.
;; WholeProgramDevirt also makes such a key if it adds constant data to a
;; virtual table.
; CHECK-NEXT: @member3 = private global i8 3{{$}}
; ELF-NEXT: @member3 = private global i8 3, comdat($"??_7B@@6B@"){{$}}
@vt3 = private unnamed_addr constant { [2 x ptr] } { [2 x ptr] [ptr null, ptr @f] }, comdat($"??_7B@@6B@"), !type !2
@"??_7B@@6B@" = unnamed_addr alias ptr, getelementptr inbounds ({ [2 x ptr] }, ptr @vt3, i32 0, i32 0, i32 1)
@member3 = private global i8 3, comdat($"??_7B@@6B@")

;; Case 4: a member that is not the key moves. The COMDAT keeps its key. Thus
;; the pass must not change the COMDAT.
; CHECK-NEXT: @key4 = linkonce_odr global i8 4, comdat{{$}}
; CHECK-NEXT: @member4 = private global i8 4, comdat($key4){{$}}
; ELF-NEXT: @key4 = linkonce_odr global i8 4, comdat{{$}}
; ELF-NEXT: @member4 = private global i8 4, comdat($key4){{$}}
@key4 = linkonce_odr global i8 4, comdat
@vt4 = linkonce_odr constant [1 x ptr] [ptr @f], comdat($key4), !type !3
@member4 = private global i8 4, comdat($key4)

;; Case 5: the two members of the COMDAT move. No member stays.
@vt5 = linkonce_odr constant [1 x ptr] [ptr @f], comdat, !type !4
@vt5b = linkonce_odr constant [1 x ptr] [ptr @f], comdat($vt5), !type !4

;; Case 6: the key moves. No type test refers to the type identifier of the
;; member @vt6b. Thus @vt6b stays.
; CHECK-NEXT: @vt6b = linkonce_odr constant [1 x ptr] [ptr @f], !type !{{[0-9]+}}{{$}}
; ELF-NEXT: @vt6b = linkonce_odr constant [1 x ptr] [ptr @f], comdat($vt6), !type !{{[0-9]+}}{{$}}
@vt6 = linkonce_odr constant [1 x ptr] [ptr @f], comdat, !type !5
@vt6b = linkonce_odr constant [1 x ptr] [ptr @f], comdat($vt6), !type !6

;; Case 7: no member has type metadata. The pass must not change the COMDAT.
; CHECK-NEXT: @other = linkonce_odr global i8 7, comdat{{$}}
; CHECK-NEXT: @member7 = private global i8 7, comdat($other){{$}}
; ELF-NEXT: @other = linkonce_odr global i8 7, comdat{{$}}
; ELF-NEXT: @member7 = private global i8 7, comdat($other){{$}}
@other = linkonce_odr global i8 7, comdat
@member7 = private global i8 7, comdat($other)

;; Case 8: for COFF, AddressSanitizer puts the record of a variable into the
;; COMDAT of the variable. The record keeps its section, its initializer and
;; its metadata.
; CHECK-NEXT: @__asan_global_vt8 = private global { i64, i64, i64 } { i64 ptrtoint (ptr @vt8 to i64), i64 8, i64 32 }, section ".ASAN$GL", align 64, !associated ![[#ASSOC:]]{{$}}
; ELF-NEXT: @__asan_global_vt8 = private global {{.*}}, section ".ASAN$GL", comdat($vt8), align 64, !associated !{{[0-9]+}}{{$}}
@vt8 = linkonce_odr constant { [1 x ptr], [24 x i8] } { [1 x ptr] [ptr @f], [24 x i8] zeroinitializer }, comdat, align 32, !type !7
@__asan_global_vt8 = private global { i64, i64, i64 } { i64 ptrtoint (ptr @vt8 to i64), i64 8, i64 32 }, section ".ASAN$GL", comdat($vt8), align 64, !associated !8
@llvm.compiler.used = appending global [2 x ptr] [ptr @vt8, ptr @__asan_global_vt8], section "llvm.metadata"

;; The combined globals are in no COMDAT.
; CHECK: @[[#G1:]] = private constant { [1 x ptr] } { [1 x ptr] [ptr @f] }, align 8{{$}}
; CHECK: @[[#G2:]] = private constant { [1 x ptr] } { [1 x ptr] [ptr @f] }, align 8{{$}}
; CHECK: @[[#G3:]] = private constant { { [2 x ptr] } } { { [2 x ptr] } { [2 x ptr] [ptr null, ptr @f] } }, align 8{{$}}
; CHECK: @[[#G4:]] = private constant { [1 x ptr] } { [1 x ptr] [ptr @f] }, align 8{{$}}
; CHECK: @[[#G5:]] = private constant { [1 x ptr], [0 x i8], [1 x ptr] } { [1 x ptr] [ptr @f], [0 x i8] zeroinitializer, [1 x ptr] [ptr @f] }, align 8{{$}}
; CHECK: @[[#G6:]] = private constant { [1 x ptr] } { [1 x ptr] [ptr @f] }, align 8{{$}}
; CHECK: @[[#G8:]] = private constant { { [1 x ptr], [24 x i8] } } { { [1 x ptr], [24 x i8] } { [1 x ptr] [ptr @f], [24 x i8] zeroinitializer } }, align 32{{$}}

;; Each variable that moved is an alias that has the name and the linkage of
;; the variable. The key of case 3 stays an alias of @vt3.
; CHECK: @"??_7B@@6B@" = unnamed_addr alias ptr, getelementptr inbounds ({ [2 x ptr] }, ptr @vt3, i32 0, i32 0, i32 1){{$}}
; CHECK: @vt1 = linkonce_odr alias [1 x ptr], ptr @[[#G1]]{{$}}
; CHECK: @vt2 = internal alias [1 x ptr], ptr @[[#G2]]{{$}}
; CHECK: @vt3 = private alias { [2 x ptr] }, ptr @[[#G3]]{{$}}
; CHECK: @vt4 = linkonce_odr alias [1 x ptr], ptr @[[#G4]]{{$}}
; CHECK: @vt5 = linkonce_odr alias [1 x ptr], ptr @[[#G5]]{{$}}
; CHECK: @vt5b = linkonce_odr alias [1 x ptr], getelementptr inbounds (i8, ptr @[[#G5]], i64 8){{$}}
; CHECK: @vt6 = linkonce_odr alias [1 x ptr], ptr @[[#G6]]{{$}}
; CHECK: @vt8 = linkonce_odr alias { [1 x ptr], [24 x i8] }, ptr @[[#G8]]{{$}}

define void @f() {
  ret void
}

;; Case 2: the function @func2 is a member of the COMDAT of @vt2.
; CHECK: define linkonce_odr void @func2() {
; ELF: define linkonce_odr void @func2() comdat($vt2) {
define linkonce_odr void @func2() comdat($vt2) {
  ret void
}

define i1 @test(ptr %p) {
  %t1 = call i1 @llvm.type.test(ptr %p, metadata !"typeid1")
  %t2 = call i1 @llvm.type.test(ptr %p, metadata !"typeid2")
  %t3 = call i1 @llvm.type.test(ptr %p, metadata !"typeid3")
  %t4 = call i1 @llvm.type.test(ptr %p, metadata !"typeid4")
  %t5 = call i1 @llvm.type.test(ptr %p, metadata !"typeid5")
  %t6 = call i1 @llvm.type.test(ptr %p, metadata !"typeid6")
  %t8 = call i1 @llvm.type.test(ptr %p, metadata !"typeid8")
  %a = and i1 %t1, %t2
  %b = and i1 %t3, %t4
  %c = and i1 %t5, %t6
  %d = and i1 %a, %b
  %e = and i1 %c, %d
  %g = and i1 %e, %t8
  ret i1 %g
}

declare i1 @llvm.type.test(ptr, metadata)

;; Case 8: the !associated metadata of the record refers to the alias.
; CHECK: ![[#ASSOC]] = !{ptr @vt8}

!0 = !{i64 0, !"typeid1"}
!1 = !{i64 0, !"typeid2"}
!2 = !{i64 8, !"typeid3"}
!3 = !{i64 0, !"typeid4"}
!4 = !{i64 0, !"typeid5"}
!5 = !{i64 0, !"typeid6"}
!6 = !{i64 0, !"typeid7"}
!7 = !{i64 0, !"typeid8"}
!8 = !{ptr @vt8}
