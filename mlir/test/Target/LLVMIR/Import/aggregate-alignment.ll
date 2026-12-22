; RUN: mlir-translate -import-llvm %s -o %t
; RUN: FileCheck %s --check-prefix=IMPORT < %t
; RUN: mlir-translate -mlir-to-llvmir %t | FileCheck %s --check-prefix=EXPORT

; IMPORT: !llvm.struct<()> = dense<[64, 128]> : vector<2xi64>
; EXPORT: target datalayout = "{{[^"]*}}a:64:128

target datalayout = "e-i32:32-a:64:128"

; The field offset is 24 bytes, but the aggregate ABI alignment rounds the
; allocation size up to 32 bytes.
; EXPORT-LABEL: define i64 @stride()
; EXPORT: ret i64 32
define i64 @stride() {
  ret i64 ptrtoint (ptr getelementptr ({ [3 x { i8, i32 }], i8 }, ptr null, i64 1) to i64)
}

; EXPORT-LABEL: define i64 @field()
; EXPORT: ret i64 24
define i64 @field() {
  ret i64 ptrtoint (ptr getelementptr ({ [3 x { i8, i32 }], i8 }, ptr null, i64 0, i32 1) to i64)
}
