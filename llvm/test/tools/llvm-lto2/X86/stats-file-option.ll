; REQUIRES: asserts

; RUN: llvm-as < %s > %t1.bc

; Try to save statistics to file.
; RUN: llvm-lto2 run %t1.bc -o %t.o -r %t1.bc,patatino,px -stats-file=%t2.stats
; RUN: FileCheck --input-file=%t2.stats %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define void @patatino() {
  fence seq_cst
  ret void
}

; CHECK: {
; CHECK: "asm-printer.EmittedInsts":
; CHECK: }

; Try saving statistics and pass timers to a directory via --lto-stats-dir and env vars.
; RUN: rm -rf %t.statsdir %t.thin.statsdir
; RUN: llvm-lto2 run %t1.bc -o %t.o -r %t1.bc,patatino,px --lto-stats-dir=%t.statsdir
; RUN: cat %t.statsdir/lto-*.stats | FileCheck %s

; RUN: opt -module-summary %s -o %t.thin.bc
; RUN: env CLANG_STATS_DIR=%t.thin.statsdir CLANG_TIME_REPORT_DIR=%t.thin.statsdir \
; RUN:     llvm-lto -thinlto-action=run %t.thin.bc -exported-symbol=patatino
; RUN: cat %t.thin.statsdir/lto-*.stats | FileCheck %s --check-prefix=THIN
; THIN: {
; THIN: "asm-printer.EmittedInsts":
; THIN: "time.pass.{{.*}}.wall":
; THIN: }


; Try to save statistics to an invalid file.
; RUN: not llvm-lto2 run %t1.bc -o %t.o -r %t1.bc,patatino,px \
; RUN:     -stats-file=%t2/foo.stats 2>&1 | FileCheck -DMSG=%errc_ENOENT --check-prefix=ERROR %s
; ERROR: LTO::run failed: [[MSG]]
