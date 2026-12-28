; RUN: rm -rf %t && split-file %s %t

;; ---------------------------------------------------------------------------
;; Regular LTO
;; ---------------------------------------------------------------------------
; RUN: llvm-as %t/a.ll -o %t/a.bc
; RUN: llvm-as %t/b.ll -o %t/b.bc
; RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/shlib.s -o %t/shlib.o
; RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/reg.s -o %t/reg.o
; RUN: wasm-ld -shared %t/shlib.o -o %t/libshlib.so

;; Executable (with -Bdynamic --unresolved-symbols=import-dynamic for PIC codegen):
;; Defined symbols (including exported and weak) are final in the linkage unit;
;; undefined, shared, and wrapped symbols are not.
; RUN: wasm-ld --no-entry -Bdynamic --unresolved-symbols=import-dynamic --export=foo_exported \
; RUN:   --export=data_exported --export=foo_weak --export=get_addrs --wrap=foo_wrapped \
; RUN:   --save-temps %t/a.bc %t/b.bc %t/reg.o %t/libshlib.so -o %t/main.wasm
; RUN: FileCheck %s --check-prefix=RES-LOCAL < %t/main.wasm.resolution.txt
; RUN: llvm-dis < %t/main.wasm.0.2.internalize.bc | FileCheck %s --check-prefix=IR-EXEC
; RUN: llvm-readobj -r %t/main.wasm.lto.o | FileCheck %s --check-prefix=RELOC-EXEC

;; -pie: same behavior as executable.
; RUN: wasm-ld -pie --no-entry --unresolved-symbols=import-dynamic --export=foo_exported \
; RUN:   --export=data_exported --export=foo_weak --export=get_addrs --wrap=foo_wrapped \
; RUN:   --save-temps %t/a.bc %t/b.bc %t/reg.o %t/libshlib.so -o %t/pie.wasm
; RUN: FileCheck %s --check-prefix=RES-LOCAL < %t/pie.wasm.resolution.txt
; RUN: llvm-dis < %t/pie.wasm.0.2.internalize.bc | FileCheck %s --check-prefix=IR-EXEC
; RUN: llvm-readobj -r %t/pie.wasm.lto.o | FileCheck %s --check-prefix=RELOC-EXEC

;; -shared without -Bsymbolic: only hidden defined symbols are final.
; RUN: wasm-ld -shared --unresolved-symbols=import-dynamic --wrap=foo_wrapped \
; RUN:   --save-temps %t/a.bc %t/b.bc %t/reg.o %t/libshlib.so -o %t/shared.so
; RUN: FileCheck %s --check-prefix=RES-SHARED < %t/shared.so.resolution.txt
; RUN: llvm-dis < %t/shared.so.0.2.internalize.bc | FileCheck %s --check-prefix=IR-SHARED
; RUN: llvm-readobj -r %t/shared.so.lto.o | FileCheck %s --check-prefix=RELOC-SHARED

;; -shared -Bsymbolic: all defined symbols in this DSO are final, while
;; undefined, shared, and wrapped symbols are not.
; RUN: wasm-ld -shared -Bsymbolic --unresolved-symbols=import-dynamic --wrap=foo_wrapped \
; RUN:   --save-temps %t/a.bc %t/b.bc %t/reg.o %t/libshlib.so -o %t/symbolic.so
; RUN: FileCheck %s --check-prefix=RES-SYMBOLIC < %t/symbolic.so.resolution.txt
; RUN: llvm-dis < %t/symbolic.so.0.2.internalize.bc | FileCheck %s --check-prefix=IR-SYMBOLIC
; RUN: llvm-readobj -r %t/symbolic.so.lto.o | FileCheck %s --check-prefix=RELOC-EXEC

;; -r (relocatable): symbols are never final in linkage unit.
; RUN: wasm-ld -r -mllvm -relocation-model=pic --save-temps %t/a.bc %t/b.bc %t/reg.o -o %t/reloc.o
; RUN: FileCheck %s --check-prefix=RES-RELOC < %t/reloc.o.resolution.txt
; RUN: llvm-readobj -r %t/reloc.o.lto.o | FileCheck %s --check-prefix=RELOC-REL

;; ---------------------------------------------------------------------------
;; ThinLTO
;; ---------------------------------------------------------------------------
; RUN: opt -module-summary %t/a.ll -o %t/a.thin.bc
; RUN: opt -module-summary %t/b.ll -o %t/b.thin.bc

;; MAIN_MODULE / import-dynamic style: defined symbols (including cross-TU and
;; non-prevailing weak/linkonce_odr copies) are marked dso_local.
; RUN: wasm-ld --no-entry -Bdynamic --unresolved-symbols=import-dynamic --export=foo_exported \
; RUN:   --export=data_exported --export=foo_weak --export=get_addrs --wrap=foo_wrapped \
; RUN:   --save-temps %t/a.thin.bc %t/b.thin.bc %t/reg.o %t/libshlib.so -o %t/thin_main.wasm
; RUN: FileCheck %s --check-prefix=RES-LOCAL < %t/thin_main.wasm.resolution.txt
; RUN: llvm-readobj -r %t/thin_main.wasm.lto.b.thin.o | FileCheck %s --check-prefix=THIN-RELOC-EXEC

;; -shared without -Bsymbolic: only hidden symbol becomes dso_local across TUs.
; RUN: wasm-ld -shared --unresolved-symbols=import-dynamic --wrap=foo_wrapped \
; RUN:   --save-temps %t/a.thin.bc %t/b.thin.bc %t/reg.o %t/libshlib.so -o %t/thin_shared.so
; RUN: FileCheck %s --check-prefix=RES-SHARED < %t/thin_shared.so.resolution.txt
; RUN: llvm-readobj -r %t/thin_shared.so.lto.b.thin.o | FileCheck %s --check-prefix=THIN-RELOC-SHARED

;; -shared -Bsymbolic: all defined symbols (including cross-TU weak/linkonce_odr)
;; become dso_local.
; RUN: wasm-ld -shared -Bsymbolic --unresolved-symbols=import-dynamic --wrap=foo_wrapped \
; RUN:   --save-temps %t/a.thin.bc %t/b.thin.bc %t/reg.o %t/libshlib.so -o %t/thin_symbolic.so
; RUN: FileCheck %s --check-prefix=RES-SYMBOLIC < %t/thin_symbolic.so.resolution.txt
; RUN: llvm-readobj -r %t/thin_symbolic.so.lto.b.thin.o | FileCheck %s --check-prefix=THIN-RELOC-EXEC

; RES-LOCAL:      a.{{(thin\.)?}}bc
; RES-LOCAL-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,data_exported,plx{{$}}
; RES-LOCAL-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_exported,plx{{$}}
; RES-LOCAL-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_hidden,pl{{$}}
; RES-LOCAL-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_weak,plx{{$}}
; RES-LOCAL-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_linkonce,pl{{$}}
; RES-LOCAL-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_wrapped,pxr{{$}}
; RES-LOCAL:      b.{{(thin\.)?}}bc
; RES-LOCAL-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,data_exported,lx{{$}}
; RES-LOCAL-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_exported,lx{{$}}
; RES-LOCAL-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_hidden,l{{$}}
; RES-LOCAL-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_weak,lx{{$}}
; RES-LOCAL-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_linkonce,l{{$}}
; RES-LOCAL-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_wrapped,xr{{$}}
; RES-LOCAL-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_reg,lx{{$}}
; RES-LOCAL-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_undef,{{$}}
; RES-LOCAL-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_shared,{{$}}

; RES-SYMBOLIC:      a.{{(thin\.)?}}bc
; RES-SYMBOLIC-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,data_exported,plx{{$}}
; RES-SYMBOLIC-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_exported,plx{{$}}
; RES-SYMBOLIC-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_hidden,pl{{$}}
; RES-SYMBOLIC-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_weak,plx{{$}}
; RES-SYMBOLIC-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_linkonce,plx{{$}}
; RES-SYMBOLIC-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_wrapped,pxr{{$}}
; RES-SYMBOLIC:      b.{{(thin\.)?}}bc
; RES-SYMBOLIC-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,data_exported,l{{$}}
; RES-SYMBOLIC-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_exported,l{{$}}
; RES-SYMBOLIC-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_hidden,l{{$}}
; RES-SYMBOLIC-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_weak,l{{$}}
; RES-SYMBOLIC-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_linkonce,l{{$}}
; RES-SYMBOLIC-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_wrapped,xr{{$}}
; RES-SYMBOLIC-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_reg,lx{{$}}
; RES-SYMBOLIC-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_undef,{{$}}
; RES-SYMBOLIC-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_shared,{{$}}

; RES-SHARED:      a.{{(thin\.)?}}bc
; RES-SHARED-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,data_exported,px{{$}}
; RES-SHARED-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_exported,px{{$}}
; RES-SHARED-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_hidden,pl{{$}}
; RES-SHARED-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_weak,px{{$}}
; RES-SHARED-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_linkonce,px{{$}}
; RES-SHARED-DAG:  -r={{.*}}a.{{(thin\.)?}}bc,foo_wrapped,pxr{{$}}
; RES-SHARED:      b.{{(thin\.)?}}bc
; RES-SHARED-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,data_exported,{{$}}
; RES-SHARED-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_exported,{{$}}
; RES-SHARED-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_hidden,l{{$}}
; RES-SHARED-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_weak,{{$}}
; RES-SHARED-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_linkonce,{{$}}
; RES-SHARED-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_wrapped,xr{{$}}
; RES-SHARED-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_reg,x{{$}}
; RES-SHARED-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_undef,{{$}}
; RES-SHARED-DAG:  -r={{.*}}b.{{(thin\.)?}}bc,foo_shared,{{$}}

; RES-RELOC:      a.bc
; RES-RELOC-DAG:  -r={{.*}}a.bc,data_exported,px{{$}}
; RES-RELOC-DAG:  -r={{.*}}a.bc,foo_exported,px{{$}}
; RES-RELOC-DAG:  -r={{.*}}a.bc,foo_hidden,px{{$}}
; RES-RELOC-DAG:  -r={{.*}}a.bc,foo_weak,px{{$}}
; RES-RELOC-DAG:  -r={{.*}}a.bc,foo_linkonce,px{{$}}

; IR-EXEC-DAG: @data_exported = dso_local global i32 7
; IR-EXEC-DAG: define dso_local i32 @foo_exported()
; IR-EXEC-DAG: define internal i32 @foo_hidden()
; IR-EXEC-DAG: define weak_odr dso_local i32 @foo_weak()
; IR-EXEC-DAG: define internal i32 @foo_linkonce()
; IR-EXEC-DAG: define weak i32 @foo_wrapped()
; IR-EXEC-DAG: declare dso_local i32 @foo_reg()
; IR-EXEC-DAG: declare i32 @foo_undef()
; IR-EXEC-DAG: declare i32 @foo_shared()

; IR-SYMBOLIC-DAG: @data_exported = dso_local global i32 7
; IR-SYMBOLIC-DAG: define dso_local i32 @foo_exported()
; IR-SYMBOLIC-DAG: define internal i32 @foo_hidden()
; IR-SYMBOLIC-DAG: define weak_odr dso_local i32 @foo_weak()
; IR-SYMBOLIC-DAG: define weak_odr dso_local i32 @foo_linkonce()
; IR-SYMBOLIC-DAG: define weak i32 @foo_wrapped()
; IR-SYMBOLIC-DAG: declare dso_local i32 @foo_reg()
; IR-SYMBOLIC-DAG: declare i32 @foo_undef()
; IR-SYMBOLIC-DAG: declare i32 @foo_shared()

; IR-SHARED-DAG: @data_exported = global i32 7
; IR-SHARED-DAG: define i32 @foo_exported()
; IR-SHARED-DAG: define internal i32 @foo_hidden()
; IR-SHARED-DAG: define weak_odr i32 @foo_weak()
; IR-SHARED-DAG: define weak_odr i32 @foo_linkonce()
; IR-SHARED-DAG: define weak i32 @foo_wrapped()
; IR-SHARED-DAG: declare i32 @foo_reg()
; IR-SHARED-DAG: declare i32 @foo_undef()
; IR-SHARED-DAG: declare i32 @foo_shared()

; RELOC-EXEC-DAG: R_WASM_MEMORY_ADDR_REL_SLEB data_exported
; RELOC-EXEC-DAG: R_WASM_TABLE_INDEX_REL_SLEB foo_exported
; RELOC-EXEC-DAG: R_WASM_TABLE_INDEX_REL_SLEB foo_hidden
; RELOC-EXEC-DAG: R_WASM_TABLE_INDEX_REL_SLEB foo_weak
; RELOC-EXEC-DAG: R_WASM_TABLE_INDEX_REL_SLEB foo_linkonce
; RELOC-EXEC-DAG: R_WASM_TABLE_INDEX_REL_SLEB foo_reg
; RELOC-EXEC-DAG: R_WASM_GLOBAL_INDEX_LEB foo_wrapped
; RELOC-EXEC-DAG: R_WASM_GLOBAL_INDEX_LEB foo_undef
; RELOC-EXEC-DAG: R_WASM_GLOBAL_INDEX_LEB foo_shared

; RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB data_exported
; RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB foo_exported
; RELOC-SHARED-DAG: R_WASM_TABLE_INDEX_REL_SLEB foo_hidden
; RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB foo_weak
; RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB foo_linkonce
; RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB foo_reg
; RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB foo_wrapped
; RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB foo_undef
; RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB foo_shared

; RELOC-REL-DAG: R_WASM_GLOBAL_INDEX_LEB data_exported
; RELOC-REL-DAG: R_WASM_GLOBAL_INDEX_LEB foo_exported
; RELOC-REL-DAG: R_WASM_TABLE_INDEX_REL_SLEB foo_hidden
; RELOC-REL-DAG: R_WASM_GLOBAL_INDEX_LEB foo_weak
; RELOC-REL-DAG: R_WASM_GLOBAL_INDEX_LEB foo_linkonce
; RELOC-REL-DAG: R_WASM_GLOBAL_INDEX_LEB foo_reg

; THIN-RELOC-EXEC-DAG: R_WASM_MEMORY_ADDR_REL_SLEB data_exported
; THIN-RELOC-EXEC-DAG: R_WASM_TABLE_INDEX_REL_SLEB foo_exported
; THIN-RELOC-EXEC-DAG: R_WASM_TABLE_INDEX_REL_SLEB foo_hidden
; THIN-RELOC-EXEC-DAG: R_WASM_TABLE_INDEX_REL_SLEB foo_weak
; THIN-RELOC-EXEC-DAG: R_WASM_TABLE_INDEX_REL_SLEB foo_linkonce
; THIN-RELOC-EXEC-DAG: R_WASM_GLOBAL_INDEX_LEB foo_wrapped
; THIN-RELOC-EXEC-DAG: R_WASM_GLOBAL_INDEX_LEB foo_undef
; THIN-RELOC-EXEC-DAG: R_WASM_GLOBAL_INDEX_LEB foo_shared

; THIN-RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB data_exported
; THIN-RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB foo_exported
; THIN-RELOC-SHARED-DAG: R_WASM_TABLE_INDEX_REL_SLEB foo_hidden
; THIN-RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB foo_weak
; THIN-RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB foo_linkonce
; THIN-RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB foo_wrapped
; THIN-RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB foo_undef
; THIN-RELOC-SHARED-DAG: R_WASM_GLOBAL_INDEX_LEB foo_shared

;--- shlib.s
.globl foo_shared
foo_shared:
  .functype foo_shared () -> (i32)
  i32.const 9
  end_function

;--- reg.s
.globl foo_reg
foo_reg:
  .functype foo_reg () -> (i32)
  i32.const 8
  end_function

;--- a.ll
target datalayout = "e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-n32:64-S128-ni:1:10:20"
target triple = "wasm32-unknown-unknown"

@data_exported = global i32 7

define i32 @foo_exported() {
  ret i32 1
}

define hidden i32 @foo_hidden() {
  ret i32 2
}

define linkonce_odr i32 @foo_weak() {
  ret i32 3
}

define linkonce_odr i32 @foo_linkonce() {
  ret i32 4
}

define i32 @foo_wrapped() {
  ret i32 5
}

define i32 @__wrap_foo_wrapped() {
  ret i32 6
}

;--- b.ll
target datalayout = "e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-n32:64-S128-ni:1:10:20"
target triple = "wasm32-unknown-unknown"

@data_exported = external global i32

declare i32 @foo_exported()
declare i32 @foo_hidden()
declare i32 @foo_weak()
declare i32 @foo_wrapped()
declare i32 @foo_reg()
declare i32 @foo_undef()
declare i32 @foo_shared()

define linkonce_odr i32 @foo_linkonce() {
  ret i32 4
}

define void @get_addrs(ptr %out) {
  store volatile ptr @data_exported, ptr %out
  store volatile ptr @foo_exported, ptr %out
  store volatile ptr @foo_hidden, ptr %out
  store volatile ptr @foo_weak, ptr %out
  store volatile ptr @foo_linkonce, ptr %out
  store volatile ptr @foo_wrapped, ptr %out
  store volatile ptr @foo_reg, ptr %out
  store volatile ptr @foo_undef, ptr %out
  store volatile ptr @foo_shared, ptr %out
  ret void
}
