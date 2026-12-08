; Check that these variables are not COMDAT for NVPTX.  ptxas and nvlink do not
; support it, so lowering would drop it.  External linkage among multiple
; translation units could then trigger an nvlink "multiple definition" error.

; RUN: opt < %s -passes='thinlto-pre-link<O2>' --cs-profilegen-file=file \
; RUN:     -cspgo-kind=cspgo-instr-gen-pipeline -S | \
; RUN:   FileCheck -implicit-check-not=comdat %s

target triple = "nvptx64-nvidia-cuda"

; CHECK: @__llvm_profile_filename = weak hidden local_unnamed_addr constant [5 x i8] c"file\00"
; CHECK: @__llvm_profile_raw_version = weak protected constant i64

define i32 @test_nvptx(i32 %i) {
entry:
  ret i32 %i
}
