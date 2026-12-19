; The post-link module defines G and H. R survives only as an inline frame in H.
; The initial module read gets standalone G. Its 100 calls all take the add arm,
; so it has no sink target. The other 400 calls go through H -> R -> inlined G
; in the old binary. Only this copy of G records a call to sink.
;
; The new code adds audit() to the add arm. This moves G's sink block/call from
; probes 3/4 to 4/5. Load R before matching G so its nested sample supplies the
; 5 -> 4 call anchor. With R reused, G gets 400 sink-arm and 100 add-arm visits.
;
; RUN: split-file %s %t
; RUN: opt -passes='pseudo-probe,always-inline' %t/new.ll -S -o %t/post.ll
; RUN: FileCheck %s --input-file=%t/post.ll --check-prefix=IR --implicit-check-not='@R('
; RUN: llvm-profdata merge --sample --extbinary %t/prof.txt -o %t/main.prof
; DEFINE: %{post} = opt %t/post.ll -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline -S
; RUN: %{post} -sample-profile-file=%t/main.prof | FileCheck %s --check-prefixes=BRANCH,ANCHOR
;
; Omit only the target of R -> G's sink call, not its execution count. Recovery
; still runs. Do not require the particular fallback weights of the flow solver.
; RUN: sed 's/ sink:400$//' %t/prof.txt | llvm-profdata merge --sample --extbinary - -o %t/no-anchor.prof
; RUN: %{post} -sample-profile-file=%t/no-anchor.prof | FileCheck %s --check-prefixes=BRANCH,NOANCHOR
;
; One fewer resolved H -> R edge (399) no longer covers R's head count (400).
; The loader must reject reuse at H. The matcher must still see R's sink anchor
; to map the samples of standalone G, where only the add arm ran.
; RUN: sed 's/ R:400$/ R:399/' %t/prof.txt | llvm-profdata merge --sample --extbinary - -o %t/reject.prof
; RUN: %{post} -sample-profile-file=%t/reject.prof | FileCheck %s --check-prefixes=BRANCH,REJECT
;
; IR-LABEL: define i32 @G(
; IR-LABEL: define i32 @H(
; IR: call i32 @G(
; BRANCH-LABEL: define {{.*}}@G(
; BRANCH-SAME: !prof ![[ENTRY:[0-9]+]]
; BRANCH: br i1 {{[^,]+}}, label %zero, label %add, {{.*}}!prof ![[W:[0-9]+]]
; ANCHOR: ![[ENTRY]] = !{!"function_entry_count", i64 500}
; ANCHOR: ![[W]] = !{!"branch_weights", i32 400, i32 100}
; NOANCHOR: ![[ENTRY]] = !{!"function_entry_count", i64 500}
; NOANCHOR-NOT: ![[W]] = !{!"branch_weights", i32 400, i32 100}
; REJECT: ![[ENTRY]] = !{!"function_entry_count", i64 100}
; REJECT: ![[W]] = !{!"branch_weights", i32 0, i32 100}
;
; Profile provenance (not RUN lines). After split-file, run these commands in
; its output directory with Clang/LLD/llvm-profgen 21.1.0. These are synthetic
; PC ranges and taken edges, not a hardware capture. The ranges cover the
; paths for 100 calls to G(1) and 400 calls to H(0). Outside-DSO edges are not
; inputs. Check the PCs with llvm-objdump if code generation changes.
;
;   flags='--target=aarch64-unknown-linux-gnu -O2 -gline-tables-only -fpseudo-probe-for-profiling -fno-optimize-sibling-calls -fPIC'
;   clang $flags -DOLD -c order.c -o old.o
;   clang $flags -c helpers.c -o helpers.o
;   ld.lld -shared -Bsymbolic -Ttext=0x10000 old.o helpers.o -o old.so
;   readelf -SW old.so | grep -F '.pseudo_probe '
;   readelf -SW old.so | grep -F '.pseudo_probe_desc '
;   llvm-objdump -d old.so
;   llvm-profgen --binary=old.so --show-disassembly-only --show-pseudo-probe --output=/dev/null
;   llvm-profgen --binary=old.so --unsymbolized-profile=counts.raw --use-offset=false --format=text --output=regenerated.txt
;   diff -u prof.txt regenerated.txt
;   llvm-profdata merge --sample --extbinary regenerated.txt -o regenerated.prof
;   llvm-profdata show --sample --show-sec-info-only regenerated.prof   # FunctionMetadata: {probe}
;
; Without -DOLD, Clang emits the same new G checksum (563020634193133) and
; sink probe (5) as pseudo-probe on the reduced IR below. Both versions give
; H and R checksum 281479271677951. There are no hand-packed discriminators.

;--- prof.txt
R:2000:400
 1: 400
 2: G:1600
  1: 400
  2: 0
  3: 400
  4: 400 sink:400
  5: 400
  !CFGChecksum: 281546317938031
 !CFGChecksum: 281479271677951
H:800:400
 1: 400
 2: 400 R:400
 !CFGChecksum: 281479271677951
sink:400:400
 1: 400
 !CFGChecksum: 4294967295
G:300:100
 1: 100
 2: 100
 3: 0
 4: 0
 5: 100
 !CFGChecksum: 281546317938031
;--- new.ll
source_filename = "order.c"
target triple = "aarch64-unknown-linux-gnu"

define i32 @G(i32 %x) #0 !dbg !4 {
entry:
  %nonzero = icmp ne i32 %x, 0, !dbg !7
  br i1 %nonzero, label %add, label %zero, !dbg !7
add:
  call void @audit(), !dbg !7
  %sum = add nsw i32 %x, 1, !dbg !7
  br label %exit, !dbg !7
zero:
  %v = call i32 @sink(), !dbg !7
  br label %exit, !dbg !7
exit:
  %r = phi i32 [ %sum, %add ], [ %v, %zero ]
  ret i32 %r, !dbg !7
}

define available_externally i32 @R(i32 %x) alwaysinline !dbg !5 {
  %r = call i32 @G(i32 %x), !dbg !8
  ret i32 %r, !dbg !8
}

define i32 @H(i32 %x) #0 !dbg !6 {
  %r = call i32 @R(i32 %x), !dbg !9
  ret i32 %r, !dbg !9
}

declare void @audit()
declare i32 @sink()
attributes #0 = { noinline "use-sample-profile" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3}
!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "order.c", directory: "")
!2 = !DISubroutineType(types: !{})
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "G", file: !1, line: 1, type: !2, spFlags: DISPFlagDefinition, unit: !0)
!5 = distinct !DISubprogram(name: "R", file: !1, line: 2, type: !2, spFlags: DISPFlagDefinition, unit: !0)
!6 = distinct !DISubprogram(name: "H", file: !1, line: 3, type: !2, spFlags: DISPFlagDefinition, unit: !0)
!7 = !DILocation(line: 1, scope: !4)
!8 = !DILocation(line: 2, scope: !5)
!9 = !DILocation(line: 3, scope: !6)
;--- order.c
#define NOINLINE __attribute__((noinline))
#define FORCE __attribute__((always_inline))
extern int sink(void);
extern void audit(void);
#ifdef OLD
#define G_ATTR FORCE
#define R_ATTR NOINLINE
#else
#define G_ATTR NOINLINE
#define R_ATTR inline FORCE
#endif
G_ATTR int G(int x) {
  if (x) {
#ifndef OLD
    audit();
#endif
    return x + 1;
  }
  return sink();
}
R_ATTR int R(int x) { return G(x); }
NOINLINE int H(int x) { return R(x); }
;--- helpers.c
volatile int value;
int sink(void) { return --value; }
void audit(void) { value = 0; }
;--- counts.raw
7
10000-10008:100
10020-10020:400
1002c-10034:400
10038-1003c:400
10040-10048:400
1004c-10050:400
10054-10068:400
5
10020->1002c:400
10034->10054:400
10068->10038:400
10048->10020:400
1003c->1004c:400
