; Tests the clang-sycl-linker tool.
;
; REQUIRES: spirv-registered-target
;
; RUN: rm -rf %t && split-file %s %t
; RUN: llvm-as %t/input1.ll -o %t/input1.bc
; RUN: llvm-as %t/input2.ll -o %t/input2.bc
;
; Test --help
; RUN: clang-sycl-linker --help | FileCheck %s --check-prefix=HELP
; HELP: OVERVIEW: A utility that wraps around the SYCL device code linking process.
; HELP: USAGE: clang-sycl-linker [options] <input bitcode files>
; HELP: OPTIONS:
;
; Test --version
; RUN: clang-sycl-linker --version | FileCheck %s --check-prefix=VERSION
; VERSION: clang-sycl-linker version
;
; Test missing input files
; RUN: not clang-sycl-linker -o %t.out 2>&1 | FileCheck %s --check-prefix=NO-INPUT
; NO-INPUT: no input files provided
;
; Test non-existent input file
; RUN: not clang-sycl-linker %t-missing.bc -o %t.out 2>&1 | FileCheck %s --check-prefix=MISSING
; MISSING: input file not found: '{{.*}}-missing.bc'
;
; Test the dry run of a simple case to link two input files.
; Test that IMG_SPIRV image kind is set for non-AOT compilation.
; RUN: clang-sycl-linker --dry-run -v --module-split-mode=link_unit %t/input1.bc %t/input2.bc -o %t/spirv.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=SIMPLE-FO
; SIMPLE-FO:      link: inputs: {{.*}}.bc, {{.*}}.bc output: [[LLVMLINKOUT:.*]].bc
; SIMPLE-FO-NEXT: LLVM backend: input: [[LLVMLINKOUT]].bc, output: {{.*}}.spv
; SIMPLE-FO-NEXT: sycl-bundle: image kind: spv, triple: spirv64-unknown-unknown, arch: {{$}}
; SIMPLE-FO-NOT:  {{.+}}
;
; Test the dry run of a simple case with device library archive specified using --whole-archive.
; RUN: mkdir -p %t/libs
; RUN: llvm-as %t/lib1.ll -o %t/libs/lib1.bc
; RUN: llvm-as %t/lib2.ll -o %t/libs/lib2.bc
; RUN: llvm-ar rc %t/libs/libdevice.a %t/libs/lib1.bc %t/libs/lib2.bc
; RUN: clang-sycl-linker --dry-run -v --module-split-mode=link_unit %t/input1.bc %t/input2.bc --library-path=%t/libs --whole-archive -l device -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DEVLIBS
; DEVLIBS:      link: inputs: {{.*}}.bc, {{.*}}.bc, {{.*}}libdevice.a(lib1.bc), {{.*}}libdevice.a(lib2.bc) output: [[LLVMLINKOUT:.*]].bc
; DEVLIBS-NEXT: LLVM backend: input: [[LLVMLINKOUT]].bc, output: {{.*}}.spv
; DEVLIBS-NEXT: sycl-bundle: image kind: spv, triple: spirv64-unknown-unknown, arch: {{$}}
; DEVLIBS-NOT:  {{.+}}
;
; Test -L short form (joined) and -l with archive using --whole-archive.
; RUN: clang-sycl-linker --dry-run -v --module-split-mode=link_unit %t/input1.bc -L%t/libs --whole-archive -l device -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DEVLIBS-SHORT
; DEVLIBS-SHORT: link: inputs: {{.*}}.bc, {{.*}}libdevice.a(lib1.bc), {{.*}}libdevice.a(lib2.bc) output: {{.*}}.bc
;
; Test that search continues past the first -L when the library is not found there. libdevice.a exists only in %t/libs (the second -L).
; RUN: mkdir -p %t/empty
; RUN: clang-sycl-linker --dry-run -v --module-split-mode=link_unit %t/input1.bc -L %t/empty -L %t/libs --whole-archive -l device -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DEVLIBS-FALLTHROUGH
; DEVLIBS-FALLTHROUGH: link: inputs: {{.*}}.bc, {{.*}}libdevice.a(lib1.bc), {{.*}}libdevice.a(lib2.bc) output: {{.*}}.bc
;
; Test a simple case with a random file (not bitcode) as input.
; RUN: touch %t/dummy.o
; RUN: not clang-sycl-linker %t/dummy.o -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=FILETYPEERROR
; FILETYPEERROR: unsupported file type: '{{.*}}dummy.o'
;
; Test that unsupported file type error includes buffer identifier when found inside an archive.
; Create an archive containing an unsupported file (text file instead of bitcode).
; RUN: echo "not bitcode" > %t/invalid.txt
; RUN: llvm-ar rc %t/libinvalid.a %t/invalid.txt
; RUN: not clang-sycl-linker --dry-run %t/input1.bc -L %t --whole-archive -l invalid -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ARCHIVE-INVALID-MEMBER
; ARCHIVE-INVALID-MEMBER: unsupported file type: '{{.*}}libinvalid.a(invalid.txt)'
;
; Test mixed archive: valid bitcode member + invalid member.
; The error should clearly identify which member is invalid.
; RUN: llvm-ar rc %t/libmixed.a %t/libs/lib1.bc %t/invalid.txt
; RUN: not clang-sycl-linker --dry-run %t/input1.bc -L %t --whole-archive -l mixed -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ARCHIVE-MIXED-INVALID
; ARCHIVE-MIXED-INVALID: unsupported file type: '{{.*}}libmixed.a(invalid.txt)'
;
; Test to see if device library related errors are emitted.
; RUN: not clang-sycl-linker --dry-run %t/input1.bc %t/input2.bc --library-path=%t/libs -l device -l nonexistent -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DEVLIBSERR
; DEVLIBSERR: unable to find library -lnonexistent
;
; Test that there is no implicit CWD search: a bare library name without any -L
; must fail to resolve, even if a same-named file exists in the CWD.
; RUN: cd %t && not clang-sycl-linker --dry-run input1.bc -l mixed -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=NO-CWD-SEARCH
; NO-CWD-SEARCH: unable to find library -lmixed
;
; Test that a directory matching the requested name is not accepted as a library:
; %t/libs is a directory created above; resolving -l:libs against -L %t skips the
; directory during the search, so the library is reported as not found (and a
; real archive of the same name in a later -L path could still be picked up).
; RUN: not clang-sycl-linker --dry-run %t/input1.bc -L %t -l :libs -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=NO-DIR-AS-LIB
; NO-DIR-AS-LIB: unable to find library -l:libs
;
; Test that providing only an empty archive results in an error.
; RUN: llvm-ar rc %t/empty.a
; RUN: not clang-sycl-linker --dry-run --whole-archive %t/empty.a -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=NO-RESOLVED-INPUT
; NO-RESOLVED-INPUT: no input files could be resolved
;
; Test that providing only a lazy archive with no extracted members results in an error.
; RUN: not clang-sycl-linker --dry-run %t/libs/libdevice.a -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=NO-RESOLVED-LAZY
; NO-RESOLVED-LAZY: no input files could be resolved
;
; Test AOT compilation for an Intel GPU.
; Test that IMG_Object image kind is set for AOT compilation (Intel GPU).
; RUN: clang-sycl-linker --dry-run -v --module-split-mode=link_unit -arch=igca_40r --code=xe-bmg-g21 %t/input1.bc %t/input2.bc -o %t/aot-gpu.out 2>&1 \
; RUN:     --ocloc-options="-a -b" \
; RUN:   | FileCheck %s --check-prefix=AOT-INTEL-GPU
; AOT-INTEL-GPU:      link: inputs: {{.*}}.bc, {{.*}}.bc output: [[LLVMLINKOUT:.*]].bc
; AOT-INTEL-GPU-NEXT: LLVM backend: input: [[LLVMLINKOUT]].bc, output: [[SPVSTEM:.*]].spv
; AOT-INTEL-GPU-NEXT: "{{.*}}ocloc{{.*}}" {{.*}}-device xe-bmg-g21 -a -b {{.*}}-output [[SPVSTEM]].out -file [[SPVSTEM]].spv
; AOT-INTEL-GPU-NEXT: sycl-bundle: image kind: o, triple: spirv64-unknown-unknown, arch: igca_40r
; AOT-INTEL-GPU-NOT:  {{.+}}
;
; Test that all --ocloc-options are passed to ocloc, even if they contain spaces or quotes.
; RUN: clang-sycl-linker --dry-run -v --module-split-mode=link_unit -arch=igca_40r --code=xe-bmg-g21 %t/input1.bc -o %t/aot-gpu.out 2>&1 \
; RUN:     --ocloc-options="-a -b" --ocloc-options=-c --ocloc-options="d" --ocloc-options='"-e -f"' \
; RUN:   | FileCheck %s --check-prefix=AOT-INTEL-OCLOC-OPTIONS
; AOT-INTEL-OCLOC-OPTIONS: "{{.*}}ocloc{{.*}}" {{.*}}-device xe-bmg-g21 -a -b -c d "-e -f"
;
; Test that an IGCA target is compiled ahead of time with one ocloc call for its
; --code list.
; RUN: clang-sycl-linker --dry-run -v --module-split-mode=link_unit -arch=igca_30r --code=xe-mtl-u --code=xe-mtl-h %t/input1.bc %t/input2.bc -o %t/aot-igca.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=AOT-IGCA
; AOT-IGCA:      link: inputs: {{.*}}.bc, {{.*}}.bc output: [[LLVMLINKOUT:.*]].bc
; AOT-IGCA-NEXT: LLVM backend: input: [[LLVMLINKOUT]].bc, output: [[SPVSTEM:.*]].spv
; AOT-IGCA-NEXT: "{{.*}}ocloc{{.*}}" {{.*}}-device xe-mtl-u,xe-mtl-h {{.*}}-output [[SPVSTEM]].out -file [[SPVSTEM]].spv
; AOT-IGCA-NEXT: sycl-bundle: image kind: o, triple: spirv64-unknown-unknown, arch: igca_30r
; AOT-IGCA-NOT:  {{.+}}
;
; Test that --no-embed-virtual-arch passes -exclude_ir to ocloc.
; RUN: clang-sycl-linker --dry-run -v --module-split-mode=link_unit -arch=igca_30r --code=xe-mtl-u --no-embed-virtual-arch %t/input1.bc %t/input2.bc -o %t/aot-igca-noembed.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=AOT-IGCA-NO-EMBED
; AOT-IGCA-NO-EMBED: "{{.*}}ocloc{{.*}}" {{.*}}-device xe-mtl-u -exclude_ir -output
;
; Test that --no-embed-virtual-arch has no effect without --code.
; RUN: clang-sycl-linker --dry-run -v --module-split-mode=link_unit -arch=igca_30r --no-embed-virtual-arch %t/input1.bc %t/input2.bc -o %t/jit-igca-noembed.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=JIT-IGCA
;
; Test that an IGCA target without --code is kept as SPIR-V.
; RUN: clang-sycl-linker --dry-run -v --module-split-mode=link_unit -arch=igca_30r %t/input1.bc %t/input2.bc -o %t/jit-igca.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=JIT-IGCA
; JIT-IGCA:      link: inputs: {{.*}}.bc, {{.*}}.bc output: [[LLVMLINKOUT:.*]].bc
; JIT-IGCA-NEXT: LLVM backend: input: [[LLVMLINKOUT]].bc, output: {{.*}}.spv
; JIT-IGCA-NEXT: sycl-bundle: image kind: spv, triple: spirv64-unknown-unknown, arch: igca_30r
; JIT-IGCA-NOT:  {{.+}}
;
; Test that --no-embed-virtual-arch has no effect for an Intel CPU.
; RUN: clang-sycl-linker --dry-run -v --module-split-mode=link_unit -arch=graniterapids --no-embed-virtual-arch %t/input1.bc %t/input2.bc -o %t/aot-cpu-noembed.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=AOT-INTEL-CPU-NO-EMBED
; AOT-INTEL-CPU-NO-EMBED-NOT:  -exclude_ir
; AOT-INTEL-CPU-NO-EMBED:      sycl-bundle: image kind: o, triple: spirv64-unknown-unknown, arch: graniterapids
;
; Test AOT compilation for an Intel CPU.
; Test that IMG_Object image kind is set for AOT compilation (Intel CPU).
; RUN: clang-sycl-linker --dry-run -v --module-split-mode=link_unit -arch=graniterapids %t/input1.bc %t/input2.bc -o %t/aot-cpu.out 2>&1 \
; RUN:     --opencl-aot-options="-a -b" \
; RUN:   | FileCheck %s --check-prefix=AOT-INTEL-CPU
; AOT-INTEL-CPU:      link: inputs: {{.*}}.bc, {{.*}}.bc output: [[LLVMLINKOUT:.*]].bc
; AOT-INTEL-CPU-NEXT: LLVM backend: input: [[LLVMLINKOUT]].bc, output: [[SPVSTEM:.*]].spv
; AOT-INTEL-CPU-NEXT: "{{.*}}opencl-aot{{.*}}" {{.*}}--device=cpu -a -b {{.*}}-o [[SPVSTEM]].out [[SPVSTEM]].spv
; AOT-INTEL-CPU-NEXT: sycl-bundle: image kind: o, triple: spirv64-unknown-unknown, arch: graniterapids
; AOT-INTEL-CPU-NOT:  {{.+}}
;
; Test that AOT temp file names ("<stem>-<unique>.spv"/"<stem>-<unique>.out")
; are derived from -o's basename only, not its full path, so they land in the
; current directory (with a unique suffix to avoid collisions between
; concurrent invocations sharing an output basename).
; RUN: rm -rf %t/outdir && mkdir -p %t/outdir
; RUN: clang-sycl-linker --dry-run -v --module-split-mode=link_unit -arch=igca_40r --code=xe-bmg-g21 %t/input1.bc -o %t/outdir/nested.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=AOT-STEM-BASENAME
; AOT-STEM-BASENAME:      LLVM backend: input: {{.*}}.bc, output: [[SPVSTEM:nested.*]].spv
; AOT-STEM-BASENAME-NEXT: "{{.*}}ocloc{{.*}}" {{.*}}-output [[SPVSTEM]].out -file [[SPVSTEM]].spv
;
; Check that an Intel GPU is not accepted in --arch: its IGCA target goes in
; --arch and the Intel GPU in --code.
; RUN: not clang-sycl-linker --dry-run -arch=xe-bmg-g21 %t/input1.bc -o %t/gpu-arch.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=GPU-ARCH
; GPU-ARCH: error: '--arch=xe-bmg-g21' is an Intel GPU; use '--arch=igca_40r --code=xe-bmg-g21' instead
;
; Check that --code needs an IGCA target in --arch.
; RUN: not clang-sycl-linker --dry-run -arch=graniterapids --code=xe-bmg-g21 %t/input1.bc -o %t/code-no-igca.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=CODE-NO-IGCA
; CODE-NO-IGCA: error: --code requires an IGCA target in --arch, but --arch is 'graniterapids'
; RUN: not clang-sycl-linker --dry-run --code=xe-bmg-g21 %t/input1.bc -o %t/code-no-arch.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=CODE-NO-ARCH
; CODE-NO-ARCH: error: --code requires an IGCA target in --arch, but no --arch is given
;
; Check that an --arch that isn't an Intel architecture or generic is an error,
; e.g. a misspelled Intel GPU or an NVPTX GPU.
; RUN: not clang-sycl-linker --dry-run -arch=xe-pcv %t/input1.bc -o %t/unknown-arch.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=UNKNOWN-ARCH
; UNKNOWN-ARCH: error: invalid value 'xe-pcv' in '--arch=xe-pcv'
; RUN: not clang-sycl-linker --dry-run -arch=sm_80 %t/input1.bc -o %t/nvptx-arch.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=NVPTX-ARCH
; NVPTX-ARCH: error: invalid value 'sm_80' in '--arch=sm_80'
;
; Check that --code does not accept an empty Intel GPU name.
; RUN: not clang-sycl-linker --dry-run -arch=igca_30r --code= %t/input1.bc -o %t/code-empty.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=CODE-EMPTY
; CODE-EMPTY: error: '--code=' has an empty Intel GPU name
; RUN: not clang-sycl-linker --dry-run -arch=igca_30r --code=xe-mtl-u, %t/input1.bc -o %t/code-empty.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=CODE-EMPTY-ITEM
; CODE-EMPTY-ITEM: error: '--code=xe-mtl-u,' has an empty Intel GPU name
;
; Check that each --code name is an Intel GPU of the IGCA target in --arch.
; RUN: not clang-sycl-linker --dry-run -arch=igca_30r --code=xe-bmg-g21 %t/input1.bc -o %t/code-other.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=CODE-OTHER-IGCA
; CODE-OTHER-IGCA: error: 'xe-bmg-g21' in --code is not an Intel GPU of 'igca_30r'
; RUN: not clang-sycl-linker --dry-run -arch=igca_30r --code=xe-mtl-u,not-a-gpu %t/input1.bc -o %t/code-unknown.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=CODE-NOT-GPU
; CODE-NOT-GPU: error: 'not-a-gpu' in --code is not an Intel GPU of 'igca_30r'
;
; Check that the output file must be specified.
; RUN: not clang-sycl-linker --dry-run %t/input1.bc %t/input2.bc 2>&1 \
; RUN:   | FileCheck %s --check-prefix=NOOUTPUT
; NOOUTPUT: output file must be specified
;
; Check parser error reporting for unknown options.
; RUN: not clang-sycl-linker --dry-run --not-a-real-flag -triple=spirv64 %t/input1.bc -o a.out 2>&1 \
; RUN:   | FileCheck %s --check-prefix=BADOPT
; BADOPT: unknown argument '--not-a-real-flag'
;
; Input with no entry points still produces an offload image.
; RUN: llvm-as %t/no-entry-points.ll -o %t/no-entry-points.bc
; RUN: clang-sycl-linker %t/no-entry-points.bc -o %t/no-entry-points.out
; RUN: llvm-objdump --offloading %t/no-entry-points.out | FileCheck %s --check-prefix=NO-ENTRY-POINTS
; NO-ENTRY-POINTS: OFFLOADING IMAGE [0]:
; NO-ENTRY-POINTS: producer        sycl
;
; Real (non-dry-run) run: input1/input2 have different
; sycl-module-id values, so two images are produced and packaged on disk.
; Covers write on disk logic not reachable under --dry-run.
; RUN: clang-sycl-linker %t/input1.bc %t/input2.bc -o %t/srcsplit.out
; RUN: llvm-objdump --offloading %t/srcsplit.out | FileCheck %s --check-prefix=SRCSPLIT
; SRCSPLIT:      OFFLOADING IMAGE [0]:
; SRCSPLIT:      kind            spir-v
; SRCSPLIT:      triple          spirv64-unknown-unknown
; SRCSPLIT:      OFFLOADING IMAGE [1]:
; SRCSPLIT:      kind            spir-v
; SRCSPLIT:      triple          spirv64-unknown-unknown

;--- input1.ll
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64"

define spir_kernel void @kernel_a() #0 {
  ret void
}

attributes #0 = { "sycl-module-id"="TU1.cpp" }

;--- input2.ll
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64"

define spir_kernel void @kernel_b() #0 {
  ret void
}

attributes #0 = { "sycl-module-id"="TU2.cpp" }

;--- no-entry-points.ll
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64"

define spir_func i32 @helper() {
  ret i32 0
}

;--- lib1.ll
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64"

define spir_func i32 @lib1_func() {
  ret i32 1
}

;--- lib2.ll
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64"

define spir_func i32 @lib2_func() {
  ret i32 2
}
