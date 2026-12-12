// REQUIRES: x86-registered-target

// With '--linker-flavor=msvc', '-l' and '-L' are not parsed, so MSVC options
// such as '-link' and '-LTCG' are not misread as '-l ink' and '-L TCG'.

// An empty object has no embedded device code, so only the host link is run.
// RUN: touch %t.o

// RUN: clang-linker-wrapper --host-triple=x86_64-pc-windows-msvc --dry-run \
// RUN:   --linker-flavor=msvc --linker-path=/usr/bin/lld-link %t.o -link -LTCG \
// RUN:   -LARGEADDRESSAWARE /link -libpath:%t.dir -out:%t.exe 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MSVC

// MSVC-NOT: error
// MSVC: "/usr/bin/lld-link" {{.*}}.o -link -LTCG -LARGEADDRESSAWARE /link -libpath:{{.*}} -out:{{.*}}.exe

// The same options must not be misparsed when the wrapper re-parses them to
// link a CPU offload image, which copies library options into the device link.
// RUN: %clang -cc1 %s -triple x86_64-unknown-linux-gnu -emit-obj -o %t.elf.o
// RUN: llvm-offload-binary -o %t.out \
// RUN:   --image=file=%t.elf.o,kind=openmp,triple=x86_64-unknown-linux-gnu
// RUN: %clang -cc1 %s -triple x86_64-pc-windows-msvc -emit-obj -o %t.host.o \
// RUN:   -fembed-offload-object=%t.out
// RUN: clang-linker-wrapper --host-triple=x86_64-pc-windows-msvc --dry-run \
// RUN:   --linker-flavor=msvc --linker-path=/usr/bin/lld-link %t.host.o -link \
// RUN:   -LTCG -out:%t.exe 2>&1 | FileCheck %s --check-prefix=MSVC-CPU

// MSVC-CPU: clang{{.*}} --target=x86_64-unknown-linux-gnu {{.*}} -Wl,-Bsymbolic -shared{{$}}
// MSVC-CPU: "/usr/bin/lld-link" {{.*}}.o -link -LTCG -out:{{.*}}.exe

// '-o' is not a prefix for MSVC-style options such as '-opt:ref' or
// '-order:@file'.
// RUN: clang-linker-wrapper --host-triple=x86_64-pc-windows-msvc --dry-run \
// RUN:   --linker-flavor=msvc --linker-path=/usr/bin/lld-link %t.o -opt:ref \
// RUN:   -order:@%t.ord -out:%t.exe 2>&1 | FileCheck %s --check-prefix=MSVC-OPT

// MSVC-OPT-NOT: error
// MSVC-OPT: "/usr/bin/lld-link" {{.*}}.o -opt:ref -order:@{{.*}}.ord -out:{{.*}}.exe
// MSVC-OPT-NOT: -o

// '--library' and '--library-path' are GNU options, so for MSVC they pass
// through unchanged.
// RUN: clang-linker-wrapper --host-triple=x86_64-pc-windows-msvc --dry-run \
// RUN:   --linker-flavor=msvc --linker-path=/usr/bin/lld-link %t.o --library=foo \
// RUN:   --library bar --library-path=%t.dir --library-path %t.dir -out:%t.exe \
// RUN:   2>&1 | FileCheck %s --check-prefix=MSVC-LONG

// MSVC-LONG-NOT: error
// MSVC-LONG: "/usr/bin/lld-link" {{.*}}.o --library=foo --library bar --library-path={{.*}} --library-path {{.*}} -out:{{.*}}.exe

// '--output=' and '--output' are aliases of the GNU '-o', so for MSVC they pass
// through unchanged and do not set the output file.
// RUN: clang-linker-wrapper --host-triple=x86_64-pc-windows-msvc --dry-run \
// RUN:   --linker-flavor=msvc --linker-path=/usr/bin/lld-link %t.o --output=a.exe \
// RUN:   --output b.exe -out:%t.exe 2>&1 | FileCheck %s --check-prefix=MSVC-OUTPUT

// MSVC-OUTPUT-NOT: error
// MSVC-OUTPUT: "/usr/bin/lld-link" {{.*}}.o --output=a.exe --output b.exe -out:{{.*}}.exe
// MSVC-OUTPUT-NOT: -o

// For GNU, '--output=' and '--output' set the output file like '-o'.
// RUN: clang-linker-wrapper --host-triple=x86_64-w64-windows-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld.lld %t.o --output=%t.a.exe 2>&1 \
// RUN:   | FileCheck %s --check-prefix=GNU-OUTPUT-EQ
// RUN: clang-linker-wrapper --host-triple=x86_64-w64-windows-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld.lld %t.o --output %t.b.exe 2>&1 \
// RUN:   | FileCheck %s --check-prefix=GNU-OUTPUT-S

// GNU-OUTPUT-EQ: "/usr/bin/ld.lld" {{.*}}.o -o {{.*}}.a.exe
// GNU-OUTPUT-S: "/usr/bin/ld.lld" {{.*}}.o -o {{.*}}.b.exe

// The flag is read from a response file.
// RUN: echo "--linker-flavor=msvc" > %t.rsp
// RUN: clang-linker-wrapper --host-triple=x86_64-pc-windows-msvc --dry-run \
// RUN:   @%t.rsp --linker-path=/usr/bin/lld-link %t.o -link -out:%t.exe 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MSVC-RSP

// MSVC-RSP-NOT: error
// MSVC-RSP: "/usr/bin/lld-link" {{.*}}.o -link -out:{{.*}}.exe

// Without '--linker-flavor=', GNU parsing is used for any linker, including
// lld-link. With two flags, the last one is used.
// RUN: not clang-linker-wrapper --host-triple=x86_64-pc-windows-msvc --dry-run \
// RUN:   --linker-path=/usr/bin/lld-link %t.o -link -out:%t.exe 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DEFAULT-GNU
// RUN: not clang-linker-wrapper --host-triple=x86_64-pc-windows-msvc --dry-run \
// RUN:   --linker-flavor=msvc --linker-flavor=gnu --linker-path=/usr/bin/lld-link \
// RUN:   %t.o -link -out:%t.exe 2>&1 | FileCheck %s --check-prefix=DEFAULT-GNU

// DEFAULT-GNU: error: unable to find library -link

// GNU-style linkers treat '-l' and '-L' as library options.
// RUN: not clang-linker-wrapper --host-triple=x86_64-w64-windows-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld.lld %t.o -L%t.dir -link -o %t.exe 2>&1 \
// RUN:   | FileCheck %s --check-prefix=GNU

// GNU: error: unable to find library -link

// GNU-style linkers treat the long forms as library options.
// RUN: not clang-linker-wrapper --host-triple=x86_64-w64-windows-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld.lld %t.o --library-path=%t.dir --library=foo \
// RUN:   -o %t.exe 2>&1 | FileCheck %s --check-prefix=GNU-LONG-EQ
// RUN: not clang-linker-wrapper --host-triple=x86_64-w64-windows-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld.lld %t.o --library-path %t.dir --library bar \
// RUN:   -o %t.exe 2>&1 | FileCheck %s --check-prefix=GNU-LONG-S

// GNU-LONG-EQ: error: unable to find library -lfoo
// GNU-LONG-S: error: unable to find library -lbar

// MSVC-only options are not options for GNU, so '-libpath:' is '-l ibpath:'.
// RUN: not clang-linker-wrapper --host-triple=x86_64-pc-windows-msvc --dry-run \
// RUN:   --linker-path=/usr/bin/ld.lld %t.o -libpath:%t.dir -o %t.exe 2>&1 \
// RUN:   | FileCheck %s --check-prefix=GNU-NO-LIBPATH

// GNU-NO-LIBPATH: error: unable to find library -libpath:

// '-fuse-ld=bfd' on an MSVC target produces a GNU-style line with no
// '--linker-flavor=', so '-l' and '-L' are library options.
// RUN: not clang-linker-wrapper --host-triple=x86_64-pc-windows-msvc --dry-run \
// RUN:   --linker-path=ld %t.o -L%t.dir -lfoo -o %t.exe 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MSVC-GNU-LD

// MSVC-GNU-LD: error: unable to find library -lfoo

// Device code in a library found with '-L' and '-l' is extracted.
// RUN: rm -rf %t.lib && mkdir %t.lib
// RUN: llvm-ar rcs %t.lib/libfoo.a %t.host.o
// RUN: clang-linker-wrapper --host-triple=x86_64-pc-windows-msvc --dry-run \
// RUN:   --linker-path=/usr/bin/ld.bfd -L%t.lib --whole-archive -lfoo \
// RUN:   --no-whole-archive -o %t.exe 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MSVC-GNU-LIB

// MSVC-GNU-LIB: clang{{.*}} --target=x86_64-unknown-linux-gnu {{.*}}.o -Wl,-Bsymbolic -shared -L {{.*}}.lib -Wl,--whole-archive -l foo -Wl,--no-whole-archive{{$}}
// MSVC-GNU-LIB: "/usr/bin/ld.bfd" -L {{.*}}.lib --whole-archive -l foo --no-whole-archive -o {{.*}}.exe {{.*}}.wrapper{{.*}}.o

// RUN: not clang-linker-wrapper --linker-flavor=bogus --dry-run %t.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BAD

// BAD: error: invalid linker flavor 'bogus'; expected 'gnu' or 'msvc'

// '--help' lists '-l', '-L' and '-o' only for the GNU flavor.
// RUN: clang-linker-wrapper --linker-flavor=msvc --help \
// RUN:   | FileCheck %s --check-prefix=MSVC-HELP
// RUN: clang-linker-wrapper --host-triple=x86_64-pc-windows-msvc --help \
// RUN:   | FileCheck %s --check-prefix=GNU-HELP

// MSVC-HELP: OPTIONS:
// MSVC-HELP-NOT: -L <dir>
// MSVC-HELP-NOT: -l <libname>
// MSVC-HELP-NOT: -o <path>
// GNU-HELP: -L <dir>
// GNU-HELP: -l <libname>
// GNU-HELP: -o <path>
