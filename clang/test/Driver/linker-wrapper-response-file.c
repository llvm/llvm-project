// When the offload link line is too long, the driver passes it to
// clang-linker-wrapper in a response file. The wrapper reads it by the host
// OS.
//   \\server\share\x.lib  ->  "\\server\share\x.lib"      (Windows)
//                         ->  "\\\\server\\share\\x.lib"  (GNU)

// RUN: rm -rf %t.dir && mkdir %t.dir
// RUN: touch %t.dir/a.obj
// An argument forces the response file on every host.
// RUN: %python -c "print('-Wl,-filler' + 'a' * 140000)" > %t.dir/filler.rsp

// The linker does not exist, so the link fails after '-v' prints the command.
// RUN: not %clang --target=x86_64-pc-windows-msvc -fsycl -fuse-ld=no-such-linker -v \
// RUN:   %t.dir/a.obj '-Wl,-defaultlib:\\server\share\x.lib' @%t.dir/filler.rsp 2>&1 \
// RUN:   | FileCheck %s \
// RUN:   --check-prefix=%if system-windows %{MSVC-WINHOST%} %else %{MSVC-LINUXHOST%}

// The MSVC linker job starts with Windows quoting and the GNU one without, so
// check both.
// RUN: not %clang --target=x86_64-unknown-linux-gnu -fsycl -nostdlib -v \
// RUN:   %t.dir/a.obj '-Wl,-rpath,\\server\share\x.lib' @%t.dir/filler.rsp 2>&1 \
// RUN:   | FileCheck %s \
// RUN:   --check-prefix=%if system-windows %{GNU-WINHOST%} %else %{GNU-LINUXHOST%}

// clang-cl passes linker arguments with '/link', and puts them before the
// input. The input is relative, so that it isn't read as a '/' option.
// RUN: %python -c "print('/link -filler' + 'a' * 140000)" > %t.dir/cl-filler.rsp
// RUN: cd %t.dir && not %clang_cl --target=x86_64-pc-windows-msvc -fsycl \
// RUN:   --rtlib=platform -fuse-ld=no-such-linker -v a.obj @%t.dir/cl-filler.rsp \
// RUN:   /link '-defaultlib:\\server\share\x.lib' 2>&1 \
// RUN:   | FileCheck %s \
// RUN:   --check-prefix=%if system-windows %{CL-WINHOST%} %else %{CL-LINUXHOST%}

// CL-WINHOST: clang-linker-wrapper{{.*}}@
// CL-WINHOST-NEXT: Arguments passed via response file:
// CL-WINHOST-NEXT: --linker-path={{.*}} "-defaultlib:\\server\share\x.lib" a.obj

// CL-LINUXHOST: clang-linker-wrapper{{.*}}@
// CL-LINUXHOST-NEXT: Arguments passed via response file:
// CL-LINUXHOST-NEXT: "--linker-path={{.*}} "-defaultlib:\\\\server\\share\\x.lib" "a.obj"

// MSVC-WINHOST: clang-linker-wrapper{{.*}}@
// MSVC-WINHOST-NEXT: Arguments passed via response file:
// MSVC-WINHOST-NEXT: "-defaultlib:\\server\share\x.lib" -fillera

// MSVC-LINUXHOST: clang-linker-wrapper{{.*}}@
// MSVC-LINUXHOST-NEXT: Arguments passed via response file:
// MSVC-LINUXHOST-NEXT: "-defaultlib:\\\\server\\share\\x.lib" "-fillera

// GNU-WINHOST: clang-linker-wrapper{{.*}}@
// GNU-WINHOST-NEXT: Arguments passed via response file:
// GNU-WINHOST-NEXT: -rpath "\\server\share\x.lib" -fillera

// GNU-LINUXHOST: clang-linker-wrapper{{.*}}@
// GNU-LINUXHOST-NEXT: Arguments passed via response file:
// GNU-LINUXHOST-NEXT: "-rpath" "\\\\server\\share\\x.lib" "-fillera
