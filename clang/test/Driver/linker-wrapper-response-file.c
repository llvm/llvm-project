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
// RUN:   %t.dir/a.obj '-Wl,-rpath,\\server\share\x.lib' @%t.dir/filler.rsp 2>&1 \
// RUN:   | FileCheck %s \
// RUN:   --check-prefix=%if system-windows %{WINDOWS%} %else %{GNU%}

// The MSVC linker job starts with Windows quoting and the GNU one without, so
// check both.
// RUN: not %clang --target=x86_64-unknown-linux-gnu -fsycl -nostdlib -v \
// RUN:   %t.dir/a.obj '-Wl,-rpath,\\server\share\x.lib' @%t.dir/filler.rsp 2>&1 \
// RUN:   | FileCheck %s \
// RUN:   --check-prefix=%if system-windows %{WINDOWS%} %else %{GNU%}

// WINDOWS: clang-linker-wrapper{{.*}} "@
// WINDOWS-NEXT: Arguments passed via response file:
// WINDOWS-NEXT: -rpath "\\server\share\x.lib" -fillera

// GNU: clang-linker-wrapper{{.*}} "@
// GNU-NEXT: Arguments passed via response file:
// GNU-NEXT: "-rpath" "\\\\server\\share\\x.lib" "-fillera
