// When the link line is too long, the driver passes it to the linker in a
// response file. link.exe and lld-link read it with Windows rules, so:
//   \\server\share\x.lib         ->  "\\server\share\x.lib"
//   my file.lib                  ->  "my file.lib"
//   -libpath:\\server\my share\  ->  "-libpath:\\server\my share\\"
//   a"b.lib                      ->  "a\"b.lib"

// RUN: rm -rf %t.dir && mkdir %t.dir
// RUN: touch %t.dir/a.obj
// An argument forces the response file on every host.
// RUN: %python -c "print('-Wl,-filler' + 'a' * 140000)" > %t.dir/filler.rsp

// The linker does not exist, so the link fails after '-v' prints the command.
// RUN: not %clang --target=x86_64-pc-windows-msvc -fuse-ld=no-such-linker -v \
// RUN:   %t.dir/a.obj '-Wl,\\server\share\x.lib' '-Wl,my file.lib' \
// RUN:   '-Wl,-libpath:\\server\my share\' '-Wl,a"b.lib' @%t.dir/filler.rsp \
// RUN:   2>&1 | FileCheck %s --check-prefix=MSVC

// UEFI links with lld-link.
// RUN: not %clang --target=x86_64-unknown-uefi -fuse-ld=no-such-linker -v \
// RUN:   %t.dir/a.obj '-Wl,\\server\share\x.lib' '-Wl,my file.lib' \
// RUN:   '-Wl,-libpath:\\server\my share\' '-Wl,a"b.lib' @%t.dir/filler.rsp \
// RUN:   2>&1 | FileCheck %s --check-prefix=MSVC

// MSVC: Arguments passed via response file:
// MSVC: a.obj{{"?}} "\\server\share\x.lib" "my file.lib" "-libpath:\\server\my share\\" "a\"b.lib" -fillera
// MSVC: (end of response file)

// clang-cl passes linker arguments with '/link', and puts them before the
// input. The input is relative, so that it isn't read as a '/' option.
// RUN: %python -c "print('/link -filler' + 'a' * 140000)" > %t.dir/cl-filler.rsp
// RUN: cd %t.dir && not %clang_cl --target=x86_64-pc-windows-msvc \
// RUN:   --rtlib=platform -fuse-ld=no-such-linker -v a.obj @%t.dir/cl-filler.rsp \
// RUN:   /link '\\server\share\x.lib' 'my file.lib' \
// RUN:   '-libpath:\\server\my share\' 'a"b.lib' 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CL

// CL: Arguments passed via response file:
// CL: -fillera{{a*}} "\\server\share\x.lib" "my file.lib" "-libpath:\\server\my share\\" "a\"b.lib" a.obj
// CL: (end of response file)

// GNU-style linkers keep POSIX quoting.
// RUN: not %clang --target=x86_64-unknown-linux-gnu -nostdlib -v %t.dir/a.obj \
// RUN:   '-Wl,\\server\share\x.lib' @%t.dir/filler.rsp 2>&1 \
// RUN:   | FileCheck %s --check-prefix=GNU

// GNU: Arguments passed via response file:
// GNU: "\\\\server\\share\\x.lib" "-fillera
