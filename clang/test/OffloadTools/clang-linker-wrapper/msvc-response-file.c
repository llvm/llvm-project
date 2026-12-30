// When the host link line is too long, the wrapper passes it to the linker in
// a response file. MSVC-style linkers read response files with Windows rules,
// so with '--linker-flavor=msvc' arguments are written like this:
//   \\server\share\tbb12.lib     ->  "\\server\share\tbb12.lib"
//   my file.lib                  ->  "my file.lib"
//   \\server\my share\           ->  "\\server\my share\\"
//   a"b.lib                      ->  "a\"b.lib"
//   $HOME.lib                    ->  $HOME.lib

// RUN: rm -rf %t.dir && mkdir %t.dir && cd %t.dir
// RUN: touch %t.o
// A long argument forces the response file.
// RUN: %python -c "print('-filler' + 'a' * 140000)" > %t.dir/filler.rsp

// The linker is missing, so the link fails; '--save-temps' keeps response.rsp.
// The wrapper looks for input files and '-libpath:' directories on disk, and a
// UNC path there would reach the network. So the UNC samples are values of
// options whose values the wrapper never looks up on disk: '-defaultlib:' and
// '-rpath'.
// RUN: not clang-linker-wrapper --host-triple=x86_64-pc-windows-msvc \
// RUN:   --save-temps --linker-flavor=msvc --linker-path=%t.dir/lld-link %t.o \
// RUN:   '-defaultlib:\\server\share\tbb12.lib' 'my file.lib' \
// RUN:   '-defaultlib:\\server\my share\' 'a"b.lib' '$HOME.lib' \
// RUN:   @%t.dir/filler.rsp
// RUN: FileCheck %s --check-prefix=MSVC --input-file=%t.dir/response.rsp

// MSVC: {{.*}}.o{{"?}} "-defaultlib:\\server\share\tbb12.lib" "my file.lib" "-defaultlib:\\server\my share\\" "a\"b.lib" $HOME.lib -filleraaa

// Other flavors keep POSIX quoting.
// RUN: not clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --save-temps --linker-flavor=gnu --linker-path=%t.dir/ld.lld %t.o \
// RUN:   '-rpath' '\\server\share\tbb12.lib' 'my file.lib' \
// RUN:   '-rpath' '\\server\my share\' 'a"b.lib' '$HOME.lib' \
// RUN:   @%t.dir/filler.rsp
// RUN: FileCheck %s --check-prefix=GNU --input-file=%t.dir/response.rsp

// GNU: "-rpath" "\\\\server\\share\\tbb12.lib" "my file.lib" "-rpath" "\\\\server\\my share\\" "a\"b.lib" "\$HOME.lib" "-filleraaa
