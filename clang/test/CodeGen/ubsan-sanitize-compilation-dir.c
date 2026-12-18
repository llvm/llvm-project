// RUN: rm -rf %t && mkdir -p %t/dir/sub %t/dir/other %t/directory
// RUN: cp %s %t/dir/sub/test.c
// RUN: cp %s %t/directory/test.c

// RUN: %clang_cc1 -triple=x86_64-linux-gnu -emit-llvm -fsanitize=unreachable %t/dir/sub/test.c -o - | FileCheck --check-prefix=DEFAULT %s
// RUN: %clang_cc1 -triple=x86_64-linux-gnu -emit-llvm -fsanitize=unreachable -fsanitize-compilation-dir=%t/dir %t/dir/sub/test.c -o - | FileCheck --check-prefix=STRIPPED %s
// RUN: %clang_cc1 -triple=x86_64-linux-gnu -emit-llvm -fsanitize=unreachable -fsanitize-compilation-dir=%t/dir/ %t/dir/sub/test.c -o - | FileCheck --check-prefix=STRIPPED %s
// RUN: %clang_cc1 -triple=x86_64-linux-gnu -emit-llvm -fsanitize=unreachable -fsanitize-compilation-dir=%t/dir/sub/.. %t/dir/sub/test.c -o - | FileCheck --check-prefix=STRIPPED %s
// RUN: %clang_cc1 -triple=x86_64-linux-gnu -emit-llvm -fsanitize=unreachable -fsanitize-compilation-dir=%t/dir %t/dir/other/../sub/test.c -o - | FileCheck --check-prefix=STRIPPED %s

// A relative directory is resolved against the working directory.
// RUN: cd %t/dir && %clang_cc1 -triple=x86_64-linux-gnu -emit-llvm -fsanitize=unreachable -fsanitize-compilation-dir=. %t/dir/sub/test.c -o - | FileCheck --check-prefix=STRIPPED %s

// The driver uses the working directory by default.
// RUN: cd %t/dir && %clang --target=x86_64-linux-gnu -S -emit-llvm -fsanitize=unreachable %t/dir/sub/test.c -o - | FileCheck --check-prefix=STRIPPED %s

// Only whole path components match.
// RUN: %clang_cc1 -triple=x86_64-linux-gnu -emit-llvm -fsanitize=unreachable -fsanitize-compilation-dir=%t/dir %t/directory/test.c -o - | FileCheck --check-prefix=PARTIAL %s

// A relative filename is left unchanged.
// RUN: cd %t/dir && %clang_cc1 -triple=x86_64-linux-gnu -emit-llvm -fsanitize=unreachable -fsanitize-compilation-dir=%t/dir/sub sub/test.c -o - | FileCheck --check-prefix=RELATIVE %s

// -fsanitize-undefined-strip-path-components= applies to the relative name.
// RUN: %clang_cc1 -triple=x86_64-linux-gnu -emit-llvm -fsanitize=unreachable -fsanitize-compilation-dir=%t/dir -fsanitize-undefined-strip-path-components=1 %t/dir/sub/test.c -o - | FileCheck --check-prefix=STRIP-ONE %s

// DEFAULT: @.src = private unnamed_addr constant [{{.*}} x i8] c"{{.+}}sub{{/|\\\\}}test.c\00"
// STRIPPED: @.src = private unnamed_addr constant [{{.*}} x i8] c"sub{{/|\\\\}}test.c\00"
// PARTIAL: @.src = private unnamed_addr constant [{{.*}} x i8] c"{{.+}}directory{{/|\\\\}}test.c\00"
// RELATIVE: @.src = private unnamed_addr constant [{{.*}} x i8] c"sub{{/|\\\\}}test.c\00"
// STRIP-ONE: @.src = private unnamed_addr constant [{{.*}} x i8] c"test.c\00"
void f(void) {
  __builtin_unreachable();
}
