// Check that the module's source file name is remapped like __FILE__.

// RUN: %clang_cc1 -triple x86_64-linux-gnu -emit-llvm -fmacro-prefix-map=%S/=/new/ %s -o - | FileCheck %s
// RUN: %clang --target=x86_64-linux-gnu -S -emit-llvm -ffile-prefix-map=%S/=/new/ %s -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-linux-gnu -flto=thin -emit-llvm-bc -fmacro-prefix-map=%S/=/new/ %s -o - | llvm-bcanalyzer -dump | FileCheck %s --check-prefix=BC

// CHECK: source_filename = "/new/macro-prefix-map-source-filename.c"
// CHECK: @.str = {{.*}} c"/new/macro-prefix-map-source-filename.c\00"

// BC: <SOURCE_FILENAME {{.*}}/> record string = '/new/macro-prefix-map-source-filename.c'

const char *file = __FILE__;
