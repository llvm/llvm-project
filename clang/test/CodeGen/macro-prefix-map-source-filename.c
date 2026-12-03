// Check that the module's source file name is remapped like __FILE__.

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -fmacro-prefix-map=%S/=/new/ %s -o - | FileCheck %s
// RUN: %clang --target=x86_64-unknown-linux-gnu -S -emit-llvm -ffile-prefix-map=%S/=/new/ %s -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -flto=thin -emit-llvm-bc -fmacro-prefix-map=%S/=/new/ %s -o - | llvm-bcanalyzer -dump | FileCheck %s --check-prefix=BC

// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -emit-llvm -fmacro-prefix-map=%S/=/new/ %s -o - | FileCheck %s --check-prefix=CHECK-WINDOWS
// RUN: %clang --target=x86_64-pc-windows-msvc -S -emit-llvm -ffile-prefix-map=%S/=/new/ %s -o - | FileCheck %s --check-prefix=CHECK-WINDOWS
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -flto=thin -emit-llvm-bc -fmacro-prefix-map=%S/=/new/ %s -o - | llvm-bcanalyzer -dump | FileCheck %s --check-prefix=BC-WINDOWS

// CHECK: source_filename = "/new/macro-prefix-map-source-filename.c"
// CHECK-WINDOWS: source_filename = "\\new\\macro-prefix-map-source-filename.c"

// CHECK: @.str = {{.*}} c"/new/macro-prefix-map-source-filename.c\00"
// CHECK-WINDOWS: @"??_C@_0CI@BJLPLFHG@?2new?2macro?9prefix?9map?9source?9fil@" = {{.*}} c"\\new\\macro-prefix-map-source-filename.c\00"

// BC: <SOURCE_FILENAME {{.*}}/> record string = '/new/macro-prefix-map-source-filename.c'
// BC-WINDOWS: <SOURCE_FILENAME {{.*}}/> record string = '\new\macro-prefix-map-source-filename.c'

// BC: <CSTRING {{.*}}/> record string = '/new/macro-prefix-map-source-filename.c'
// BC-WINDOWS: <CSTRING {{.*}}/> record string = '\new\macro-prefix-map-source-filename.c'

const char *file = __FILE__;
