// The SYCL device backend consumes the saved frontend bitcode and writes a
// separate file. When embedding device code, package the backend's output.

// RUN: %clang -### -ccc-print-bindings --target=x86_64-unknown-linux-gnu \
// RUN:   -fsycl -save-temps -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEVICE,PACKAGE -DBACKEND_SUFFIX=bc
// RUN: %clang -### -ccc-print-bindings --target=x86_64-unknown-linux-gnu \
// RUN:   -fsycl -save-temps -c -emit-llvm %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEVICE,PACKAGE -DBACKEND_SUFFIX=tmp.bc
// RUN: %clang -### -ccc-print-bindings --target=x86_64-unknown-linux-gnu \
// RUN:   -fsycl -save-temps -S %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEVICE,PACKAGE -DBACKEND_SUFFIX=bc
// RUN: %clang -### -ccc-print-bindings --target=x86_64-unknown-linux-gnu \
// RUN:   -fsycl -save-temps -S -emit-llvm %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEVICE,PACKAGE -DBACKEND_SUFFIX=tmp.bc
// RUN: %clang -### -ccc-print-bindings --target=x86_64-unknown-linux-gnu \
// RUN:   -fsycl -fsycl-device-only -save-temps -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DEVICE -DBACKEND_SUFFIX=bc

//       DEVICE: "spirv64-unknown-unknown" - "clang", inputs: ["{{[^"]+\.ii}}"], output: "[[STEM:[^"]+]].frontend.bc"
//  DEVICE-NEXT: "spirv64-unknown-unknown" - "clang", inputs: ["[[STEM]].frontend.bc"], output: "[[STEM]].[[BACKEND_SUFFIX]]"
// PACKAGE-NEXT: "x86_64-unknown-linux-gnu" - "Offload::Packager", inputs: ["[[STEM]].[[BACKEND_SUFFIX]]"], output:
