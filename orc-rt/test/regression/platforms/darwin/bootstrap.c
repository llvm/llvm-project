// Check that llvm-jitlink's Darwin platform can be set up against the runtime,
// and can run a trivial program.
//
// Stresses: the controller interface calls that DarwinPlatform makes while
// bootstrapping (currently LoaderEngine creation and dlfcn adapter attachment),
// whose wrapper names and signatures must match between the controller and the
// runtime.
//
// Tested at -O0 only: the program is trivial, and this checks platform setup
// rather than any construct that optimization could change.
//
// RUN: %{cc} -O0 -c -o %t.o %s
// RUN: %{obj-jit} %{jit-platform} -show-jit-result %t.o | FileCheck %s

// CHECK: JIT result: 0

int main(void) { return 0; }
