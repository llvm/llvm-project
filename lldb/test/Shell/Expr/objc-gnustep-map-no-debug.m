// REQUIRES: objc-gnustep, python
//
// RUN: %build %S/Inputs/objc-gnustep-map-no-debug.m --compiler=clang --objc-gnustep \
// RUN:     --no-debug-info --mode=compile --output=%t-dict.o
// RUN: %build %s --compiler=clang --objc-gnustep --mode=compile --output=%t-main.o
// RUN: %build %t-dict.o %t-main.o --compiler=clang --objc-gnustep --mode=link --output=%t
// RUN: %lldb %inferior_abi -b -o "breakpoint set -p \"break [h]ere\" -X main" -o run \
// RUN:     -o "frame variable -d run-target dictionary" \
// RUN:     -o "script d = lldb.frame.FindVariable('dictionary', lldb.eDynamicCanRunTarget); pair = d.GetChildAtIndex(0); print('pair:', hex(pair.GetChildMemberWithName('key').GetValueAsUnsigned()), hex(pair.GetChildMemberWithName('value').GetValueAsUnsigned()))" \
// RUN:     -- %t | FileCheck %s

// CHECK: (GSDictionary *) dictionary = {{.*}} 1 key/value pair
// CHECK: {{^}}pair: 0x1234 0x5678

id make_dictionary(void);

int main() {
  id dictionary = make_dictionary();
  return dictionary == 0; // break here
}
