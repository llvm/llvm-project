// Check for correct diagnostic graph printing
// 
// RUN: not %clang %s 2>&1 | FileCheck -check-prefix=CHECK %s

#define FOO BAR
#define BAR BAZ
#define BAZ foo

int FOO;
float FOO;

// CHECK: error: redefinition of 'foo' with a different type: 'float' vs 'int'
// CHECK-NEXT: {{^}} ┃     10 |
// CHECK-NEXT: {{^}} ┃        |
// CHECK-NEXT: {{^}} ┠─ {{.*}}note: expanded from macro 'FOO'
// CHECK-NEXT: {{^}} ┃      5 |
// CHECK-NEXT: {{^}} ┃        |
// CHECK-NEXT: {{^}} ┠─ {{.*}}note: expanded from macro 'BAR'
// CHECK-NEXT: {{^}} ┃      6 |
// CHECK-NEXT: {{^}} ┃        |
// CHECK-NEXT: {{^}} ┠─ {{.*}}note: expanded from macro 'BAZ'
// CHECK-NEXT: {{^}} ┃      7 |
// CHECK-NEXT: {{^}} ┃        |
// CHECK-NEXT: {{^}} ┡━ {{.*}}note: previous definition is here
// CHECK-NEXT: {{^}} │      9 |
// CHECK-NEXT: {{^}} │        |
// CHECK-NEXT: {{^}} ├─ {{.*}}note: expanded from macro 'FOO'
// CHECK-NEXT: {{^}} │      5 |
// CHECK-NEXT: {{^}} │        |
// CHECK-NEXT: {{^}} ├─ {{.*}}note: expanded from macro 'BAR'
// CHECK-NEXT: {{^}} │      6 |
// CHECK-NEXT: {{^}} │        |
// CHECK-NEXT: {{^}} └─ {{.*}}note: expanded from macro 'BAZ'
// CHECK-NEXT: {{^}}        7 |
// CHECK-NEXT: {{^}}          |