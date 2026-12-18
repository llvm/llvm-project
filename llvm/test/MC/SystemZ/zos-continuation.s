* RUN: llvm-mc -triple s390x-ibm-zos -show-encoding %s | FileCheck %s

* CHECK:      encoding: [0xa7,0x18,0x00,0x02]
* CHECK-NEXT: lhi 1,2
* CHECK-NEXT: * remark{{ *$}}
* CHECK-NEXT: encoding: [0xa7,0x28,0x00,0x03]
* CHECK-NEXT: lhi 2,3
* CHECK-NEXT: encoding: [0xa7,0x38,0x00,0x04]
* CHECK-NEXT: lhi 3,4
                                                                 lhi 1,X
               2
 lhi 2,3 remark                                                        X
                continued remark
 lhi 3,4
