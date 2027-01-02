* RUN: llvm-mc <%s --triple s390x-ibm-zos --filetype=obj -o - | \
* RUN:   od -Ax -tx1 -v | FileCheck --ignore-case %s
* REQUIRES: systemz-registered-target

* A CSECT without a name, or with a sequence symbol in the name field, starts
* or continues the unnamed control section. All of the CSECT statements below
* refer to the same SD, which has an empty name and no label.

* The SD for the unnamed control section (ESDID 3, name length 0). The root SD
* #C (ESDID 1) and its ED (ESDID 2) come first.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 00 00 00 00 03 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00

* The C_CODE64 ED owned by the unnamed SD (ESDID 4, parent ESDID 3).
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 03 00 00 01 00 00 00 04 00 00 00 03 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 80 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 04 00 08
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 03 00 00 00 00 08 c3 6d c3 d6 c4 c5 f6 f4

* There is no further SD or ED: the record after the ED is the end record
* (prefix 03, type 4).
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 03 40

         CSECT    This is a remark
.SEQ     CSECT    This is a remark
         CSECT
         END
