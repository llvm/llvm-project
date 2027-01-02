* RUN: not llvm-mc <%s --triple s390x-ibm-zos --filetype=obj -o /dev/null 2>&1 | \
* RUN:   FileCheck %s
* REQUIRES: systemz-registered-target

* Errors in the CSECT, EXTRN, WXTRN, ENTRY and END directives.

* Only CSECT takes a name (the name of the control section) in the name entry.
* The name entry of EXTRN, WXTRN, ENTRY and END is an optional sequence symbol;
* an ordinary symbol is an error.

* CHECK: [[#@LINE+1]]:1: error: the name entry of EXTRN must be empty or a sequence symbol
Name1    EXTRN A
* CHECK: [[#@LINE+1]]:1: error: the name entry of WXTRN must be empty or a sequence symbol
Name2    WXTRN B
* CHECK: [[#@LINE+1]]:1: error: the name entry of ENTRY must be empty or a sequence symbol
Name3    ENTRY C
* CHECK: [[#@LINE+1]]:1: error: the name entry of END must be empty or a sequence symbol
Name4    END

* Malformed EXTRN/WXTRN operand lists. The directive name is used in the
* diagnostics.

* CHECK: [[#@LINE+1]]:{{[0-9]+}}: error: expected symbol name in EXTRN
         EXTRN s1,
* CHECK: [[#@LINE+1]]:{{[0-9]+}}: error: expected symbol name in WXTRN
         WXTRN PART()
* CHECK: [[#@LINE+1]]:{{[0-9]+}}: error: expected ')' after PART symbol list
         EXTRN PART(s1,s2
* CHECK: [[#@LINE+1]]:{{[0-9]+}}: error: expected symbol name in EXTRN
         EXTRN PART(s1,)
* CHECK: [[#@LINE+1]]:{{[0-9]+}}: error: unexpected token in WXTRN directive
         WXTRN PART(s1)x
