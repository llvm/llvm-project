* RUN: not llvm-mc <%s --triple s390x-ibm-zos --filetype=obj -o /dev/null 2>&1 | \
* RUN:   FileCheck %s
* REQUIRES: systemz-registered-target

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
