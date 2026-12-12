// REQUIRES: x86-registered-target

// The flattened cc1 command line is stored in the LF_BUILDINFO record. When it
// exceeds the LF_STRING_ID record size limit, it is split across LF_STRING_ID
// substrings linked by an LF_SUBSTR_LIST (matching MSVC). Splits happen on
// argument boundaries, so each prefix substring ends with the space separating
// two arguments.

// RUN: %clang_cl -gcodeview-command-line --target=x86_64-windows-msvc /c /Z7 /Fo%t.short.obj -- %s
// RUN: llvm-pdbutil dump --types %t.short.obj | FileCheck %s --check-prefix=SHORT

// RUN: %python -c "open(r'%t.rsp','w').write(' '.join('-Xclang -Iinclude_path_' + str(i) for i in range(7000)))"
// RUN: %clang_cl -gcodeview-command-line --target=x86_64-windows-msvc /c /Z7 /Fo%t.long.obj @%t.rsp -- %s
// RUN: llvm-pdbutil dump --types %t.long.obj | FileCheck %s --check-prefix=LONG

// SHORT-NOT:  LF_SUBSTR_LIST
// SHORT:      0x[[CMDLINE:.+]] | LF_STRING_ID [size = {{.+}}] ID: <no type>, String: "-cc1"
// SHORT-NOT:  LF_SUBSTR_LIST
// SHORT:      LF_BUILDINFO
// SHORT-NEXT:   0x{{.+}}: `{{.*}}`
// SHORT-NEXT:   0x{{.+}}: `{{.*}}`
// SHORT-NEXT:   0x{{.+}}: `{{.*}}`
// SHORT-NEXT:   0x{{.+}}: ``
// SHORT-NEXT:   0x[[CMDLINE]]: `"-cc1"

// LONG:      0x[[PART1:.+]] | LF_STRING_ID [size = {{.+}}] ID: <no type>, String: "-cc1"{{.*}}" {{$}}
// LONG:      0x[[PART2:.+]] | LF_STRING_ID [size = {{.+}}] ID: <no type>, String: "{{.*}}" {{$}}
// LONG:      0x[[LIST:.+]] | LF_SUBSTR_LIST [size = {{.+}}]
// LONG-NEXT:   0x[[PART1]]: `"-cc1"
// LONG-NEXT:   0x[[PART2]]: `"
// LONG:      0x[[ROOT:.+]] | LF_STRING_ID [size = {{.+}}] ID: 0x[[LIST]], String: "
// LONG:      LF_BUILDINFO
// LONG-NEXT:   0x{{.+}}: `{{.*}}`
// LONG-NEXT:   0x{{.+}}: `{{.*}}`
// LONG-NEXT:   0x{{.+}}: `{{.*}}`
// LONG-NEXT:   0x{{.+}}: ``
// LONG-NEXT:   0x[[ROOT]]: `"

int main(void) { return 0; }
