// RUN: rm -rf %t && split-file %s %t
// RUN: llvm-mc -filetype=obj -triple x86_64-pc-linux-gnu %t/eh.s -o - | llvm-readobj -S --sd - | FileCheck %s --check-prefix=EH
// RUN: llvm-mc -filetype=obj -triple x86_64-pc-linux-gnu %t/debug.s -o - | llvm-dwarfdump --debug-frame - | FileCheck %s --check-prefix=DEBUG

//--- eh.s
f:
        .cfi_startproc
        .cfi_signal_frame
        .cfi_endproc

g:
        .cfi_startproc
        .cfi_endproc

// EH:        Section {
// EH:          Name: .eh_frame
// EH-NEXT:     Type: SHT_X86_64_UNWIND
// EH-NEXT:     Flags [
// EH-NEXT:       SHF_ALLOC
// EH-NEXT:     ]
// EH-NEXT:     Address: 0x0
// EH-NEXT:     Offset: 0x40
// EH-NEXT:     Size: 88
// EH-NEXT:     Link: 0
// EH-NEXT:     Info: 0
// EH-NEXT:     AddressAlignment: 8
// EH-NEXT:     EntrySize: 0
// EH-NEXT:     SectionData (
// EH-NEXT:       0000: 14000000 00000000 017A5200 01781001  |.........zR..x..|
// EH-NEXT:       0010: 1B0C0708 90010000 10000000 1C000000  |................|
// EH-NEXT:       0020: 00000000 00000000 00000000 14000000  |................|
// EH-NEXT:       0030: 00000000 017A5253 00017810 011B0C07  |.....zRS..x.....|
// EH-NEXT:       0040: 08900100 10000000 1C000000 00000000  |................|
// EH-NEXT:       0050: 00000000 00000000                    |........|
// EH-NEXT:     )
// EH-NEXT:   }

//--- debug.s
        .cfi_sections .debug_frame
f:
        .cfi_startproc
        .cfi_signal_frame
        nop
        .cfi_endproc

g:
        .cfi_startproc
        .cfi_endproc

// DEBUG:      [[#%.8x,CIE0:]] {{.*}} CIE
// DEBUG:      Augmentation: ""
// DEBUG:      FDE cie=[[#%.8x,CIE0]] pc=00000001...00000001
// DEBUG:      [[#%.8x,CIE1:]] {{.*}} CIE
// DEBUG:      Augmentation: "S"
// DEBUG:      FDE cie=[[#%.8x,CIE1]] pc=00000000...00000001
