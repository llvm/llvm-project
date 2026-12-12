# REQUIRES: x86
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %s -o %tmain.obj
# RUN: echo '.lcomm s, 0x7fffe000' | llvm-mc -filetype=obj -triple=x86_64-windows-msvc -o %t2gib.obj
# RUN: echo '.lcomm s, 0x7fffe001' | llvm-mc -filetype=obj -triple=x86_64-windows-msvc -o %t2gib_plus1.obj
# RUN: echo '.lcomm s, 0x40000000' | llvm-mc -filetype=obj -triple=x86_64-windows-msvc -o %t1gib_a.obj
# RUN: echo '.lcomm s, 0x40000000' | llvm-mc -filetype=obj -triple=x86_64-windows-msvc -o %t1gib_b.obj
# RUN: echo '.lcomm s, 0xffffffff' | llvm-mc -filetype=obj -triple=x86_64-windows-msvc -o %t4gib_minus1.obj

# Exactly 2 GiB (0x80000000) should succeed without warning even with /WX.
# RUN: lld-link -entry:main -nodefaultlib -WX %tmain.obj %t2gib.obj -out:%t2gib.exe 2>&1 | FileCheck %s --check-prefix=EMPTY --allow-empty
# RUN: llvm-readobj --file-headers %t2gib.exe | FileCheck %s --check-prefix=HEADER-2GIB

# Exceeding 2 GiB (0x80001000) warns by default, errors with /WX without
# writing the output file, and can be suppressed with /ignore:largeimage.
# RUN: lld-link -entry:main -nodefaultlib %tmain.obj %t2gib_plus1.obj -out:%t2gib_plus1.exe 2>&1 | FileCheck %s --check-prefix=WARN-2GIB
# RUN: llvm-readobj --file-headers %t2gib_plus1.exe | FileCheck %s --check-prefix=HEADER-2GIB-PLUS
# RUN: rm -f %t2gib_plus1_wx.exe
# RUN: not lld-link -entry:main -nodefaultlib -WX %tmain.obj %t2gib_plus1.obj -out:%t2gib_plus1_wx.exe 2>&1 | FileCheck %s --check-prefix=ERR-2GIB
# RUN: not test -f %t2gib_plus1_wx.exe
# RUN: lld-link -entry:main -nodefaultlib -WX -ignore:largeimage %tmain.obj %t2gib_plus1.obj -out:%t2gib_plus1_ign.exe 2>&1 | FileCheck %s --check-prefix=EMPTY --allow-empty

# Also applies to DLLs and combined inputs exceeding 2 GiB.
# RUN: lld-link -dll -noentry -nodefaultlib %tmain.obj %t1gib_a.obj %t1gib_b.obj -out:%t2gib_dll.dll 2>&1 | FileCheck %s --check-prefix=WARN-2GIB-DLL

# Also applies to 32-bit PE32 images.
# RUN: llvm-mc -filetype=obj -triple=i386-windows-msvc %s -o %tmain32.obj
# RUN: echo '.lcomm s, 0x7fffe001' | llvm-mc -filetype=obj -triple=i386-windows-msvc -o %t2gib32.obj
# RUN: not lld-link -entry:main -nodefaultlib -safeseh:no -WX %tmain32.obj %t2gib32.obj -out:%t2gib32.exe 2>&1 | FileCheck %s --check-prefix=ERR-2GIB

# Exceeding 4 GiB (UINT32_MAX) is always an error even with /ignore:largeimage.
# RUN: rm -f %t4gib.exe
# RUN: not lld-link -entry:main -nodefaultlib -ignore:largeimage %tmain.obj %t4gib_minus1.obj -out:%t4gib.exe 2>&1 | FileCheck %s --check-prefix=ERR-4GIB
# RUN: not test -f %t4gib.exe

# EMPTY-NOT: warning:
# EMPTY-NOT: error:
# HEADER-2GIB: SizeOfImage: 2147483648
# HEADER-2GIB-PLUS: SizeOfImage: 2147487744
# WARN-2GIB: warning: SizeOfImage (2147487744) exceeds 2 GiB (2147483648); image may not run on Windows [largeimage]
# ERR-2GIB: error: SizeOfImage (2147487744) exceeds 2 GiB (2147483648); image may not run on Windows [largeimage]
# WARN-2GIB-DLL: warning: SizeOfImage (2147491840) exceeds 2 GiB (2147483648); image may not run on Windows [largeimage]
# ERR-4GIB: error: SizeOfImage (4294975488) exceeds maximum allowable size (4294967295)

.globl main, _main
main:
_main:
	ret
