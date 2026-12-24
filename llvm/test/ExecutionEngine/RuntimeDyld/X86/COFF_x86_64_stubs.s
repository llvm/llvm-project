# RUN: rm -rf %t && mkdir -p %t
# RUN: llvm-mc -triple=x86_64-pc-win32 -filetype=obj \
# RUN:   -o %t/COFF_x86_64_stubs.o %s
# RUN: llvm-rtdyld -triple=x86_64-pc-win32 -verify \
# RUN:   -target-addr-start=40960000000000 \
# RUN:   -dummy-extern external_func=0x7ff000002000 \
# RUN:   -dummy-extern __CxxFrameHandler3=0x7ff000001000 \
# RUN:   -check=%s %t/COFF_x86_64_stubs.o

# The .xdata handler field is an ADDR32NB relocation against an external
# symbol, so it points at a stub and must be relative to the image base of
# the remapped sections.

	.text
	.globl	f
	.p2align	4, 0x90
f:
.seh_proc f
.seh_handler __CxxFrameHandler3, @unwind, @except
	pushq	%rbp
	.seh_pushreg %rbp
	.seh_endprologue
# rtdyld-check: decode_operand(call_external, 0) = \
# rtdyld-check:   stub_addr(COFF_x86_64_stubs.o/.text, external_func) - \
# rtdyld-check:     next_pc(call_external)
# rtdyld-check: *{8}(stub_addr(COFF_x86_64_stubs.o/.text, external_func) + \
# rtdyld-check:     6) = external_func
call_external:
	callq	external_func
	popq	%rbp
	retq
	.seh_handlerdata
	.long	0
	.text
	.seh_endproc

# .text is mapped first, so its address is the image base.
# rtdyld-check: *{4}(section_addr(COFF_x86_64_stubs.o, .pdata) + 8) = \
# rtdyld-check:   section_addr(COFF_x86_64_stubs.o, .xdata) - \
# rtdyld-check:     section_addr(COFF_x86_64_stubs.o, .text)
# rtdyld-check: *{4}(section_addr(COFF_x86_64_stubs.o, .xdata) + 8) = \
# rtdyld-check:   stub_addr(COFF_x86_64_stubs.o/.xdata, __CxxFrameHandler3) - \
# rtdyld-check:     section_addr(COFF_x86_64_stubs.o, .text)
# rtdyld-check: *{8}(stub_addr(COFF_x86_64_stubs.o/.xdata, \
# rtdyld-check:              __CxxFrameHandler3) + 6) = __CxxFrameHandler3
