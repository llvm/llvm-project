# Architecture & Platform Information for Compiler Writers


:::{note}
This document is a work-in-progress.  Additions and clarifications are
welcome.
:::

## Hardware

### AArch64 & ARM

* [ARMv8-A Architecture Reference Manual](https://support.arm.com/documentation/ddi0487/latest) This document covers both AArch64 and ARM instructions

* [ARMv7-A Architecture Reference Manual](https://support.arm.com/documentation/ddi0406/latest) This has some useful info on what is supported by older architecture versions.

* [ARMv7-M Architecture Reference Manual](https://support.arm.com/documentation/ddi0403/latest) This covers the Thumb2-only microcontrollers

* [ARMv6-M Architecture Reference Manual](https://support.arm.com/documentation/ddi0419/latest) This covers the Thumb1-only microcontrollers

* [ARM C Language Extensions](https://support.arm.com/documentation/ihi0053/c/IHI0053C_acle_2_0.pdf)

* [ARM NEON Intrinsics Reference](https://support.arm.com/documentation/ihi0073/b/IHI0073B_arm_neon_intrinsics_ref.pdf)

* AArch32 [ABI Addenda and Errata](https://support.arm.com/documentation/ihi0045/d/IHI0045D_ABI_addenda.pdf)

* [Cortex-A57 Software Optimization Guide](https://support.arm.com/documentation/uan0015/b/Cortex_A57_Software_Optimization_Guide_external.pdf)

* [Run-time ABI for the ARM Architecture](https://support.arm.com/documentation/ihi0043/d/IHI0043D_rtabi.pdf) This documents the `__aeabi_*` helper functions.

### Itanium (ia64)

* [Itanium documentation](https://web.archive.org/web/20090203024032/http://developer.intel.com/design/itanium2/documentation.htm)

### Lanai

* [Lanai Instruction Set Architecture](http://g.co/lanai/isa)


### MIPS

* [MIPS Processor Architecture](https://mips.com/products/)

* [MIPS 64-bit ELF Object File Specification](https://web.archive.org/web/20220930052645/https://www.linux-mips.org/pub/linux/mips/doc/ABI/elf64-2.4.pdf)

### PowerPC

#### IBM - Official manuals and docs

* [Power Instruction Set Architecture, Version 3.0B](https://openpowerfoundation.org/?resource_lib=power-isa-version-3-0)

* [POWER9 Processor User's Manual](https://openpowerfoundation.org/?resource_lib=power9-processor-users-manual)

* [Power Instruction Set Architecture, Version 2.07B](https://openpowerfoundation.org/?resource_lib=ibm-power-isa-version-2-07-b)

* [POWER8 Processor User's Manual](https://openpowerfoundation.org/?resource_lib=power8-processor-users-manual)

* [Power Instruction Set Architecture, Versions 2.03 through 2.06 (Internet Archive)](https://web.archive.org/web/20121124005736/https://www.power.org/technology-introduction/standards-specifications)

* [IBM AIX 7.2 POWER Assembly Reference](https://www.ibm.com/docs/en/aix/7.2.0?topic=aix-assembler-language-reference)

* [IBM AIX/5L for POWER Assembly Reference](https://web.archive.org/web/20220522071130/http://publibn.boulder.ibm.com/doc_link/en_US/a_doc_lib/aixassem/alangref/alangreftfrm.htm)

#### Embedded PowerPC Processors manuals and docs

* [Book E: Enhanced PowerPC Architecture](https://web.archive.org/web/20260829174221/https://www.nxp.com/docs/en/user-guide/BOOK_EUM.pdf)

* [EREF: A Programmer's Reference Manual for Freescale Embedded Processors (EREFRM)](https://web.archive.org/web/20230527015715/https://www.nxp.com/files-static/32bit/doc/ref_manual/EREF_RM.pdf)

* [Signal Processing Engine (SPE) Programming Environments Manual: A Supplement to the EREF](https://web.archive.org/web/20260825074455/https://www.nxp.com/docs/en/reference-manual/SPEPEM.pdf)

* [Variable-Length Encoding (VLE) Programming Environments Manual: A Supplement to the EREF](https://web.archive.org/web/20260825074455/https://www.nxp.com/docs/en/reference-manual/VLEPEM.pdf)

#### Other documents, collections, notes

* [PowerPC Compiler Writer's Guide](https://cr.yp.to/2005-590/powerpc-cwg.pdf)
* [Intro to PowerPC Architecture](https://web.archive.org/web/20130527094856/http://www.ibm.com/developerworks/linux/library/l-powarch/)
* [Various IBM specifications and white papers](https://www.ibm.com/products/power/resources)
* [PowerPC ABI documents](https://web.archive.org/web/20171024053607/http://penguinppc.org/dev/)
* [PowerPC64 alignment of long doubles (from GCC)](https://gcc.gnu.org/legacy-ml/gcc-patches/2003-09/msg00997.html)
* [Long branch stubs for powerpc64-linux (from binutils)](https://sourceware.org/legacy-ml/binutils/2002-04/msg00573.html)

### AMDGPU

Refer to {doc}`AMDGPUUsage` for additional documentation.

### RISC-V
* [RISC-V User-Level ISA Specification](https://riscv.org/specifications/ratified/)

### C-SKY
* [C-SKY Architecture User Guide](https://github.com/c-sky/csky-doc/blob/master/CSKY%20Architecture%20user_guide.pdf)
* [C-SKY V2 ABI](https://github.com/c-sky/csky-doc/blob/master/C-SKY_V2_CPU_Applications_Binary_Interface_Standards_Manual.pdf)

### LoongArch
* [LoongArch Reference Manual - Volume 1: Basic Architecture](https://loongson.github.io/LoongArch-Documentation/LoongArch-Vol1-EN.html)
* [LoongArch ELF ABI specification](https://loongson.github.io/LoongArch-Documentation/LoongArch-ELF-ABI-EN.html)

### SPARC

* [SPARC standards](https://sparc.org/technical-documents/specifications/)
* [SPARC V9 ABI](https://sparc.org/technical-documents/specifications/#SCD)
* [SPARC V8 ABI](https://web.archive.org/web/20130617061712/http://sparc.org/standards/psABI3rd.pdf)

### SystemZ

* [z/Architecture Principles of Operation (registration required, free sign-up)](https://www.ibm.com/support/pages/zarchitecture-principles-operation)

### VE

* [NEC SX-Aurora TSUBASA ISA Guide](https://sxauroratsubasa.sakura.ne.jp/documents/guide/pdfs/Aurora_ISA_guide.pdf)
* [NEC SX-Aurora TSUBASA manuals and documentation](https://sxauroratsubasa.sakura.ne.jp/documentation/)

### X86

* [AMD processor manuals](https://www.amd.com/en/search/documentation/hub.html)
* [Intel 64 and IA-32 manuals](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
* [Intel Itanium documentation](https://web.archive.org/web/20090203024032/http://developer.intel.com/design/itanium2/documentation.htm)
* [X86 and X86-64 SysV psABI](https://github.com/hjl-tools/x86-psABI/wiki/X86-psABI)
* [Calling conventions for different C++ compilers and operating systems](https://www.agner.org/optimize/calling_conventions.pdf)

### XCore

* [The XMOS XS1 Architecture (ISA)](https://www.xmos.com/download/The-XMOS-XS1-Architecture%281.0%29.pdf/)
* [The XMOS XS2 Architecture (ISA)](https://www.xmos.com/download/xCORE-200:-The-XMOS-XS2-Architecture-%28ISA%29%281.1%29.pdf/)
* [Tools Development Guide (includes ABI)](https://www.xmos.com/download/Tools-Development-Guide%282.1%29.pdf/)

### Hexagon

* [Hexagon Programmer's Reference Manuals and Hexagon ABI Specification (registration required, free sign-up)](https://www.qualcomm.com/developer/software/hexagon-npu-sdk)

### Other relevant lists

* [GCC reading list](https://gcc.gnu.org/readings.html)

## ABI

* [System V Application Binary Interface](https://www.sco.com/developers/gabi/latest/contents.html)
* [Itanium C++ ABI](https://itanium-cxx-abi.github.io/cxx-abi/) (This is used for all non-Windows targets.)

### Linux

* [Linux extensions to gabi](https://github.com/hjl-tools/linux-abi/wiki/Linux-Extensions-to-gABI)
* [64-Bit ELF V2 ABI Specification: Power Architecture](https://openpowerfoundation.org/?resource_lib=64-bit-elf-v2-abi-specification-power-architecture)

* [OpenPOWER ELFv2 Errata: ELFv2 ABI Version 1.4](https://openpowerfoundation.org/?resource_lib=openpower-elfv2-errata-elfv2-abi-version-1-4)
* [PowerPC 64-bit ELF ABI Supplement](https://www.linuxbase.org/spec/ELF/ppc64/)
* [Procedure Call Standard for the AArch64 Architecture](https://support.arm.com/documentation/ihi0055/a/IHI0055A_aapcs64.pdf)
* [Procedure Call Standard for the ARM Architecture](https://support.arm.com/documentation/ihi0042/latest)
* [ELF for the ARM Architecture](https://support.arm.com/documentation/ihi0044/e/IHI0044E_aaelf.pdf)
* [ELF for the ARM 64-bit Architecture (AArch64)](https://support.arm.com/documentation/ihi0056/a/IHI0056A_aaelf64.pdf)
* [System z ELF ABI Supplement](https://legacy.redhat.com/pub/redhat/linux/7.1/es/os/s390x/doc/lzsabi0.pdf)

### macOS

* [Mach-O Runtime Architecture](https://web.archive.org/web/20090601234829/http://developer.apple.com/DOCUMENTATION/DARWIN/RuntimeArchitecture-date.html)
* [Notes on Mach-O ABI](http://www.unsanity.org/archives/000044.php)
* [ARM64 Function Calling Conventions](https://developer.apple.com/documentation/xcode/writing-arm64-code-for-apple-platforms)

### Windows

* [Microsoft PE/COFF Specification](https://learn.microsoft.com/en-us/windows/win32/debug/pe-format)
* [ARM64 exception handling](https://learn.microsoft.com/en-us/cpp/build/arm64-exception-handling)
* [ARM exception handling](https://learn.microsoft.com/en-us/cpp/build/arm-exception-handling)
* [Overview of ARM64 ABI conventions](https://learn.microsoft.com/en-us/cpp/build/arm64-windows-abi-conventions)
* [Overview of ARM32 ABI Conventions](https://learn.microsoft.com/en-us/cpp/build/overview-of-arm-abi-conventions)

## NVPTX

* [CUDA Documentation](https://docs.nvidia.com/cuda/index.html) includes the PTX
  ISA and Driver API documentation

## SPIR-V

* [SPIR-V documentation](https://registry.khronos.org/SPIR-V/)

## Miscellaneous Resources

* [Executable File Formats](https://wiki.osdev.org/Category:Executable_Formats)
  has a list of various executable file formats.

* [GCC prefetch project](https://gcc.gnu.org/projects/prefetch.html) page has a
  good survey of the prefetching capabilities of a variety of modern
  processors.
