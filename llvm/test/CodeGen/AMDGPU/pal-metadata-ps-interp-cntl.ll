; RUN: split-file %s %t
; RUN: llc -mtriple=amdgpu11.00--amdpal < %t/pal-3.8.ll | FileCheck %s --check-prefix=PAL38
; RUN: llc -mtriple=amdgpu11.00--amdpal < %t/pal-3.9.ll | FileCheck %s --check-prefix=PAL39

; From PAL metadata 3.9, the PS input enables are emitted as the single
; .ps_interp_cntl integer instead of the .spi_ps_input_addr and
; .spi_ps_input_ena maps. .ps_interp_cntl takes the low 16 bits of
; PSInputAddr: InitialPSInputAddr 0x10009077 gives 0x9077.

; PAL38-LABEL: .graphics_registers:
; PAL38-NOT:     .ps_interp_cntl
; PAL38:         .spi_ps_input_addr:
; PAL38:         .spi_ps_input_ena:
; PAL38-NOT:     .ps_interp_cntl

; PAL39-LABEL: .graphics_registers:
; PAL39-NOT:     .spi_ps_input_{{addr|ena}}
; PAL39:         .ps_interp_cntl: 0x9077
; PAL39-NOT:     .spi_ps_input_{{addr|ena}}

;--- pal-3.8.ll
define dllexport amdgpu_ps void @ps_shader() #0 {
  ret void
}

attributes #0 = { "InitialPSInputAddr"="268472439" }

!amdgpu.pal.metadata.msgpack = !{!0}
!0 = !{!"\81\AEamdpal.version\92\03\08"}

;--- pal-3.9.ll
define dllexport amdgpu_ps void @ps_shader() #0 {
  ret void
}

attributes #0 = { "InitialPSInputAddr"="268472439" }

!amdgpu.pal.metadata.msgpack = !{!0}
!0 = !{!"\81\AEamdpal.version\92\03\09"}
