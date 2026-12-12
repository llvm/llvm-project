## Check the error messages reported when an instruction is not available
## because of missing features.

# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv68 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-HMX
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv71 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-V73
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv79 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-V81
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv79 %s 2>&1 | FileCheck %s --check-prefix=CHECK-PACKET
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv83 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-V85
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv81 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-V85-HLX
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv85 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-HLX
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv68 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-HVX
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv68 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-HVX-V69
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv71 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-HVX-V73
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv75 -mhvx-ieee-fp %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-HVX-V79
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv79 -mhvx %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-HVX-V81
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv68 -mhvx %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-HVX-IEEEFP
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv68 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-HVX-AND-IEEEFP
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv68 -mhvx-ieee-fp %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-HVX-HAVE-IEEEFP
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv68 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-HVX-ONLY
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv73 -mhvx %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-V73-IEEEFP
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv71 -mattr=-cabac %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-CABAC
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv73 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-CABAC
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv68 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-AUDIO
# RUN: not llvm-mc -triple=hexagon -filetype=asm -mv75 %s 2>&1 | FileCheck %s --check-prefix=CHECK-MISSING-MULTIPLE

# hmx
# CHECK-MISSING-HMX: error: instruction requires: -mhmx{{$}}
# CHECK-MISSING-HMX-NEXT: mxclracc.hf
mxclracc.hf

# v73
# CHECK-MISSING-V73: error: instruction requires: -mv73 or higher{{$}}
# CHECK-MISSING-V73-NEXT: jumprh r0
jumprh r0

# v81
# CHECK-MISSING-V81: error: instruction requires: -mv81 or higher{{$}}
# CHECK-MISSING-V81-NEXT: r2=tlbp(r1:0)
r2=tlbp(r1:0)

# v81 inside a packet
# CHECK-PACKET: :[[#@LINE+3]]:3: error: instruction requires: -mv81 or higher{{$}}
# CHECK-PACKET-NEXT: r3=tlbp(r1:0)
{
  r3=tlbp(r1:0)
}

# v85 is the latest version, so there is no "or higher".
# CHECK-MISSING-V85: error: instruction requires: -mv85{{$}}
# CHECK-MISSING-V85-NEXT: r0=atomw_add(r1,r2):aq
r0=atomw_add(r1,r2):aq

# hlx: version and extension both missing, then only the extension.
# CHECK-MISSING-V85-HLX: error: instruction requires: -mv85, -mhlx{{$}}
# CHECK-MISSING-V85-HLX-NEXT: l0.uh=max(l0.uh,l0.uh)
# CHECK-MISSING-HLX: error: instruction requires: -mhlx{{$}}
# CHECK-MISSING-HLX-NEXT: l0.uh=max(l0.uh,l0.uh)
l0.uh=max(l0.uh,l0.uh)

# hvx only
# CHECK-MISSING-HVX-ONLY: error: instruction requires: -mhvx{{$}}
# CHECK-MISSING-HVX-ONLY-NEXT: v0=vmem(r0)
v0=vmem(r0)

# hvx
# CHECK-MISSING-HVX: error: instruction requires: -mhvx, -mv60 or higher{{$}}
# CHECK-MISSING-HVX-NEXT: v1:0.uw=vzxt(v0.uh)
v1:0.uw=vzxt(v0.uh)

# hvxv69
# CHECK-MISSING-HVX-V69: error: instruction requires: -mhvx, -mv69 or higher{{$}}
# CHECK-MISSING-HVX-V69-NEXT: v2.ub=vasr(v1:0.uh,v0.ub):rnd:sat
v2.ub=vasr(v1:0.uh,v0.ub):rnd:sat

# hvxv73
# CHECK-MISSING-HVX-V73: error: instruction requires: -mhvx, -mv73 or higher{{$}}
# CHECK-MISSING-HVX-V73-NEXT: v2.hf=v0.h
v2.hf=v0.h

# hvxv79
# CHECK-MISSING-HVX-V79: error: instruction requires: -mhvx, -mv79 or higher{{$}}
# CHECK-MISSING-HVX-V79-NEXT: v1:0.hf=vsub(v0.f8,v0.f8)
v1:0.hf=vsub(v0.f8,v0.f8)

# hvxv81
# CHECK-MISSING-HVX-V81: error: instruction requires: -mhvx, -mv81 or higher{{$}}
# CHECK-MISSING-HVX-V81-NEXT: v2=valign4(v0,v0,r0)
v2=valign4(v0,v0,r0)

# hvx-ieee-fp
# CHECK-MISSING-HVX-IEEEFP: :[[#@LINE+6]]:1: error: instruction requires: -mhvx-ieee-fp{{$}}
# CHECK-MISSING-HVX-IEEEFP-NEXT: v0.sf=vmpy(v1.sf,v2.sf)
# CHECK-MISSING-HVX-AND-IEEEFP: :[[#@LINE+4]]:1: error: instruction requires: -mhvx-ieee-fp, -mhvx, -mv68 or higher{{$}}
# CHECK-MISSING-HVX-AND-IEEEFP-NEXT: v0.sf=vmpy(v1.sf,v2.sf)
# CHECK-MISSING-HVX-HAVE-IEEEFP: :[[#@LINE+2]]:1: error: instruction requires: -mhvx, -mv68 or higher{{$}}
# CHECK-MISSING-HVX-HAVE-IEEEFP-NEXT: v0.sf=vmpy(v1.sf,v2.sf)
v0.sf=vmpy(v1.sf,v2.sf)

# CHECK-MISSING-HVX-IEEEFP: :[[#@LINE+2]]:1: error: instruction requires: -mhvx-ieee-fp{{$}}
# CHECK-MISSING-HVX-IEEEFP-NEXT: v2.hf=vabs(v0.hf)
v2.hf=vabs(v0.hf)

# hvx-ieee-fp on v73
# CHECK-MISSING-V73-IEEEFP: :[[#@LINE+2]]:1: error: instruction requires: -mhvx-ieee-fp{{$}}
# CHECK-MISSING-V73-IEEEFP-NEXT: v0.bf=vcvt(v0.sf,v1.sf)
v0.bf=vcvt(v0.sf,v1.sf)

# cabac
# CHECK-MISSING-CABAC: :[[#@LINE+2]]:1: error: instruction requires: -mcabac{{$}}
# CHECK-MISSING-CABAC-NEXT: r1:0=decbin(r1:0,r3:2)
r1:0=decbin(r1:0,r3:2)
# CHECK-MISSING-CABAC: :[[#@LINE+2]]:1: error: instruction requires: -mcabac{{$}}
# CHECK-MISSING-CABAC-NEXT: r3:2=decbin(r1:0,r1:0)
r3:2=decbin(r1:0,r1:0)

# audio has no -m option, so the feature name is reported.
# CHECK-MISSING-AUDIO: error: instruction requires: audio{{$}}
# CHECK-MISSING-AUDIO-NEXT: r0=clip(r0,#1)
r0=clip(r0,#1)

# hvx, zreg
# CHECK-MISSING-MULTIPLE: error: instruction requires: -mhvx, -mv66 or higher, zreg{{$}}
# CHECK-MISSING-MULTIPLE-NEXT: v3:0.w=vrmpyz(v0.b,r0.b)
v3:0.w=vrmpyz(v0.b,r0.b)
