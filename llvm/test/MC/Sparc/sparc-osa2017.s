! RUN: not llvm-mc %s -triple=sparcv9 -show-encoding 2>&1 | FileCheck %s --check-prefixes=NO-OSA2017 --implicit-check-not=error:
! RUN: llvm-mc %s -triple=sparcv9 -mattr=+osa2017,+onaddsub,+onmul,+ondiv,+dictunp,+fpcmpshl,+rle,+sha3 -show-encoding | FileCheck %s --check-prefixes=OSA2017

!! OSA 2017 (SPARC M8) instructions.

!! OSA 2017 instructions.
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpsll64x %f32, %f34, %f36 ! encoding: [0x8b,0xb0,0x60,0xc3]
fpsll64x %f32, %f34, %f36
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpsra64x %f38, %f40, %f42 ! encoding: [0x97,0xb1,0xe1,0xe9]
fpsra64x %f38, %f40, %f42
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpsrl64x %f44, %f48, %f50 ! encoding: [0xa7,0xb3,0x60,0xf1]
fpsrl64x %f44, %f48, %f50
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: revbitsb %g1, %g2 ! encoding: [0x85,0xb0,0x43,0xc0]
revbitsb %g1, %g2
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: revbytesh %g3, %g4 ! encoding: [0x89,0xb0,0xc3,0xc1]
revbytesh %g3, %g4
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: revbytesw %g5, %g6 ! encoding: [0x8d,0xb1,0x43,0xc2]
revbytesw %g5, %g6
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: revbytesx %g2, %g4 ! encoding: [0x89,0xb0,0x83,0xc3]
revbytesx %g2, %g4
! NO-OSA2017: :[[#@LINE+2]]:5: error: invalid register name
! OSA2017: rd %asr13, %g2 ! encoding: [0x85,0x43,0x40,0x00]
rd %entropy, %g2

!! Misaligned loads and stores.
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmsh [%g1], %g2 ! encoding: [0xc5,0x88,0x00,0x01]
ldmsh [%g0+%g1], %g2
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmsh [%g1], %g3 ! encoding: [0xc7,0x88,0x40,0x00]
ldmsh [%g1], %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmsh [%g1+102], %g3 ! encoding: [0xc7,0x88,0x60,0x66]
ldmsh [%g1+102], %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmsh [102], %g3 ! encoding: [0xc7,0x88,0x20,0x66]
ldmsh [102], %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmuh [%g1], %g2 ! encoding: [0xc5,0x88,0x04,0x01]
ldmuh [%g0+%g1], %g2
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmuh [%g1+102], %g3 ! encoding: [0xc7,0x88,0x64,0x66]
ldmuh [%g1+102], %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmsw [%g1], %g3 ! encoding: [0xc7,0x88,0x48,0x00]
ldmsw [%g1], %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmuw [%g1+102], %g3 ! encoding: [0xc7,0x88,0x6c,0x66]
ldmuw [%g1+102], %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmx [%g1], %g2 ! encoding: [0xc5,0x88,0x14,0x01]
ldmx [%g0+%g1], %g2
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmx [%g1+102], %g3 ! encoding: [0xc7,0x88,0x74,0x66]
ldmux [%g1+102], %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmsha [%g1+%g2] %asi, %g3 ! encoding: [0xc7,0x88,0x42,0x02]
ldmsha [%g1+%g2] %asi, %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmsha [%g1] %asi, %g2 ! encoding: [0xc5,0x88,0x42,0x00]
ldmsha [%g1] %asi, %g2
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmuha [%g1+%g2] %asi, %g3 ! encoding: [0xc7,0x88,0x46,0x02]
ldmuha [%g1+%g2] %asi, %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmswa [%g1] %asi, %g2 ! encoding: [0xc5,0x88,0x4a,0x00]
ldmswa [%g1] %asi, %g2
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmuwa [%g1+%g2] %asi, %g3 ! encoding: [0xc7,0x88,0x4e,0x02]
ldmuwa [%g1+%g2] %asi, %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmxa [%g1] %asi, %g2 ! encoding: [0xc5,0x88,0x56,0x00]
ldmxa [%g1] %asi, %g2
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmxa [%g1] %asi, %g2 ! encoding: [0xc5,0x88,0x56,0x00]
ldmuxa [%g1] %asi, %g2
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmh %g2, [%g1] ! encoding: [0xc5,0xa8,0x04,0x01]
stmh %g2, [%g0+%g1]
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmh %g3, [%g1] ! encoding: [0xc7,0xa8,0x44,0x00]
stmh %g3, [%g1]
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmh %g3, [%g1+102] ! encoding: [0xc7,0xa8,0x64,0x66]
stmh %g3, [%g1+102]
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmh %g3, [102] ! encoding: [0xc7,0xa8,0x24,0x66]
stmh %g3, [102]
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmw %g3, [%g1+102] ! encoding: [0xc7,0xa8,0x6c,0x66]
stmw %g3, [%g1+102]
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmx %g3, [102] ! encoding: [0xc7,0xa8,0x34,0x66]
stmx %g3, [102]
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmha %g2, [%g1] %asi ! encoding: [0xc5,0xa8,0x06,0x01]
stmha %g2, [%g0+%g1] %asi
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmwa %g3, [%g1] %asi ! encoding: [0xc7,0xa8,0x4e,0x00]
stmwa %g3, [%g1] %asi
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmxa %g2, [%g1] %asi ! encoding: [0xc5,0xa8,0x16,0x01]
stmxa %g2, [%g0+%g1] %asi
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmfs [%g1], %f1 ! encoding: [0xc3,0x88,0x18,0x01]
ldmfs [%g0+%g1], %f1
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmfs [%g1+102], %f1 ! encoding: [0xc3,0x88,0x78,0x66]
ldmfs [%g1+102], %f1
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmfd [%g1], %f32 ! encoding: [0xc3,0x88,0x5c,0x00]
ldmfd [%g1], %f32
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmfd [102], %f32 ! encoding: [0xc3,0x88,0x3c,0x66]
ldmfd [102], %f32
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmfsa [%g1] %asi, %f1 ! encoding: [0xc3,0x88,0x1a,0x01]
ldmfsa [%g0+%g1] %asi, %f1
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmfda [%g1] %asi, %f32 ! encoding: [0xc3,0x88,0x5e,0x00]
ldmfda [%g1] %asi, %f32
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmfs %f1, [%g1] ! encoding: [0xc3,0xa8,0x18,0x01]
stmfs %f1, [%g0+%g1]
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmfs %f1, [%g1+102] ! encoding: [0xc3,0xa8,0x78,0x66]
stmfs %f1, [%g1+102]
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmfd %f32, [%g1] ! encoding: [0xc3,0xa8,0x5c,0x00]
stmfd %f32, [%g1]
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmfd %f32, [102] ! encoding: [0xc3,0xa8,0x3c,0x66]
stmfd %f32, [102]
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmfsa %f1, [%g1] %asi ! encoding: [0xc3,0xa8,0x5a,0x00]
stmfsa %f1, [%g1] %asi
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmfda %f32, [%g1] %asi ! encoding: [0xc3,0xa8,0x1e,0x01]
stmfda %f32, [%g0+%g1] %asi
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ldmsh [%g1+-512], %g3 ! encoding: [0xc7,0x88,0x62,0x00]
ldmsh [%g1-512], %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: stmx %g3, [%g1+511] ! encoding: [0xc7,0xa8,0x75,0xff]
stmx %g3, [%g1+511]

!! Dictionary unpack.
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: dictunpack %f32, 10, %f34 ! encoding: [0x87,0xb0,0x43,0x8a]
dictunpack %f32, 0xa, %f34

!! Partitioned compares with a shifted result.
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpule8shl %f32, %f48, 0, %g1 ! encoding: [0x83,0xb0,0x72,0x00]
fpcmpule8shl %f32, %f48, 0, %g1
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpugt8shl %f34, %f50, 1, %g2 ! encoding: [0x85,0xb0,0xf2,0x23]
fpcmpugt8shl %f34, %f50, 1, %g2
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpeq8shl %f36, %f52, 2, %g3 ! encoding: [0x87,0xb1,0x72,0x54]
fpcmpeq8shl %f36, %f52, 2, %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpne8shl %f38, %f62, 3, %g4 ! encoding: [0x89,0xb1,0xf2,0x7f]
fpcmpne8shl %f38, %f62, 3, %g4
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpule16shl %f32, %f48, 0, %g1 ! encoding: [0x83,0xb0,0x72,0x80]
fpcmpule16shl %f32, %f48, 0, %g1
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpugt16shl %f34, %f50, 1, %g2 ! encoding: [0x85,0xb0,0xf2,0xa3]
fpcmpugt16shl %f34, %f50, 1, %g2
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpeq16shl %f36, %f52, 2, %g3 ! encoding: [0x87,0xb1,0x72,0xd4]
fpcmpeq16shl %f36, %f52, 2, %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpne16shl %f38, %f62, 3, %g4 ! encoding: [0x89,0xb1,0xf2,0xff]
fpcmpne16shl %f38, %f62, 3, %g4
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpule32shl %f32, %f48, 0, %g1 ! encoding: [0x83,0xb0,0x73,0x00]
fpcmpule32shl %f32, %f48, 0, %g1
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpugt32shl %f34, %f50, 1, %g2 ! encoding: [0x85,0xb0,0xf3,0x23]
fpcmpugt32shl %f34, %f50, 1, %g2
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpeq32shl %f36, %f52, 2, %g3 ! encoding: [0x87,0xb1,0x73,0x54]
fpcmpeq32shl %f36, %f52, 2, %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpne32shl %f38, %f62, 3, %g4 ! encoding: [0x89,0xb1,0xf3,0x7f]
fpcmpne32shl %f38, %f62, 3, %g4
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpde8shl %f32, %f48, 0, %g1 ! encoding: [0x83,0xb0,0x48,0xa0]
fpcmpde8shl %f32, %f48, 0, %g1
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpde16shl %f34, %f50, 1, %g2 ! encoding: [0x85,0xb0,0xc8,0xe3]
fpcmpde16shl %f34, %f50, 1, %g2
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpde32shl %f36, %f52, 2, %g3 ! encoding: [0x87,0xb1,0x49,0x54]
fpcmpde32shl %f36, %f52, 2, %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpur8shl %f32, %f48, 0, %g1 ! encoding: [0x83,0xb0,0x73,0x80]
fpcmpur8shl %f32, %f48, 0, %g1
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpur16shl %f34, %f50, 1, %g2 ! encoding: [0x85,0xb0,0xf3,0xa3]
fpcmpur16shl %f34, %f50, 1, %g2
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpcmpur32shl %f36, %f52, 2, %g3 ! encoding: [0x87,0xb1,0x73,0xd4]
fpcmpur32shl %f36, %f52, 2, %g3

!! Oracle Number instructions.
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: onadd %f0, %f8, %f16 ! encoding: [0xa1,0xb0,0x02,0xa8]
onadd %f0, %f8, %f16
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: onsub %f8, %f16, %f24 ! encoding: [0xb5,0xb2,0x02,0xb0]
onsub %f8, %f16, %f24
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: onmul %f32, %f24, %f16 ! encoding: [0xa9,0xb0,0x42,0xb8]
onmul %f32, %f24, %f16
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: ondiv %f8, %f0, %f8 ! encoding: [0x9d,0xb2,0x02,0xa0]
ondiv %f8, %f0, %f8

!! Run-length encoded burst and length.
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: rle_burst %g1, %g2, %g3 ! encoding: [0x87,0xb0,0x46,0x02]
rle_burst %g1, %g2, %g3
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: rle_length %g1, %g2 ! encoding: [0x85,0xb0,0x06,0x41]
rle_length %g1, %g2

!! SHA3.
! NO-OSA2017: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: sha3 ! encoding: [0x81,0xb0,0x28,0x80]
sha3
