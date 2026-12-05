# RUN: llvm-mca -mtriple=aarch64 -mcpu=oryon-1 -instruction-info -iterations=1 < %s | FileCheck %s --check-prefix=INFO

ld1  { v0.16b }, [x0], #16
ld1  { v0.8b, v1.8b }, [x0], #16
ld1  { v0.16b, v1.16b }, [x0], x2
ld1  { v0.s }[1], [x0], #4
ld1r { v0.4s }, [x0], #4
ld2  { v0.4s, v1.4s }, [x0], #32
ld3  { v0.2d, v1.2d, v2.2d }, [x0], #48
ld4  { v0.4s, v1.4s, v2.4s, v3.4s }, [x0], #64
ld4r { v0.2d, v1.2d, v2.2d, v3.2d }, [x0], #32

# INFO:      [1]    [2]    [3]    [4]    [5]    [6]    Instructions:
# INFO-NEXT:  2      5     0.25    *                   ld1	{ v0.16b }, [x0], #16
# INFO-NEXT:  4      5     0.25    *                   ld1	{ v0.8b, v1.8b }, [x0], #16
# INFO-NEXT:  3      5     0.25    *                   ld1	{ v0.16b, v1.16b }, [x0], x2
# INFO-NEXT:  3      5     0.25    *                   ld1	{ v0.s }[1], [x0], #4
# INFO-NEXT:  3      5     0.25    *                   ld1r	{ v0.4s }, [x0], #4
# INFO-NEXT:  5      5     0.25    *                   ld2	{ v0.4s, v1.4s }, [x0], #32
# INFO-NEXT:  7      5     0.25    *                   ld3	{ v0.2d, v1.2d, v2.2d }, [x0], #48
# INFO-NEXT:  11     5     0.25    *                   ld4	{ v0.4s, v1.4s, v2.4s, v3.4s }, [x0], #64
# INFO-NEXT:  7      5     0.25    *                   ld4r	{ v0.2d, v1.2d, v2.2d, v3.2d }, [x0], #32
