# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-y --verify %s
# RUN: llvm-mc --triple=riscv64 --mattr=+experimental-y --verify %s
## Address-generation and TLS pseudo-instructions are not supported in RVY
## capability mode yet since their syntax and pure-capability ABI expansions
## are not finalized. For now check that we emit an error.

lla a0, sym # expected-error:1 {{address-generation pseudos are not supported in capability mode yet}}
lla a0, 0x1000 # expected-error:1 {{address-generation pseudos are not supported in capability mode yet}}
lga a0, sym # expected-error:1 {{address-generation pseudos are not supported in capability mode yet}}
.option nopic
la a0, sym # expected-error:1 {{address-generation pseudos are not supported in capability mode yet}}
la a0, 0x1000 # expected-error:1 {{address-generation pseudos are not supported in capability mode yet}}
.option pic
la a0, sym # expected-error:1 {{address-generation pseudos are not supported in capability mode yet}}
la a0, 0x1000 # expected-error:1 {{address-generation pseudos are not supported in capability mode yet}}
la.tls.ie a0, sym # expected-error:1 {{TLS pseudos are not supported in capability mode yet}}
la.tls.gd a0, sym # expected-error:1 {{TLS pseudos are not supported in capability mode yet}}

.data
sym:
.4byte 0
