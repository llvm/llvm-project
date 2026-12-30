; RUN: llc < %s -mtriple=nvptx -mcpu=sm_20 | FileCheck %s --check-prefix=SM20
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_21 | FileCheck %s --check-prefix=SM21
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_30 | FileCheck %s --check-prefix=SM30
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_32 | FileCheck %s --check-prefix=SM32
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_35 | FileCheck %s --check-prefix=SM35
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_37 | FileCheck %s --check-prefix=SM37
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_50 | FileCheck %s --check-prefix=SM50
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_52 | FileCheck %s --check-prefix=SM52
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_53 | FileCheck %s --check-prefix=SM53
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_60 | FileCheck %s --check-prefix=SM60
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_61 | FileCheck %s --check-prefix=SM61
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_62 | FileCheck %s --check-prefix=SM62
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_70 | FileCheck %s --check-prefix=SM70
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_75 | FileCheck %s --check-prefix=SM75
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_80 | FileCheck %s --check-prefix=SM80
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_86 | FileCheck %s --check-prefix=SM86
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_88 | FileCheck %s --check-prefix=SM88
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_90 | FileCheck %s --check-prefix=SM90
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_90a | FileCheck %s --check-prefix=SM90a
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_100 | FileCheck %s --check-prefix=SM100
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_100a | FileCheck %s --check-prefix=SM100a
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_100f | FileCheck %s --check-prefix=SM100f
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_101 | FileCheck %s --check-prefix=SM101
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_101a | FileCheck %s --check-prefix=SM101a
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_101f | FileCheck %s --check-prefix=SM101f
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_103 | FileCheck %s --check-prefix=SM103
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_103a | FileCheck %s --check-prefix=SM103a
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_103f | FileCheck %s --check-prefix=SM103f
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_107 | FileCheck %s --check-prefix=SM107
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_107a | FileCheck %s --check-prefix=SM107a
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_107f | FileCheck %s --check-prefix=SM107f
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_110 | FileCheck %s --check-prefix=SM110
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_110a | FileCheck %s --check-prefix=SM110a
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_110f | FileCheck %s --check-prefix=SM110f
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_120 | FileCheck %s --check-prefix=SM120
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_120a | FileCheck %s --check-prefix=SM120a
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_120f | FileCheck %s --check-prefix=SM120f
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_121 | FileCheck %s --check-prefix=SM121
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_121a | FileCheck %s --check-prefix=SM121a
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_121f | FileCheck %s --check-prefix=SM121f

; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_20 | FileCheck %s --check-prefix=SM20
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_21 | FileCheck %s --check-prefix=SM21
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_30 | FileCheck %s --check-prefix=SM30
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_32 | FileCheck %s --check-prefix=SM32
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_35 | FileCheck %s --check-prefix=SM35
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_37 | FileCheck %s --check-prefix=SM37
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_50 | FileCheck %s --check-prefix=SM50
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_52 | FileCheck %s --check-prefix=SM52
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_53 | FileCheck %s --check-prefix=SM53
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_60 | FileCheck %s --check-prefix=SM60
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_61 | FileCheck %s --check-prefix=SM61
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_62 | FileCheck %s --check-prefix=SM62
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_70 | FileCheck %s --check-prefix=SM70
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_75 | FileCheck %s --check-prefix=SM75
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_80 | FileCheck %s --check-prefix=SM80
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_86 | FileCheck %s --check-prefix=SM86
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_88 | FileCheck %s --check-prefix=SM88
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_90 | FileCheck %s --check-prefix=SM90
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_90a | FileCheck %s --check-prefix=SM90a
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_100 | FileCheck %s --check-prefix=SM100
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_100a | FileCheck %s --check-prefix=SM100a
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_100f | FileCheck %s --check-prefix=SM100f
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_101 | FileCheck %s --check-prefix=SM101
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_101a | FileCheck %s --check-prefix=SM101a
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_101f | FileCheck %s --check-prefix=SM101f
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_103 | FileCheck %s --check-prefix=SM103
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_103a | FileCheck %s --check-prefix=SM103a
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_103f | FileCheck %s --check-prefix=SM103f
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_107 | FileCheck %s --check-prefix=SM107
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_107a | FileCheck %s --check-prefix=SM107a
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_107f | FileCheck %s --check-prefix=SM107f
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_110 | FileCheck %s --check-prefix=SM110
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_110a | FileCheck %s --check-prefix=SM110a
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_110f | FileCheck %s --check-prefix=SM110f
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_120 | FileCheck %s --check-prefix=SM120
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_120a | FileCheck %s --check-prefix=SM120a
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_120f | FileCheck %s --check-prefix=SM120f
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_121 | FileCheck %s --check-prefix=SM121
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_121a | FileCheck %s --check-prefix=SM121a
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_121f | FileCheck %s --check-prefix=SM121f
; RUN: %if ptxas-ptr32 && ptxas-sm_20 %{ llc < %s -mtriple=nvptx -mcpu=sm_20 | %ptxas-verify -arch=sm_20 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_21 %{ llc < %s -mtriple=nvptx -mcpu=sm_21 | %ptxas-verify -arch=sm_21 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_30 %{ llc < %s -mtriple=nvptx -mcpu=sm_30 | %ptxas-verify -arch=sm_30 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_32 %{ llc < %s -mtriple=nvptx -mcpu=sm_32 | %ptxas-verify -arch=sm_32 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_35 %{ llc < %s -mtriple=nvptx -mcpu=sm_35 | %ptxas-verify -arch=sm_35 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_37 %{ llc < %s -mtriple=nvptx -mcpu=sm_37 | %ptxas-verify -arch=sm_37 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_50 %{ llc < %s -mtriple=nvptx -mcpu=sm_50 | %ptxas-verify -arch=sm_50 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_52 %{ llc < %s -mtriple=nvptx -mcpu=sm_52 | %ptxas-verify -arch=sm_52 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_53 %{ llc < %s -mtriple=nvptx -mcpu=sm_53 | %ptxas-verify -arch=sm_53 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_60 %{ llc < %s -mtriple=nvptx -mcpu=sm_60 | %ptxas-verify -arch=sm_60 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_61 %{ llc < %s -mtriple=nvptx -mcpu=sm_61 | %ptxas-verify -arch=sm_61 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_62 %{ llc < %s -mtriple=nvptx -mcpu=sm_62 | %ptxas-verify -arch=sm_62 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_70 %{ llc < %s -mtriple=nvptx -mcpu=sm_70 | %ptxas-verify -arch=sm_70 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_75 %{ llc < %s -mtriple=nvptx -mcpu=sm_75 | %ptxas-verify -arch=sm_75 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_80 %{ llc < %s -mtriple=nvptx -mcpu=sm_80 | %ptxas-verify -arch=sm_80 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_86 %{ llc < %s -mtriple=nvptx -mcpu=sm_86 | %ptxas-verify -arch=sm_86 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_88 %{ llc < %s -mtriple=nvptx -mcpu=sm_88 | %ptxas-verify -arch=sm_88 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_90 %{ llc < %s -mtriple=nvptx -mcpu=sm_90 | %ptxas-verify -arch=sm_90 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_90a %{ llc < %s -mtriple=nvptx -mcpu=sm_90a | %ptxas-verify -arch=sm_90a %}
; RUN: %if ptxas-ptr32 && ptxas-sm_100 %{ llc < %s -mtriple=nvptx -mcpu=sm_100 | %ptxas-verify -arch=sm_100 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_100a %{ llc < %s -mtriple=nvptx -mcpu=sm_100a | %ptxas-verify -arch=sm_100a %}
; RUN: %if ptxas-ptr32 && ptxas-sm_100f %{ llc < %s -mtriple=nvptx -mcpu=sm_100f | %ptxas-verify -arch=sm_100f %}
; RUN: %if ptxas-ptr32 && ptxas-sm_101 %{ llc < %s -mtriple=nvptx -mcpu=sm_101 | %ptxas-verify -arch=sm_101 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_101a %{ llc < %s -mtriple=nvptx -mcpu=sm_101a | %ptxas-verify -arch=sm_101a %}
; RUN: %if ptxas-ptr32 && ptxas-sm_101f %{ llc < %s -mtriple=nvptx -mcpu=sm_101f | %ptxas-verify -arch=sm_101f %}
; RUN: %if ptxas-ptr32 && ptxas-sm_103 %{ llc < %s -mtriple=nvptx -mcpu=sm_103 | %ptxas-verify -arch=sm_103 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_103a %{ llc < %s -mtriple=nvptx -mcpu=sm_103a | %ptxas-verify -arch=sm_103a %}
; RUN: %if ptxas-ptr32 && ptxas-sm_103f %{ llc < %s -mtriple=nvptx -mcpu=sm_103f | %ptxas-verify -arch=sm_103f %}
; RUN: %if ptxas-ptr32 && ptxas-sm_107 %{ llc < %s -mtriple=nvptx -mcpu=sm_107 | %ptxas-verify -arch=sm_107 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_107a %{ llc < %s -mtriple=nvptx -mcpu=sm_107a | %ptxas-verify -arch=sm_107a %}
; RUN: %if ptxas-ptr32 && ptxas-sm_107f %{ llc < %s -mtriple=nvptx -mcpu=sm_107f | %ptxas-verify -arch=sm_107f %}
; RUN: %if ptxas-ptr32 && ptxas-sm_101 %{ llc < %s -mtriple=nvptx -mcpu=sm_110 | %ptxas-verify -arch=sm_101 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_101a %{ llc < %s -mtriple=nvptx -mcpu=sm_110a | %ptxas-verify -arch=sm_101a %}
; RUN: %if ptxas-ptr32 && ptxas-sm_101f %{ llc < %s -mtriple=nvptx -mcpu=sm_110f | %ptxas-verify -arch=sm_101f %}
; RUN: %if ptxas-ptr32 && ptxas-sm_120 %{ llc < %s -mtriple=nvptx -mcpu=sm_120 | %ptxas-verify -arch=sm_120 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_120a %{ llc < %s -mtriple=nvptx -mcpu=sm_120a | %ptxas-verify -arch=sm_120a %}
; RUN: %if ptxas-ptr32 && ptxas-sm_120f %{ llc < %s -mtriple=nvptx -mcpu=sm_120f | %ptxas-verify -arch=sm_120f %}
; RUN: %if ptxas-ptr32 && ptxas-sm_121 %{ llc < %s -mtriple=nvptx -mcpu=sm_121 | %ptxas-verify -arch=sm_121 %}
; RUN: %if ptxas-ptr32 && ptxas-sm_121a %{ llc < %s -mtriple=nvptx -mcpu=sm_121a | %ptxas-verify -arch=sm_121a %}
; RUN: %if ptxas-ptr32 && ptxas-sm_121f %{ llc < %s -mtriple=nvptx -mcpu=sm_121f | %ptxas-verify -arch=sm_121f %}

; RUN: %if ptxas-sm_20 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_20 | %ptxas-verify -arch=sm_20 %}
; RUN: %if ptxas-sm_21 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_21 | %ptxas-verify -arch=sm_21 %}
; RUN: %if ptxas-sm_30 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_30 | %ptxas-verify -arch=sm_30 %}
; RUN: %if ptxas-sm_32 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_32 | %ptxas-verify -arch=sm_32 %}
; RUN: %if ptxas-sm_35 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_35 | %ptxas-verify -arch=sm_35 %}
; RUN: %if ptxas-sm_37 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_37 | %ptxas-verify -arch=sm_37 %}
; RUN: %if ptxas-sm_50 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_50 | %ptxas-verify -arch=sm_50 %}
; RUN: %if ptxas-sm_52 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_52 | %ptxas-verify -arch=sm_52 %}
; RUN: %if ptxas-sm_53 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_53 | %ptxas-verify -arch=sm_53 %}
; RUN: %if ptxas-sm_60 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_60 | %ptxas-verify -arch=sm_60 %}
; RUN: %if ptxas-sm_61 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_61 | %ptxas-verify -arch=sm_61 %}
; RUN: %if ptxas-sm_62 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_62 | %ptxas-verify -arch=sm_62 %}
; RUN: %if ptxas-sm_70 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_70 | %ptxas-verify -arch=sm_70 %}
; RUN: %if ptxas-sm_75 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_75 | %ptxas-verify -arch=sm_75 %}
; RUN: %if ptxas-sm_80 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_80 | %ptxas-verify -arch=sm_80 %}
; RUN: %if ptxas-sm_86 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_86 | %ptxas-verify -arch=sm_86 %}
; RUN: %if ptxas-sm_88 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_88 | %ptxas-verify -arch=sm_88 %}
; RUN: %if ptxas-sm_90 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_90 | %ptxas-verify -arch=sm_90 %}
; RUN: %if ptxas-sm_90a %{ llc < %s -mtriple=nvptx64 -mcpu=sm_90a | %ptxas-verify -arch=sm_90a %}
; RUN: %if ptxas-sm_100 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_100 | %ptxas-verify -arch=sm_100 %}
; RUN: %if ptxas-sm_100a %{ llc < %s -mtriple=nvptx64 -mcpu=sm_100a | %ptxas-verify -arch=sm_100a %}
; RUN: %if ptxas-sm_100f %{ llc < %s -mtriple=nvptx64 -mcpu=sm_100f | %ptxas-verify -arch=sm_100f %}
; RUN: %if ptxas-sm_101 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_101 | %ptxas-verify -arch=sm_101 %}
; RUN: %if ptxas-sm_101a %{ llc < %s -mtriple=nvptx64 -mcpu=sm_101a | %ptxas-verify -arch=sm_101a %}
; RUN: %if ptxas-sm_101f %{ llc < %s -mtriple=nvptx64 -mcpu=sm_101f | %ptxas-verify -arch=sm_101f %}
; RUN: %if ptxas-sm_103 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_103 | %ptxas-verify -arch=sm_103 %}
; RUN: %if ptxas-sm_103a %{ llc < %s -mtriple=nvptx64 -mcpu=sm_103a | %ptxas-verify -arch=sm_103a %}
; RUN: %if ptxas-sm_103f %{ llc < %s -mtriple=nvptx64 -mcpu=sm_103f | %ptxas-verify -arch=sm_103f %}
; RUN: %if ptxas-sm_107 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_107 | %ptxas-verify -arch=sm_107 %}
; RUN: %if ptxas-sm_107a %{ llc < %s -mtriple=nvptx64 -mcpu=sm_107a | %ptxas-verify -arch=sm_107a %}
; RUN: %if ptxas-sm_107f %{ llc < %s -mtriple=nvptx64 -mcpu=sm_107f | %ptxas-verify -arch=sm_107f %}
; RUN: %if ptxas-sm_101 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_110 | %ptxas-verify -arch=sm_101 %}
; RUN: %if ptxas-sm_101a %{ llc < %s -mtriple=nvptx64 -mcpu=sm_110a | %ptxas-verify -arch=sm_101a %}
; RUN: %if ptxas-sm_101f %{ llc < %s -mtriple=nvptx64 -mcpu=sm_110f | %ptxas-verify -arch=sm_101f %}
; RUN: %if ptxas-sm_120 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_120 | %ptxas-verify -arch=sm_120 %}
; RUN: %if ptxas-sm_120a %{ llc < %s -mtriple=nvptx64 -mcpu=sm_120a | %ptxas-verify -arch=sm_120a %}
; RUN: %if ptxas-sm_120f %{ llc < %s -mtriple=nvptx64 -mcpu=sm_120f | %ptxas-verify -arch=sm_120f %}
; RUN: %if ptxas-sm_121 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_121 | %ptxas-verify -arch=sm_121 %}
; RUN: %if ptxas-sm_121a %{ llc < %s -mtriple=nvptx64 -mcpu=sm_121a | %ptxas-verify -arch=sm_121a %}
; RUN: %if ptxas-sm_121f %{ llc < %s -mtriple=nvptx64 -mcpu=sm_121f | %ptxas-verify -arch=sm_121f %}

; SM20: .version 3.2
; SM21: .version 3.2
; SM30: .version 3.2
; SM32: .version 4.0
; SM35: .version 3.2
; SM37: .version 4.1
; SM50: .version 4.0
; SM52: .version 4.1
; SM53: .version 4.2
; SM60: .version 5.0
; SM61: .version 5.0
; SM62: .version 5.0
; SM70: .version 6.0
; SM75: .version 6.3
; SM80: .version 7.0
; SM86: .version 7.1
; SM88: .version 9.0
; SM90: .version 7.8
; SM90a: .version 8.0
; SM100: .version 8.6
; SM100a: .version 8.6
; SM100f: .version 8.8
; SM101: .version 8.6
; SM101a: .version 8.6
; SM101f: .version 8.8
; SM103: .version 8.8
; SM103a: .version 8.8
; SM103f: .version 8.8
; SM107: .version 9.4
; SM107a: .version 9.4
; SM107f: .version 9.4
; SM110: .version 8.6
; SM110a: .version 8.6
; SM110f: .version 8.8
; SM120: .version 8.7
; SM120a: .version 8.7
; SM120f: .version 8.8
; SM121: .version 8.8
; SM121a: .version 8.8
; SM121f: .version 8.8

; SM20: .target sm_20
; SM21: .target sm_21
; SM30: .target sm_30
; SM32: .target sm_32
; SM35: .target sm_35
; SM37: .target sm_37
; SM50: .target sm_50
; SM52: .target sm_52
; SM53: .target sm_53
; SM60: .target sm_60
; SM61: .target sm_61
; SM62: .target sm_62
; SM70: .target sm_70
; SM75: .target sm_75
; SM80: .target sm_80
; SM86: .target sm_86
; SM88: .target sm_88
; SM90: .target sm_90
; SM90a: .target sm_90a
; SM100: .target sm_100
; SM100a: .target sm_100a
; SM100f: .target sm_100f
; SM101: .target sm_101
; SM101a: .target sm_101a
; SM101f: .target sm_101f
; SM103: .target sm_103
; SM103a: .target sm_103a
; SM103f: .target sm_103f
; SM107: .target sm_107
; SM107a: .target sm_107a
; SM107f: .target sm_107f
; The sm_11x defaults predate the rename to that name, so they are spelled
; sm_101x here. See sm-110-rename.ll.
; SM110: .target sm_101
; SM110a: .target sm_101a
; SM110f: .target sm_101f
; SM120: .target sm_120
; SM120a: .target sm_120a
; SM120f: .target sm_120f
; SM121: .target sm_121
; SM121a: .target sm_121a
; SM121f: .target sm_121f
