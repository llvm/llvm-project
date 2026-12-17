; REQUIRES: asserts
; RUN: opt -passes=slp-vectorizer -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -stats -disable-output < %s 2>&1 | FileCheck %s

; Vectorizing many small trees in a large block should not repeatedly renumber
; the whole block.
; CHECK: 16 SLP {{.*}}- Number of vector stores created
; CHECK: 1 ir {{.*}}- Number of renumberings across all blocks

define void @many_small_trees(ptr noalias %src, ptr noalias %dst) {
entry:
  %sp.0.0 = getelementptr inbounds i32, ptr %src, i64 0
  %sp.0.1 = getelementptr inbounds i32, ptr %src, i64 1
  %sp.0.2 = getelementptr inbounds i32, ptr %src, i64 2
  %sp.0.3 = getelementptr inbounds i32, ptr %src, i64 3
  %v.0.0 = load i32, ptr %sp.0.0, align 4
  %v.0.1 = load i32, ptr %sp.0.1, align 4
  %v.0.2 = load i32, ptr %sp.0.2, align 4
  %v.0.3 = load i32, ptr %sp.0.3, align 4
  %a.0.0 = add i32 %v.0.0, 1
  %a.0.1 = add i32 %v.0.1, 2
  %a.0.2 = add i32 %v.0.2, 3
  %a.0.3 = add i32 %v.0.3, 4
  %dp.0.0 = getelementptr inbounds i32, ptr %dst, i64 0
  %dp.0.1 = getelementptr inbounds i32, ptr %dst, i64 1
  %dp.0.2 = getelementptr inbounds i32, ptr %dst, i64 2
  %dp.0.3 = getelementptr inbounds i32, ptr %dst, i64 3
  store i32 %a.0.0, ptr %dp.0.0, align 4
  store i32 %a.0.1, ptr %dp.0.1, align 4
  store i32 %a.0.2, ptr %dp.0.2, align 4
  store i32 %a.0.3, ptr %dp.0.3, align 4
  %sp.1.0 = getelementptr inbounds i32, ptr %src, i64 8
  %sp.1.1 = getelementptr inbounds i32, ptr %src, i64 9
  %sp.1.2 = getelementptr inbounds i32, ptr %src, i64 10
  %sp.1.3 = getelementptr inbounds i32, ptr %src, i64 11
  %v.1.0 = load i32, ptr %sp.1.0, align 4
  %v.1.1 = load i32, ptr %sp.1.1, align 4
  %v.1.2 = load i32, ptr %sp.1.2, align 4
  %v.1.3 = load i32, ptr %sp.1.3, align 4
  %a.1.0 = add i32 %v.1.0, 1
  %a.1.1 = add i32 %v.1.1, 2
  %a.1.2 = add i32 %v.1.2, 3
  %a.1.3 = add i32 %v.1.3, 4
  %dp.1.0 = getelementptr inbounds i32, ptr %dst, i64 8
  %dp.1.1 = getelementptr inbounds i32, ptr %dst, i64 9
  %dp.1.2 = getelementptr inbounds i32, ptr %dst, i64 10
  %dp.1.3 = getelementptr inbounds i32, ptr %dst, i64 11
  store i32 %a.1.0, ptr %dp.1.0, align 4
  store i32 %a.1.1, ptr %dp.1.1, align 4
  store i32 %a.1.2, ptr %dp.1.2, align 4
  store i32 %a.1.3, ptr %dp.1.3, align 4
  %sp.2.0 = getelementptr inbounds i32, ptr %src, i64 16
  %sp.2.1 = getelementptr inbounds i32, ptr %src, i64 17
  %sp.2.2 = getelementptr inbounds i32, ptr %src, i64 18
  %sp.2.3 = getelementptr inbounds i32, ptr %src, i64 19
  %v.2.0 = load i32, ptr %sp.2.0, align 4
  %v.2.1 = load i32, ptr %sp.2.1, align 4
  %v.2.2 = load i32, ptr %sp.2.2, align 4
  %v.2.3 = load i32, ptr %sp.2.3, align 4
  %a.2.0 = add i32 %v.2.0, 1
  %a.2.1 = add i32 %v.2.1, 2
  %a.2.2 = add i32 %v.2.2, 3
  %a.2.3 = add i32 %v.2.3, 4
  %dp.2.0 = getelementptr inbounds i32, ptr %dst, i64 16
  %dp.2.1 = getelementptr inbounds i32, ptr %dst, i64 17
  %dp.2.2 = getelementptr inbounds i32, ptr %dst, i64 18
  %dp.2.3 = getelementptr inbounds i32, ptr %dst, i64 19
  store i32 %a.2.0, ptr %dp.2.0, align 4
  store i32 %a.2.1, ptr %dp.2.1, align 4
  store i32 %a.2.2, ptr %dp.2.2, align 4
  store i32 %a.2.3, ptr %dp.2.3, align 4
  %sp.3.0 = getelementptr inbounds i32, ptr %src, i64 24
  %sp.3.1 = getelementptr inbounds i32, ptr %src, i64 25
  %sp.3.2 = getelementptr inbounds i32, ptr %src, i64 26
  %sp.3.3 = getelementptr inbounds i32, ptr %src, i64 27
  %v.3.0 = load i32, ptr %sp.3.0, align 4
  %v.3.1 = load i32, ptr %sp.3.1, align 4
  %v.3.2 = load i32, ptr %sp.3.2, align 4
  %v.3.3 = load i32, ptr %sp.3.3, align 4
  %a.3.0 = add i32 %v.3.0, 1
  %a.3.1 = add i32 %v.3.1, 2
  %a.3.2 = add i32 %v.3.2, 3
  %a.3.3 = add i32 %v.3.3, 4
  %dp.3.0 = getelementptr inbounds i32, ptr %dst, i64 24
  %dp.3.1 = getelementptr inbounds i32, ptr %dst, i64 25
  %dp.3.2 = getelementptr inbounds i32, ptr %dst, i64 26
  %dp.3.3 = getelementptr inbounds i32, ptr %dst, i64 27
  store i32 %a.3.0, ptr %dp.3.0, align 4
  store i32 %a.3.1, ptr %dp.3.1, align 4
  store i32 %a.3.2, ptr %dp.3.2, align 4
  store i32 %a.3.3, ptr %dp.3.3, align 4
  %sp.4.0 = getelementptr inbounds i32, ptr %src, i64 32
  %sp.4.1 = getelementptr inbounds i32, ptr %src, i64 33
  %sp.4.2 = getelementptr inbounds i32, ptr %src, i64 34
  %sp.4.3 = getelementptr inbounds i32, ptr %src, i64 35
  %v.4.0 = load i32, ptr %sp.4.0, align 4
  %v.4.1 = load i32, ptr %sp.4.1, align 4
  %v.4.2 = load i32, ptr %sp.4.2, align 4
  %v.4.3 = load i32, ptr %sp.4.3, align 4
  %a.4.0 = add i32 %v.4.0, 1
  %a.4.1 = add i32 %v.4.1, 2
  %a.4.2 = add i32 %v.4.2, 3
  %a.4.3 = add i32 %v.4.3, 4
  %dp.4.0 = getelementptr inbounds i32, ptr %dst, i64 32
  %dp.4.1 = getelementptr inbounds i32, ptr %dst, i64 33
  %dp.4.2 = getelementptr inbounds i32, ptr %dst, i64 34
  %dp.4.3 = getelementptr inbounds i32, ptr %dst, i64 35
  store i32 %a.4.0, ptr %dp.4.0, align 4
  store i32 %a.4.1, ptr %dp.4.1, align 4
  store i32 %a.4.2, ptr %dp.4.2, align 4
  store i32 %a.4.3, ptr %dp.4.3, align 4
  %sp.5.0 = getelementptr inbounds i32, ptr %src, i64 40
  %sp.5.1 = getelementptr inbounds i32, ptr %src, i64 41
  %sp.5.2 = getelementptr inbounds i32, ptr %src, i64 42
  %sp.5.3 = getelementptr inbounds i32, ptr %src, i64 43
  %v.5.0 = load i32, ptr %sp.5.0, align 4
  %v.5.1 = load i32, ptr %sp.5.1, align 4
  %v.5.2 = load i32, ptr %sp.5.2, align 4
  %v.5.3 = load i32, ptr %sp.5.3, align 4
  %a.5.0 = add i32 %v.5.0, 1
  %a.5.1 = add i32 %v.5.1, 2
  %a.5.2 = add i32 %v.5.2, 3
  %a.5.3 = add i32 %v.5.3, 4
  %dp.5.0 = getelementptr inbounds i32, ptr %dst, i64 40
  %dp.5.1 = getelementptr inbounds i32, ptr %dst, i64 41
  %dp.5.2 = getelementptr inbounds i32, ptr %dst, i64 42
  %dp.5.3 = getelementptr inbounds i32, ptr %dst, i64 43
  store i32 %a.5.0, ptr %dp.5.0, align 4
  store i32 %a.5.1, ptr %dp.5.1, align 4
  store i32 %a.5.2, ptr %dp.5.2, align 4
  store i32 %a.5.3, ptr %dp.5.3, align 4
  %sp.6.0 = getelementptr inbounds i32, ptr %src, i64 48
  %sp.6.1 = getelementptr inbounds i32, ptr %src, i64 49
  %sp.6.2 = getelementptr inbounds i32, ptr %src, i64 50
  %sp.6.3 = getelementptr inbounds i32, ptr %src, i64 51
  %v.6.0 = load i32, ptr %sp.6.0, align 4
  %v.6.1 = load i32, ptr %sp.6.1, align 4
  %v.6.2 = load i32, ptr %sp.6.2, align 4
  %v.6.3 = load i32, ptr %sp.6.3, align 4
  %a.6.0 = add i32 %v.6.0, 1
  %a.6.1 = add i32 %v.6.1, 2
  %a.6.2 = add i32 %v.6.2, 3
  %a.6.3 = add i32 %v.6.3, 4
  %dp.6.0 = getelementptr inbounds i32, ptr %dst, i64 48
  %dp.6.1 = getelementptr inbounds i32, ptr %dst, i64 49
  %dp.6.2 = getelementptr inbounds i32, ptr %dst, i64 50
  %dp.6.3 = getelementptr inbounds i32, ptr %dst, i64 51
  store i32 %a.6.0, ptr %dp.6.0, align 4
  store i32 %a.6.1, ptr %dp.6.1, align 4
  store i32 %a.6.2, ptr %dp.6.2, align 4
  store i32 %a.6.3, ptr %dp.6.3, align 4
  %sp.7.0 = getelementptr inbounds i32, ptr %src, i64 56
  %sp.7.1 = getelementptr inbounds i32, ptr %src, i64 57
  %sp.7.2 = getelementptr inbounds i32, ptr %src, i64 58
  %sp.7.3 = getelementptr inbounds i32, ptr %src, i64 59
  %v.7.0 = load i32, ptr %sp.7.0, align 4
  %v.7.1 = load i32, ptr %sp.7.1, align 4
  %v.7.2 = load i32, ptr %sp.7.2, align 4
  %v.7.3 = load i32, ptr %sp.7.3, align 4
  %a.7.0 = add i32 %v.7.0, 1
  %a.7.1 = add i32 %v.7.1, 2
  %a.7.2 = add i32 %v.7.2, 3
  %a.7.3 = add i32 %v.7.3, 4
  %dp.7.0 = getelementptr inbounds i32, ptr %dst, i64 56
  %dp.7.1 = getelementptr inbounds i32, ptr %dst, i64 57
  %dp.7.2 = getelementptr inbounds i32, ptr %dst, i64 58
  %dp.7.3 = getelementptr inbounds i32, ptr %dst, i64 59
  store i32 %a.7.0, ptr %dp.7.0, align 4
  store i32 %a.7.1, ptr %dp.7.1, align 4
  store i32 %a.7.2, ptr %dp.7.2, align 4
  store i32 %a.7.3, ptr %dp.7.3, align 4
  %sp.8.0 = getelementptr inbounds i32, ptr %src, i64 64
  %sp.8.1 = getelementptr inbounds i32, ptr %src, i64 65
  %sp.8.2 = getelementptr inbounds i32, ptr %src, i64 66
  %sp.8.3 = getelementptr inbounds i32, ptr %src, i64 67
  %v.8.0 = load i32, ptr %sp.8.0, align 4
  %v.8.1 = load i32, ptr %sp.8.1, align 4
  %v.8.2 = load i32, ptr %sp.8.2, align 4
  %v.8.3 = load i32, ptr %sp.8.3, align 4
  %a.8.0 = add i32 %v.8.0, 1
  %a.8.1 = add i32 %v.8.1, 2
  %a.8.2 = add i32 %v.8.2, 3
  %a.8.3 = add i32 %v.8.3, 4
  %dp.8.0 = getelementptr inbounds i32, ptr %dst, i64 64
  %dp.8.1 = getelementptr inbounds i32, ptr %dst, i64 65
  %dp.8.2 = getelementptr inbounds i32, ptr %dst, i64 66
  %dp.8.3 = getelementptr inbounds i32, ptr %dst, i64 67
  store i32 %a.8.0, ptr %dp.8.0, align 4
  store i32 %a.8.1, ptr %dp.8.1, align 4
  store i32 %a.8.2, ptr %dp.8.2, align 4
  store i32 %a.8.3, ptr %dp.8.3, align 4
  %sp.9.0 = getelementptr inbounds i32, ptr %src, i64 72
  %sp.9.1 = getelementptr inbounds i32, ptr %src, i64 73
  %sp.9.2 = getelementptr inbounds i32, ptr %src, i64 74
  %sp.9.3 = getelementptr inbounds i32, ptr %src, i64 75
  %v.9.0 = load i32, ptr %sp.9.0, align 4
  %v.9.1 = load i32, ptr %sp.9.1, align 4
  %v.9.2 = load i32, ptr %sp.9.2, align 4
  %v.9.3 = load i32, ptr %sp.9.3, align 4
  %a.9.0 = add i32 %v.9.0, 1
  %a.9.1 = add i32 %v.9.1, 2
  %a.9.2 = add i32 %v.9.2, 3
  %a.9.3 = add i32 %v.9.3, 4
  %dp.9.0 = getelementptr inbounds i32, ptr %dst, i64 72
  %dp.9.1 = getelementptr inbounds i32, ptr %dst, i64 73
  %dp.9.2 = getelementptr inbounds i32, ptr %dst, i64 74
  %dp.9.3 = getelementptr inbounds i32, ptr %dst, i64 75
  store i32 %a.9.0, ptr %dp.9.0, align 4
  store i32 %a.9.1, ptr %dp.9.1, align 4
  store i32 %a.9.2, ptr %dp.9.2, align 4
  store i32 %a.9.3, ptr %dp.9.3, align 4
  %sp.10.0 = getelementptr inbounds i32, ptr %src, i64 80
  %sp.10.1 = getelementptr inbounds i32, ptr %src, i64 81
  %sp.10.2 = getelementptr inbounds i32, ptr %src, i64 82
  %sp.10.3 = getelementptr inbounds i32, ptr %src, i64 83
  %v.10.0 = load i32, ptr %sp.10.0, align 4
  %v.10.1 = load i32, ptr %sp.10.1, align 4
  %v.10.2 = load i32, ptr %sp.10.2, align 4
  %v.10.3 = load i32, ptr %sp.10.3, align 4
  %a.10.0 = add i32 %v.10.0, 1
  %a.10.1 = add i32 %v.10.1, 2
  %a.10.2 = add i32 %v.10.2, 3
  %a.10.3 = add i32 %v.10.3, 4
  %dp.10.0 = getelementptr inbounds i32, ptr %dst, i64 80
  %dp.10.1 = getelementptr inbounds i32, ptr %dst, i64 81
  %dp.10.2 = getelementptr inbounds i32, ptr %dst, i64 82
  %dp.10.3 = getelementptr inbounds i32, ptr %dst, i64 83
  store i32 %a.10.0, ptr %dp.10.0, align 4
  store i32 %a.10.1, ptr %dp.10.1, align 4
  store i32 %a.10.2, ptr %dp.10.2, align 4
  store i32 %a.10.3, ptr %dp.10.3, align 4
  %sp.11.0 = getelementptr inbounds i32, ptr %src, i64 88
  %sp.11.1 = getelementptr inbounds i32, ptr %src, i64 89
  %sp.11.2 = getelementptr inbounds i32, ptr %src, i64 90
  %sp.11.3 = getelementptr inbounds i32, ptr %src, i64 91
  %v.11.0 = load i32, ptr %sp.11.0, align 4
  %v.11.1 = load i32, ptr %sp.11.1, align 4
  %v.11.2 = load i32, ptr %sp.11.2, align 4
  %v.11.3 = load i32, ptr %sp.11.3, align 4
  %a.11.0 = add i32 %v.11.0, 1
  %a.11.1 = add i32 %v.11.1, 2
  %a.11.2 = add i32 %v.11.2, 3
  %a.11.3 = add i32 %v.11.3, 4
  %dp.11.0 = getelementptr inbounds i32, ptr %dst, i64 88
  %dp.11.1 = getelementptr inbounds i32, ptr %dst, i64 89
  %dp.11.2 = getelementptr inbounds i32, ptr %dst, i64 90
  %dp.11.3 = getelementptr inbounds i32, ptr %dst, i64 91
  store i32 %a.11.0, ptr %dp.11.0, align 4
  store i32 %a.11.1, ptr %dp.11.1, align 4
  store i32 %a.11.2, ptr %dp.11.2, align 4
  store i32 %a.11.3, ptr %dp.11.3, align 4
  %sp.12.0 = getelementptr inbounds i32, ptr %src, i64 96
  %sp.12.1 = getelementptr inbounds i32, ptr %src, i64 97
  %sp.12.2 = getelementptr inbounds i32, ptr %src, i64 98
  %sp.12.3 = getelementptr inbounds i32, ptr %src, i64 99
  %v.12.0 = load i32, ptr %sp.12.0, align 4
  %v.12.1 = load i32, ptr %sp.12.1, align 4
  %v.12.2 = load i32, ptr %sp.12.2, align 4
  %v.12.3 = load i32, ptr %sp.12.3, align 4
  %a.12.0 = add i32 %v.12.0, 1
  %a.12.1 = add i32 %v.12.1, 2
  %a.12.2 = add i32 %v.12.2, 3
  %a.12.3 = add i32 %v.12.3, 4
  %dp.12.0 = getelementptr inbounds i32, ptr %dst, i64 96
  %dp.12.1 = getelementptr inbounds i32, ptr %dst, i64 97
  %dp.12.2 = getelementptr inbounds i32, ptr %dst, i64 98
  %dp.12.3 = getelementptr inbounds i32, ptr %dst, i64 99
  store i32 %a.12.0, ptr %dp.12.0, align 4
  store i32 %a.12.1, ptr %dp.12.1, align 4
  store i32 %a.12.2, ptr %dp.12.2, align 4
  store i32 %a.12.3, ptr %dp.12.3, align 4
  %sp.13.0 = getelementptr inbounds i32, ptr %src, i64 104
  %sp.13.1 = getelementptr inbounds i32, ptr %src, i64 105
  %sp.13.2 = getelementptr inbounds i32, ptr %src, i64 106
  %sp.13.3 = getelementptr inbounds i32, ptr %src, i64 107
  %v.13.0 = load i32, ptr %sp.13.0, align 4
  %v.13.1 = load i32, ptr %sp.13.1, align 4
  %v.13.2 = load i32, ptr %sp.13.2, align 4
  %v.13.3 = load i32, ptr %sp.13.3, align 4
  %a.13.0 = add i32 %v.13.0, 1
  %a.13.1 = add i32 %v.13.1, 2
  %a.13.2 = add i32 %v.13.2, 3
  %a.13.3 = add i32 %v.13.3, 4
  %dp.13.0 = getelementptr inbounds i32, ptr %dst, i64 104
  %dp.13.1 = getelementptr inbounds i32, ptr %dst, i64 105
  %dp.13.2 = getelementptr inbounds i32, ptr %dst, i64 106
  %dp.13.3 = getelementptr inbounds i32, ptr %dst, i64 107
  store i32 %a.13.0, ptr %dp.13.0, align 4
  store i32 %a.13.1, ptr %dp.13.1, align 4
  store i32 %a.13.2, ptr %dp.13.2, align 4
  store i32 %a.13.3, ptr %dp.13.3, align 4
  %sp.14.0 = getelementptr inbounds i32, ptr %src, i64 112
  %sp.14.1 = getelementptr inbounds i32, ptr %src, i64 113
  %sp.14.2 = getelementptr inbounds i32, ptr %src, i64 114
  %sp.14.3 = getelementptr inbounds i32, ptr %src, i64 115
  %v.14.0 = load i32, ptr %sp.14.0, align 4
  %v.14.1 = load i32, ptr %sp.14.1, align 4
  %v.14.2 = load i32, ptr %sp.14.2, align 4
  %v.14.3 = load i32, ptr %sp.14.3, align 4
  %a.14.0 = add i32 %v.14.0, 1
  %a.14.1 = add i32 %v.14.1, 2
  %a.14.2 = add i32 %v.14.2, 3
  %a.14.3 = add i32 %v.14.3, 4
  %dp.14.0 = getelementptr inbounds i32, ptr %dst, i64 112
  %dp.14.1 = getelementptr inbounds i32, ptr %dst, i64 113
  %dp.14.2 = getelementptr inbounds i32, ptr %dst, i64 114
  %dp.14.3 = getelementptr inbounds i32, ptr %dst, i64 115
  store i32 %a.14.0, ptr %dp.14.0, align 4
  store i32 %a.14.1, ptr %dp.14.1, align 4
  store i32 %a.14.2, ptr %dp.14.2, align 4
  store i32 %a.14.3, ptr %dp.14.3, align 4
  %sp.15.0 = getelementptr inbounds i32, ptr %src, i64 120
  %sp.15.1 = getelementptr inbounds i32, ptr %src, i64 121
  %sp.15.2 = getelementptr inbounds i32, ptr %src, i64 122
  %sp.15.3 = getelementptr inbounds i32, ptr %src, i64 123
  %v.15.0 = load i32, ptr %sp.15.0, align 4
  %v.15.1 = load i32, ptr %sp.15.1, align 4
  %v.15.2 = load i32, ptr %sp.15.2, align 4
  %v.15.3 = load i32, ptr %sp.15.3, align 4
  %a.15.0 = add i32 %v.15.0, 1
  %a.15.1 = add i32 %v.15.1, 2
  %a.15.2 = add i32 %v.15.2, 3
  %a.15.3 = add i32 %v.15.3, 4
  %dp.15.0 = getelementptr inbounds i32, ptr %dst, i64 120
  %dp.15.1 = getelementptr inbounds i32, ptr %dst, i64 121
  %dp.15.2 = getelementptr inbounds i32, ptr %dst, i64 122
  %dp.15.3 = getelementptr inbounds i32, ptr %dst, i64 123
  store i32 %a.15.0, ptr %dp.15.0, align 4
  store i32 %a.15.1, ptr %dp.15.1, align 4
  store i32 %a.15.2, ptr %dp.15.2, align 4
  store i32 %a.15.3, ptr %dp.15.3, align 4
  ret void
}
