; REQUIRES: x86
; NetBSD: noatime mounts currently inhibit 'touch' from updating atime
; UNSUPPORTED: system-netbsd

; RUN: rm -rf %t && mkdir %t && cd %t
; RUN: llvm-as -o %t.bc %s

; RUN: rm -rf %t/cache && mkdir %t/cache
; Create two files that would be removed by cache pruning due to age.
; We should only remove files matching the pattern "llvmcache-*".
; RUN: touch -t 197001011200 %t/cache/llvmcache-foo %t/cache/foo
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --thinlto-cache-policy prune_after=1h:prune_interval=0s -o out %t.bc

; Two cached objects, plus a timestamp file and "foo", minus the file we removed.
; RUN: ls %t/cache | count 4

; Create a file of size 64KB.
; RUN: %python -c "print(' ' * 65536)" > %t/cache/llvmcache-foo

; This should leave the file in place.
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --thinlto-cache-policy cache_size_bytes=128k:prune_interval=0s -o out %t.bc
; RUN: ls %t/cache | count 5

; Increase the age of llvmcache-foo, which will give it the oldest time stamp
; so that it is processed and removed first.
; RUN: %python -c 'import os,sys,time; t=time.time()-120; os.utime(sys.argv[1],(t,t))' %t/cache/llvmcache-foo

; This should remove it.
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --thinlto-cache-policy cache_size_bytes=32k:prune_interval=0s -o out %t.bc
; RUN: ls %t/cache | count 4

; Setting max number of files to 0 should disable the limit, not delete everything.
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --thinlto-cache-policy prune_after=0s:cache_size=0%:cache_size_files=0:prune_interval=0s -o out %t.bc
; RUN: ls %t/cache | count 4

; Delete everything except for the timestamp, "foo" and one cache file.
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --thinlto-cache-policy prune_after=0s:cache_size=0%:cache_size_files=1:prune_interval=0s -o out %t.bc
; RUN: ls %t/cache | count 3

; Check that we remove the least recently used file first.
; RUN: rm -fr %t/cache && mkdir %t/cache
; RUN: echo xyz > %t/cache/llvmcache-old
; RUN: touch -t 198002011200 %t/cache/llvmcache-old
; RUN: echo xyz > %t/cache/llvmcache-newer
; RUN: touch -t 198002021200 %t/cache/llvmcache-newer
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --thinlto-cache-policy prune_after=0s:cache_size=0%:cache_size_files=3:prune_interval=0s -o out %t.bc
; RUN: ls %t/cache | FileCheck %s

; CHECK-NOT: llvmcache-old
; CHECK: llvmcache-newer
; CHECK-NOT: llvmcache-old

; RUN: rm -fr %t/cache && mkdir %t/cache
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --save-temps -o out %t.bc -M | FileCheck %s --check-prefix=MAP
; RUN: ls out.lto.1.o out.lto.o
;; The saved files must have content on a cache miss...
; RUN: llvm-nm out.lto.o out.lto.1.o | FileCheck %s --check-prefix=NM
;; ... and on a cache hit.
; RUN: rm -f out.lto.o out.lto.1.o
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --save-temps -o out %t.bc
; RUN: llvm-nm out.lto.o out.lto.1.o | FileCheck %s --check-prefix=NM

; MAP: out.lto.o:(.text)
; MAP: out.lto.1.o:(.text)
; MAP: out.lto.1.o:(.text._start)

; NM: T _start

;; Check --lto-obj-path and --lto-emit-asm with a cold (miss) and warm (hit) cache.
; RUN: rm -fr %t/cache && mkdir %t/cache
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --lto-obj-path=%t/objpath -o out %t.bc
; RUN: llvm-nm %t/objpath %t/objpath1 | FileCheck %s --check-prefix=NM
; RUN: rm -f %t/objpath %t/objpath1
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --lto-obj-path=%t/objpath -o out %t.bc
; RUN: llvm-nm %t/objpath %t/objpath1 | FileCheck %s --check-prefix=NM

;; Reuse the same cache for assembly output: the output file type is part of
;; the cache key, so object and assembly entries must not collide.
; RUN: ls %t/cache/llvmcache-* | count 2
; RUN: rm -f out.lto.s out.lto.1.s
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --lto-emit-asm -shared -o out %t.bc
; RUN: cat out.lto.s out.lto.1.s | FileCheck %s --check-prefix=ASM
; RUN: ls %t/cache/llvmcache-* | count 4
; RUN: rm -f out.lto.s out.lto.1.s
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --lto-emit-asm -shared -o out %t.bc
; RUN: cat out.lto.s out.lto.1.s | FileCheck %s --check-prefix=ASM
; RUN: ls %t/cache/llvmcache-* | count 4

; ASM: _start:

;; Check that mllvm options participate in the cache key
; RUN: rm -rf %t/cache && mkdir %t/cache
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc
; RUN: ls %t/cache | count 3
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc -mllvm -enable-ml-inliner=default
; RUN: ls %t/cache | count 5

;; Adding another option results in 2 more cache entries
; RUN: rm -rf %t/cache && mkdir %t/cache
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc
; RUN: ls %t/cache | count 3
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc -mllvm -enable-ml-inliner=default
; RUN: ls %t/cache | count 5
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc -mllvm -enable-ml-inliner=default -mllvm -max-devirt-iterations=1
; RUN: ls %t/cache | count 7

;; Changing order may matter - e.g. if overriding -mllvm options - so we get 2 more entries
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc -mllvm -max-devirt-iterations=1 -mllvm -enable-ml-inliner=default
; RUN: ls %t/cache | count 9

;; Going back to a pre-cached order doesn't create more entries.
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc -mllvm -enable-ml-inliner=default -mllvm -max-devirt-iterations=1
; RUN: ls %t/cache | count 9

;; Different flag values matter
; RUN: rm -rf %t/cache && mkdir %t/cache
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc -mllvm -enable-ml-inliner=default -mllvm -max-devirt-iterations=2
; RUN: ls %t/cache | count 3
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc -mllvm -enable-ml-inliner=default -mllvm -max-devirt-iterations=1
; RUN: ls %t/cache | count 5

;; Same flag value passed to different flags matters, and switching the order
;; of the two flags matters.
; RUN: rm -rf %t/cache && mkdir %t/cache
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc -mllvm -enable-ml-inliner=default
; RUN: ls %t/cache | count 3
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc -mllvm -emit-dwarf-unwind=default
; RUN: ls %t/cache | count 5
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc -mllvm -enable-ml-inliner=default
; RUN: ls %t/cache | count 5
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc -mllvm -enable-ml-inliner=default -mllvm -emit-dwarf-unwind=default
; RUN: ls %t/cache | count 7
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc -mllvm -emit-dwarf-unwind=default -mllvm -enable-ml-inliner=default
; RUN: ls %t/cache | count 9

;; Incremental build: changing a function only invalidates its own partition.
;; foo/bar end up in partition 0 and _start in partition 1 (see MAP above).
; RUN: rm -rf %t/cache && mkdir %t/cache
; RUN: sed 's/ret i32 0/ret i32 1/' %s | llvm-as -o %t.modified.bc
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc
; RUN: ls %t/cache/llvmcache-* | count 2
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.modified.bc
; RUN: ls %t/cache/llvmcache-* | count 3

;; Partitions are not cached without --lto-partitions-use-thinlto-cache, or
;; when it is overridden by --no-lto-partitions-use-thinlto-cache.
; RUN: rm -rf %t/cache && mkdir %t/cache
; RUN: ld.lld --lto-partitions=2 --thinlto-cache-dir=%t/cache -o out %t.bc
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --no-lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache -o out %t.bc
; RUN: ls %t/cache | FileCheck %s --check-prefix=NOCACHE --allow-empty

;; --lto-emit-llvm disables partition caching, as the bitcode is emitted by a
;; hook that a cache hit would skip.
; RUN: rm -rf %t/cache && mkdir %t/cache
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --lto-emit-llvm -o %t/emit.bc %t.bc
; RUN: ls %t/cache | FileCheck %s --check-prefix=NOCACHE --allow-empty

;; Split DWARF (dwo_dir) disables partition caching, as a cache hit would not
;; produce the .dwo files.
; RUN: rm -rf %t/cache && mkdir %t/cache
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --plugin-opt=dwo_dir=%t/dwo -o out %t.bc
; RUN: ls %t/cache | FileCheck %s --check-prefix=NOCACHE --allow-empty

;; Hybrid Regular + ThinLTO link sharing the same cache: only the ThinLTO
;; module is cached, as partition caching is disabled when the combined index
;; is not empty.
; RUN: echo 'define void @baz() { ret void }' | opt -mtriple=x86_64-unknown-linux-gnu -module-hash -module-summary -o %t.thin.bc
; RUN: rm -rf %t/cache && mkdir %t/cache
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --undefined=baz -o out %t.bc %t.thin.bc
; RUN: ls %t/cache/llvmcache-* | count 1

;; Cache pruning warnings only account for the files created by this link.
; RUN: rm -rf %t/cache && mkdir %t/cache
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --thinlto-cache-policy=prune_interval=0s:cache_size_files=3 -o out %t.bc 2>&1 | FileCheck %s --check-prefix=WARN --allow-empty
; RUN: ld.lld --lto-partitions=2 --lto-partitions-use-thinlto-cache --thinlto-cache-dir=%t/cache --thinlto-cache-policy=prune_interval=0s:cache_size_files=1 -o out %t.bc 2>&1 | FileCheck %s --check-prefixes=NUM,WARN

; NOCACHE-NOT: llvmcache-

; NUM: warning: ThinLTO cache pruning happens since the number of{{.*}}--thinlto-cache-policy
; WARN-NOT: warning: ThinLTO cache pruning happens{{.*}}--thinlto-cache-policy

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define void @foo() {
  call void @bar()
  ret void
}

define void @bar() {
  call void @foo()
  ret void

}
define i32 @_start() {
entry:
  ret i32 0
}
