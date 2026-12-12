; Check that InternalizePass internalizes GlobalIFunc symbols not in the
; public API list.
; RUN: opt < %s -passes=internalize -internalize-public-api-list main,preserved_ifunc -S | FileCheck %s

@internalized_ifunc = ifunc void (), ptr @resolver
; CHECK: @internalized_ifunc = internal ifunc void (), ptr @resolver

@hidden_ifunc = hidden ifunc void (), ptr @resolver
; CHECK: @hidden_ifunc = internal ifunc void (), ptr @resolver

@preserved_ifunc = ifunc void (), ptr @resolver
; CHECK: @preserved_ifunc = ifunc void (), ptr @resolver

@private_ifunc = private ifunc void (), ptr @resolver
; CHECK: @private_ifunc = private ifunc void (), ptr @resolver

define internal ptr @resolver() {
  ret ptr @impl
}

define internal void @impl() {
  ret void
}

define void @main() {
  call void @internalized_ifunc()
  call void @hidden_ifunc()
  call void @private_ifunc()
  ret void
}
; CHECK: define void @main() {
