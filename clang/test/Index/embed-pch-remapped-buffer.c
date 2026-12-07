// Check that an #embed or __has_embed whose contents were overridden is not
// considered out of date because the file on disk differs, but sees the right
// size.

// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: c-index-test -write-pch %t/prefix.pch -remap-file="%t/data.bin,%t/remapped.bin" -remap-file="%t/probe.bin,%t/empty.bin" -std=c23 -x c-header %t/prefix.h
// RUN: c-index-test -write-pch %t/tu.ast -Xclang -include-pch -Xclang %t/prefix.pch -std=c23 -x c %t/tu.c

//--- prefix.h
static const char data[] = {
#embed "data.bin"
};

#if __has_embed("probe.bin") != __STDC_EMBED_EMPTY__
#error probe.bin should be empty after remapping
#endif

//--- data.bin
x
//--- remapped.bin
remapped contents that are longer than the file on disk

//--- probe.bin
not empty on disk
//--- empty.bin
//--- tu.c
// The sizes are very different, so this is independent of line endings.
_Static_assert(sizeof(data) > 40, "");
