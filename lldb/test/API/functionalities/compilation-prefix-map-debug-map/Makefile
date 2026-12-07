C_SOURCES := main.c
MAKE_DSYM := NO
LD_EXTRAS := a/objs/a.o b/objs/b.o

include Makefile.rules

a.out: a/objs/a.o b/objs/b.o a/compilation-prefix-map.json \
       b/compilation-prefix-map.json

# Build a.c and b.c like two targets of a build system that remap their own
# source directory to the same prefix, and record the mapping in a
# compilation-prefix-map.json in a parent directory of their object files.
# There is no dSYM and no map next to a.out, so the maps can only be found
# through the object files in the debug map.
a/objs/a.o: $(SRCDIR)/a/a.c
	mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -fdebug-prefix-map=$(SRCDIR)/a=/fake/src -c -o $@ $<

b/objs/b.o: $(SRCDIR)/b/b.c
	mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -fdebug-prefix-map=$(SRCDIR)/b=/fake/src -c -o $@ $<

a/compilation-prefix-map.json b/compilation-prefix-map.json: %/compilation-prefix-map.json:
	mkdir -p $(dir $@)
	printf '{ "/fake/src": "%s" }' "$(SRCDIR)/$*" > $@
