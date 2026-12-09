C_SOURCES := main.c

include Makefile.rules

# A stripped a.out, with no .symtab, whose symbols are in a.out.debug, which
# LLDB finds through .gnu_debuglink.
all: a.out.debug
a.out.debug: a.out
	$(OBJCOPY) --only-keep-debug a.out a.out.debug
	$(OBJCOPY) --strip-all --add-gnu-debuglink=a.out.debug a.out a.out
	$(call TOUCH,a.out.debug)
