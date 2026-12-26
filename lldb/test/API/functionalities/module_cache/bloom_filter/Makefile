C_SOURCES := main.c

# main.c has a weak reference to a symbol that doesn't exist.
ifeq "$(OS)" "Darwin"
	LD_EXTRAS := -Wl,-undefined,dynamic_lookup
endif

include Makefile.rules
