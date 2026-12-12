C_SOURCES := main.c

# The test checks that nothing reads a.out's Mach-O header and load commands
# from the process. A read of the start of __text grows down to a memory cache
# line, so __text must start at least a line after the load commands. Without
# padding it starts right after them on x86_64.
LD_EXTRAS := -Wl,-headerpad,0x400

include Makefile.rules
