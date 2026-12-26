OBJC_SOURCES := main.m NoDebugInfo.m
LD_EXTRAS := -framework Foundation

include Makefile.rules

NoDebugInfo.o: NoDebugInfo.m
	$(CC) $(CFLAGS_NO_DEBUG) -c -o $@ $<
