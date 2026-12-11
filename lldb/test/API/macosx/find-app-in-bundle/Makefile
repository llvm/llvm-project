C_SOURCES := main.c
EXE := TestApp
all: clean TestApp.app/Contents/MacOS/TestApp

include Makefile.rules

TestApp.app/Contents/MacOS/TestApp: $(EXE) $(DSYM)
	cp -r $(SRCDIR)/TestApp.app .
	rm -f TestApp.app/Contents/MacOS/.empty
	mv TestApp TestApp.app/Contents/MacOS/TestApp
	mv TestApp.dSYM TestApp.app.dSYM
ifneq "$(CODESIGN)" ""
	$(CODESIGN) -fs - TestApp.app/Contents/MacOS/TestApp
endif

clean::
	rm -rf $(EXE) TestApp.app TestApp.app.dSYM
