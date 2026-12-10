# mynf: build with `make`, install with `make install` (PREFIX=/usr/local by default).

CXX      ?= clang++
PREFIX   ?= /usr/local
VERSION  := $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)

CXXFLAGS = -std=c++20 -O3 -fobjc-arc -Wall -Wno-unused-function -Isrc -Ibuild -DMYNF_VERSION=\"$(VERSION)\"
LDFLAGS  = -framework Metal -framework Foundation

SRCS  = src/engine.mm src/main.mm
HDRS  = src/engine.hpp src/gguf.hpp src/tokenizer.hpp src/unicode_tables.hpp src/tree.hpp src/repack.hpp
# Metal sources, compiled by the GPU driver at start-up. They are embedded in the binary in this order.
METAL = src/kernels.metal src/fused.metal src/moe_mpp.metal src/dflash.metal

.PHONY: all install uninstall bench clean help

all: bin/mynf

bin/mynf: $(SRCS) $(HDRS) build/metal_source.inc
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(SRCS) $(LDFLAGS) -o $@

build/metal_source.inc: $(METAL)
	@mkdir -p build
	@rm -f build/mynf.metal
	@for f in $(METAL); do cat $$f >> build/mynf.metal; printf '\n' >> build/mynf.metal; done
	@cd build && xxd -i mynf.metal > metal_source.inc

install: bin/mynf
	install -d $(DESTDIR)$(PREFIX)/bin
	install -m 755 bin/mynf $(DESTDIR)$(PREFIX)/bin/mynf

uninstall:
	rm -f $(DESTDIR)$(PREFIX)/bin/mynf

bench: bin/mynf
	bench/run.sh

clean:
	rm -rf bin build

help:
	@echo "make            build bin/mynf"
	@echo "make install    install to \$$PREFIX/bin (PREFIX=$(PREFIX))"
	@echo "make uninstall  remove the installed binary"
	@echo "make bench      run the decode benchmark (bench/run.sh)"
	@echo "make clean      remove build output"
