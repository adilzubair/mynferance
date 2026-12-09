CXX ?= clang++
CXXFLAGS = -std=c++20 -O3 -fobjc-arc -Wall -Wno-unused-function -Isrc
LDFLAGS = -framework Metal -framework Foundation

SRCS = src/engine.mm src/main.mm
HDRS = src/engine.hpp src/gguf.hpp src/tokenizer.hpp src/unicode_tables.hpp src/tree.hpp src/repack.hpp

bin/mynf: $(SRCS) $(HDRS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(SRCS) $(LDFLAGS) -o $@

clean:
	rm -rf bin

.PHONY: clean
