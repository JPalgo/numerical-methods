CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -pedantic

PROGRAMS = iterative_solvers power_deflation

.PHONY: all test clean

all: $(PROGRAMS)

%: %.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

test: all
	./iterative_solvers
	./power_deflation

clean:
	rm -f $(PROGRAMS) $(addsuffix .exe,$(PROGRAMS))
