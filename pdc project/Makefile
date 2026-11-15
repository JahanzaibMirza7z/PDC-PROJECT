CXX      := g++
CXXFLAGS := -O3 -fopenmp -march=native -std=c++17 -Wall -Wextra -Wpedantic
LDFLAGS  := -fopenmp
PYTHON   := python

TARGET   := bin/matmul.exe
SRCS     := src/main.cpp
HEADERS  := src/matmul.hpp

.PHONY: all clean test tune bench plot

all: $(TARGET)

$(TARGET): $(SRCS) $(HEADERS)
	@if not exist bin mkdir bin
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

test: $(TARGET)
	$(TARGET) --mode test

tune: $(TARGET)
	$(TARGET) --mode tune --size 2048 --runs 3 --threads 12 --schedule dynamic

bench: $(TARGET)
	$(PYTHON) scripts/run_benchmarks.py

plot:
	$(PYTHON) scripts/plot_results.py

clean:
	@if exist bin rmdir /s /q bin
