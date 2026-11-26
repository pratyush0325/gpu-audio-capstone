NVCC ?= nvcc
CXX = g++
CUDA_ROOT ?= /usr/local/cuda
CXXFLAGS = -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off
NVCCFLAGS = -std=c++17 -O3 --fmad=false -Xcompiler=-ffp-contract=off

.PHONY: build test run clean
build: build/audio_analyzer

build/audio_analyzer: src/main.cc src/audio_io.cc src/cpu_fft.cc src/gpu_spectrum.cu src/audio.h
	mkdir -p build
	$(NVCC) $(NVCCFLAGS) -Isrc src/main.cc src/audio_io.cc src/cpu_fft.cc src/gpu_spectrum.cu -L$(CUDA_ROOT)/lib64 -L$(CUDA_ROOT)/lib -lcufft -o $@

build/cpu_tests: tests/cpu_tests.cc src/cpu_fft.cc src/audio.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc tests/cpu_tests.cc src/cpu_fft.cc -o $@

test: build/cpu_tests
	./build/cpu_tests

run:
	bash run.sh

clean:
	rm -rf build
