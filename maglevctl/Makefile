# maglevctl -- build
#   make          build/libmaglevctl.so (pose networks with TensorRT on the GPU and ONNX Runtime on the CPU)
#   make test     smoke test (tests/smoke.c)
#   make clean
# Needs: TensorRT 11 (pip install tensorrt; or make TRT_LIB=<dir with libnvinfer.so.11>), the CUDA 13 runtime headers
# (sh tools/fetch_cuda_headers.sh; or make CUDA_HOME=<CUDA 13 toolkit>). ONNX Runtime is in third_party/onnxruntime.
CXX ?= g++
CC ?= gcc
BUILD ?= build
PY ?= python3
TRT_LIB ?= $(shell $(PY) -c "import tensorrt_libs, os; print(os.path.dirname(tensorrt_libs.__file__))" 2>/dev/null)
CUDA_HOME ?= $(firstword $(wildcard $(abspath third_party/cuda/nvidia/cu13)) $(wildcard /usr/local/cuda))
CUDA_LIBDIR := $(firstword $(wildcard $(CUDA_HOME)/lib64) $(CUDA_HOME)/lib)
ORT_HOME := $(abspath third_party/onnxruntime)

ifeq ($(wildcard $(CUDA_HOME)/include/crt/host_defines.h),)
$(error CUDA 13 runtime headers not found: sh tools/fetch_cuda_headers.sh, or make CUDA_HOME=<toolkit>)
endif
ifeq ($(TRT_LIB),)
$(error TensorRT libraries not found: pip install tensorrt, or make TRT_LIB=<dir with libnvinfer.so.11>)
endif

CXXFLAGS := -std=c++17 -O3 -fPIC -mavx2 -mfma -fvisibility=hidden -Wall -Wextra -Wno-unused-parameter \
            -isystem third_party/tensorrt/include -isystem $(CUDA_HOME)/include -isystem $(ORT_HOME)/include
LDFLAGS := -shared -Wl,--no-undefined
LDLIBS := -L$(TRT_LIB) -l:libnvinfer.so.11 -l:libnvonnxparser.so.11 -Wl,-rpath,$(TRT_LIB) \
          $(CUDA_LIBDIR)/libcudart_static.a -ldl -lrt -lpthread \
          -L$(ORT_HOME)/lib -lonnxruntime -Wl,-rpath,$(ORT_HOME)/lib

OBJS := $(addprefix $(BUILD)/, maglevctl.o controller.o gauss_newton.o network.o wrench_to_currents.o)
HDRS := include/maglevctl.h $(wildcard src/*.hpp src/*.h third_party/nc/*.h)

all: $(BUILD)/libmaglevctl.so

$(BUILD)/libmaglevctl.so: $(OBJS)
	$(CXX) $(LDFLAGS) -o $@ $(OBJS) $(LDLIBS)

$(BUILD)/%.o: src/%.cpp $(HDRS) Makefile
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/smoke: tests/smoke.c $(BUILD)/libmaglevctl.so
	$(CC) -O2 -Iinclude tests/smoke.c -L$(BUILD) -lmaglevctl -Wl,-rpath,'$$ORIGIN' -o $@

test: $(BUILD)/smoke
	cd $(BUILD) && ./smoke ../configs/apm4330.ini

clean:
	rm -rf $(BUILD)

.PHONY: all test clean
