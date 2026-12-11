# maglevtraj -- build: make (build/libmaglevtraj.so), make clean. No dependencies besides a C++17 compiler.
CXX ?= g++
BUILD ?= build
CXXFLAGS := -std=c++17 -O2 -fPIC -fvisibility=hidden -Wall -Wextra -Wno-unused-parameter
OBJS := $(addprefix $(BUILD)/, maglevtraj.o program.o motion_profile.o)
HDRS := include/maglevtraj.h $(wildcard src/*.hpp)

all: $(BUILD)/libmaglevtraj.so

$(BUILD)/libmaglevtraj.so: $(OBJS)
	$(CXX) -shared -Wl,--no-undefined -o $@ $(OBJS)

$(BUILD)/%.o: src/%.cpp $(HDRS) Makefile
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
