.PHONY: compile test unit_% verilator-check
.NOTPARALLEL:
.DEFAULT_GOAL := compile

TMA_SETUP_CYCLES ?= 0
WARPS_PER_CORE ?= 1
THREADS_PER_BLOCK ?= 4
RANDOM_SEED ?= 1

test: unit_tma test_matadd test_matmul test_div test_matmul16 test_shared test_scoreboard test_matmul16_tiled test_matmul16_tiled_db test_matmul16_coarse test_tma test_matmul16_tma test_matmul16_tma_db
	$(MAKE) unit_tma TMA_SETUP_CYCLES=3

test_%: compile
	iverilog -o build/sim.vvp -s gpu -g2012 -Pgpu.TMA_SETUP_CYCLES=$(TMA_SETUP_CYCLES) -Pgpu.WARPS_PER_CORE=$(WARPS_PER_CORE) -Pgpu.THREADS_PER_BLOCK=$(THREADS_PER_BLOCK) build/gpu.v
	@set -e; \
	trace=$$(mktemp test/logs/log_$$(date +%Y%m%d%H%M%S)_$*_XXXXXX.txt); \
	: > results.xml; \
	GPU_TRACE="$$trace" LIBPYTHON_LOC=$$(cocotb-config --libpython) MODULE=test.test_$* \
		vvp -M $$(cocotb-config --lib-dir) -m libcocotbvpi_icarus build/sim.vvp; \
	python3 -c 'from pathlib import Path; from cocotb.runner import check_results_file; check_results_file(Path("results.xml"))'; \
	python3 analysis/parse_log.py "$$trace"

unit_%: | build
	@echo '`timescale 1ns/1ns' > build/$*.tmp.v
	sv2v src/$*.sv >> build/$*.tmp.v
	mv build/$*.tmp.v build/$*.v
	iverilog -o build/$*.vvp -s $* -g2012 -P$*.SETUP_CYCLES=$(TMA_SETUP_CYCLES) -P$*.WARPS=$(WARPS_PER_CORE) build/$*.v
	@set -e; \
	: > results.xml; \
	RANDOM_SEED=$(RANDOM_SEED) LIBPYTHON_LOC=$$(cocotb-config --libpython) MODULE=test.unit_$* \
		vvp -M $$(cocotb-config --lib-dir) -m libcocotbvpi_icarus build/$*.vvp; \
	python3 -c 'from pathlib import Path; from cocotb.runner import check_results_file; check_results_file(Path("results.xml"))'

build:
	mkdir -p $@

compile: | build
	@echo '`timescale 1ns/1ns' > build/gpu.tmp.v
	sv2v src/*.sv >> build/gpu.tmp.v
	mv build/gpu.tmp.v build/gpu.v

compile_%: | build
	sv2v -w build/$*.v src/$*.sv

# No-TMA control: src/ minus the engine and its controller ports.
build/gpu_notma.v: src/*.sv synth/notma.patch | build
	rm -rf build/notma_src && cp -r src build/notma_src
	patch -s -d build/notma_src -p1 < synth/notma.patch
	rm build/notma_src/tma.sv
	echo '`timescale 1ns/1ns' > $@.tmp
	sv2v build/notma_src/*.sv >> $@.tmp
	mv $@.tmp $@

verilator-check: compile
	$(CURDIR)/.venv/bin/python sim/verify_gate.py

show_%: %.vcd %.gtkw
	gtkwave $^
