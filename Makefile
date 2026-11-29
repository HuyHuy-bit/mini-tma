.PHONY: compile test
.NOTPARALLEL:
.DEFAULT_GOAL := compile

test: test_matadd test_matmul test_div test_matmul16 test_shared test_matmul16_tiled test_matmul16_coarse

test_%: compile
	iverilog -o build/sim.vvp -s gpu -g2012 build/gpu.v
	@set -e; \
	trace=$$(mktemp test/logs/log_$$(date +%Y%m%d%H%M%S)_$*_XXXXXX.txt); \
	: > results.xml; \
	GPU_TRACE="$$trace" LIBPYTHON_LOC=$$(cocotb-config --libpython) MODULE=test.test_$* \
		vvp -M $$(cocotb-config --lib-dir) -m libcocotbvpi_icarus build/sim.vvp; \
	python3 -c 'from pathlib import Path; from cocotb.runner import check_results_file; check_results_file(Path("results.xml"))'; \
	python3 analysis/parse_log.py "$$trace"

build:
	mkdir -p $@

compile: | build
	@echo '`timescale 1ns/1ns' > build/gpu.tmp.v
	sv2v src/*.sv >> build/gpu.tmp.v
	mv build/gpu.tmp.v build/gpu.v

compile_%: | build
	sv2v -w build/$*.v src/$*.sv

show_%: %.vcd %.gtkw
	gtkwave $^
