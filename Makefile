SHELL := /bin/bash

# =========================================================================
# SIENNA VERIFICATION MAKEFILE CONFIGURATION
# =========================================================================
N    ?= 16
TILE ?= 4
# Number format of every build, regression, test and model run: FMT=fp32 (default), bf16 or int8, through commonLib's fmt.mk below.
LANES      ?= 32
COLLAPSE_K ?= 1
# GEN_PKG=0 builds the test_config_pkg.sv already on disk (scripts that write their own); pkg-geometry still checks its N, TILE_SIZE, NUM_LANES and COLLAPSE_K.
GEN_PKG ?= 1
# Interpreter for the Python flows; tflite and model need the tflite package, e.g. PYTHON=<venv>/bin/python.
PYTHON ?= python3
# The MLPerf Tiny models make model and the model points run: models/ (NOTICE: sources, licenses, the inputs not committed); MODEL_DIR=<d> picks another.
MODEL_DIR ?= $(PRJ_DIR)/models
# Inferences per model in make model; make regression runs 3.
MODEL_COUNT ?= 1
# The models make model runs (names in model_runner.MODELS): the four MLPerf Tiny models, selu (the SELU convnet make selu-model trains), bert (BERT-Tiny,
# models/fetch_bert_tiny.sh) and lstm (the ECG5000 LSTM make lstm-model trains); a model whose files are absent is skipped by name. TIER is the lanes'
# accuracy tier (0: 1%, 1: 5%, 2: 10%); BERT_SEQ the tokens per sentence, LSTM_BATCH the heartbeats per inference. FMT=int8 runs the MLCommons int8 models.
MODELS ?= resnet8,ad01,kws,vww,selu,bert,lstm
TIER ?= 0
BERT_SEQ ?= 128
LSTM_BATCH ?= 64
# make regression: SMALL=1 runs N = 8 and 16 only; REG_DIR holds one result (.log, .json) per point and the table.
SMALL ?= 0
QUICK ?= 0
# Register stages on sienna_top's host, staging, result and output links (L0, L1, L3, L9), a TB_sienna parameter; 0 is wires.
LINK_STAGES ?= 0

# make regression: only SMALL= and FMT= on make's command line narrow it, not exported ones.
REG_SMALL = $(if $(filter command line,$(origin SMALL)),$(SMALL),0)
REG_FMT   = $(if $(filter command line,$(origin FMT)),$(FMT))
ifneq ($(filter-out 0 1,$(REG_SMALL))$(words $(REG_SMALL)),1)
$(error Invalid SMALL=$(SMALL): must be 0 or 1)
endif

# COLLAPSE_K is 0 or 1; TB_sienna's pipeline mode (perf-analysis included) and the layer contract's model, gemm and tflite runs take it from the package (the guard checks it), pack and make regression's points do not.
ifneq ($(filter-out 0 1,$(COLLAPSE_K))$(words $(COLLAPSE_K)),1)
$(error Invalid COLLAPSE_K=$(COLLAPSE_K): must be 0 or 1)
endif
ifeq ($(COLLAPSE_K),0)
ifneq ($(filter pack regression regression-summary regression/%,$(MAKECMDGOALS)),)
$(error COLLAPSE_K=0 reaches TB_sienna's pipeline mode and the layer contract's model, gemm and tflite runs: pack refuses it (a_pack_collapsed) and make regression's points choose their own)
endif
endif

# Project Structure
PRJ_DIR     = $(shell pwd)
SRC_DIR     = $(PRJ_DIR)/src
TB_DIR      = $(PRJ_DIR)/testbenches
SM_DIR      = $(PRJ_DIR)/SystolicMesh/src
SM_LIB_DIR  = $(PRJ_DIR)/SystolicMesh/commonLib
GPNAE_DIR   = $(PRJ_DIR)/GPNAE/src
MAXPOOL_DIR = $(SRC_DIR)/pool
DROPOUT_DIR = $(SRC_DIR)/dropout

# FMT ?= fp32; any value but fp32, bf16 or int8 stops make; FMT_DEF is the build's +define+FMT_<FMT>, which fmt_pkg reads.
# A command-line FMT_DEF= builds with no define, which must elaborate fp32 (make regression's default point).
include $(SM_LIB_DIR)/scripts/fmt.mk
# SIM ?= verilator, or vcs (commonLib's sim.mk: plain VCS builds; TRACE=vcd, XPROP=1, RANDINIT=1); every Python flow reads it as SIENNA_SIM.
VCS_LINT_BASELINE = $(PRJ_DIR)/vcs_lint_baseline.txt
include $(SM_LIB_DIR)/scripts/sim.mk
export SIENNA_SIM := $(SIM)

# Toolchain
VERILATOR = verilator
VCS       = vcs
WAVE      = surfer

TEST ?=
ACTIVATION ?= tanh
# make pkg (and every build through it) writes this test; it runs in every format.
PKG_TEST = $(or $(TEST),matmul_relu_nopool)

TOP_FILES = \
	top/sienna_top.sv \
	pipeline/sienna_sched.sv \
	pipeline/sienna_pipe.sv \
	lanes/requant_lanes.sv \
	lanes/add_lanes.sv

SM_FILES = \
	mem/row_writer.sv \
	top/SystolicMesh.sv \
	top/SystolicArray.sv \
	mem/MeshOutputSram.sv \
	mem/MeshOutputBanked.sv \
	engine/ProcessingElement.sv \
	engine/AccumulationUnit.sv

SM_LIB_FILES = \
	Arithmetic/src/multipliers/R4Booth.sv \
	Arithmetic/src/multipliers/karatsubaUnsigned.sv \
	Arithmetic/src/multipliers/fp32Multiplier.sv \
	Arithmetic/src/multipliers/intMultiplier.sv \
	Arithmetic/src/adders/LZC.sv \
	Arithmetic/src/adders/fp32Adder.sv \
	Arithmetic/src/adders/intAdder.sv \
	Arithmetic/src/quantized/int8Requantizer.sv \
	Arithmetic/src/quantized/int8QuantizedAdder.sv \
	Arithmetic/src/fmt/fmt_mul.sv \
	Arithmetic/src/fmt/fmt_add.sv \
	Arithmetic/src/multipliers/bf16Multiplier.sv \
	Arithmetic/src/multipliers/bf16WideMultiplier.sv \
	Arithmetic/src/multipliers/int8Multiplier.sv \
	Arithmetic/src/adders/bf16Adder.sv \
	Arithmetic/src/adders/int32Adder.sv \
	Arithmetic/src/converters/fp32ToBf16.sv \
	Arithmetic/src/multipliers/intMulPipe.sv \
	Arithmetic/src/multipliers/int16Multiplier.sv \
	Arithmetic/src/multipliers/int24Multiplier.sv

# The gpnae lane (GPNAE's own files; the units it picks are commonLib's, above).
GPNAE_FILES = \
	lane/gpnae_pkg.sv \
	link/lane_link.sv \
	mac/fixedPointMultiplyAdd.sv \
	lane/gpnae_horner.sv \
	mac/barrel_mac.sv \
	lane/gpnae_exp_split.sv \
	memory/gpnae_coef_def_pkg.sv \
	memory/gpnae_coef_mem.sv \
	memory/gpnae_desc_tab.sv \
	lane/gpnae_act_in.sv \
	lane/gpnae_post.sv \
	lane/gpnae_tail.sv \
	lane/gpnae.sv

MAXPOOL_FILES = \
	Maxpool_2D.sv \
	ps_mq.sv \
	pool_stream.sv

DROPOUT_FILES = \
	dropout.sv

CREDIT_FILES = \
	credit_link_if.sv \
	credit_counter.sv \
	credit_reg.sv \
	credit_link_checker.sv

MEMORY_FILES = \
	ram/ram_mwnr.sv \
	ram/ram_1rw_sync.sv \
	ram/ram_1w1r_sync.sv \
	fifo/fifo_1w1r_fwft_credit.sv \
	fifo/fifo_1w1r_rdlat2_peek.sv

# gpnae_pkg compiles right after the format package: sienna_pipe declares gpnae_pkg types (C14's descriptor tables), and VCS and xsim
# take a package only once it is compiled (Verilator resolves the order itself, so its lint passed): as src/sienna_rtl.f has it.
DESIGN_FILES = \
	$(SM_LIB_DIR)/Arithmetic/src/fmt/fmt_pkg.sv \
	$(GPNAE_DIR)/lane/gpnae_pkg.sv \
	$(addprefix $(SM_LIB_DIR)/Credit/src/,$(CREDIT_FILES)) \
	$(addprefix $(SM_LIB_DIR)/Memory/src/,$(MEMORY_FILES)) \
	$(addprefix $(SRC_DIR)/,$(TOP_FILES)) \
	$(addprefix $(SM_DIR)/,$(SM_FILES)) \
	$(addprefix $(SM_LIB_DIR)/,$(SM_LIB_FILES)) \
	$(addprefix $(GPNAE_DIR)/,$(filter-out lane/gpnae_pkg.sv,$(GPNAE_FILES))) \
	$(addprefix $(MAXPOOL_DIR)/,$(MAXPOOL_FILES)) \
	$(addprefix $(DROPOUT_DIR)/,$(DROPOUT_FILES))

# Testbench
# TB_PKG_FILES compiles before TESTBENCH: a package must be declared before it is imported.
TB_PKG_FILES = test_config_pkg.sv
PKG_FILE     = $(TB_DIR)/$(TB_PKG_FILES)
TESTBENCH  = TB_sienna.sv
TOP_MODULE = TB_sienna
# TB_MODE picks TB_sienna's MODE (-GMODE, as the mesh bench takes MATRIX_SIZE): pipeline (0, the default: the pipeline regression on the set
# contract), layer (1: model_runner's layer engine, the layer contract), sets (2: model_runner's set engine) or copies (3: COPIES copies).
TB_MODE  ?= pipeline
TB_MODES  = pipeline layer sets copies
ifneq ($(words $(TB_MODE))$(filter $(TB_MODE),$(TB_MODES)),1$(TB_MODE))
$(error TB_MODE=$(TB_MODE): one of $(TB_MODES))
endif
MODE_pipeline = 0
MODE_layer    = 1
MODE_sets     = 2
MODE_copies   = 3
TB_MODE_NUM   = $(MODE_$(TB_MODE))
# Each mode builds under its own name (Verilator's --prefix, VCS's -o), so a flow that runs two modes keeps both builds in one directory.
BUILD_NAME = $(TOP_MODULE)_$(TB_MODE)

VERILATOR_DIR = $(PRJ_DIR)/Verilator

# Very large meshes put thousands of PEs into a few generated functions that -Os takes hours on; OPT_FAST=-O0 builds in minutes.
OPT_FAST ?= -Os
# Simulation threads; several simulations at once each need fewer (Verilator's threads spin, so oversubscribed runs crawl).
SIM_THREADS ?= $(shell nproc)
VCS_DIR       = $(PRJ_DIR)/VCS

TRACE ?= 0

# ccache 3.7 here served corrupted objects that segfaulted at start-up; USE_CCACHE=1 opts back in.
USE_CCACHE ?= 0
ifeq ($(USE_CCACHE),0)
export CCACHE_DISABLE := 1
endif


ifeq ($(filter $(TRACE),0 vcd fst),)
$(error Invalid TRACE=$(TRACE) — must be one of: 0, vcd, fst)
endif

ifeq ($(TRACE),fst)
TRACE_FILE = TB_sienna.fst
else ifeq ($(TRACE),vcd)
TRACE_FILE = TB_sienna.vcd
else
TRACE_FILE =
endif

MEM_PATTERNS := *.mem *.hex

MEM_DIRS := \
	$(PRJ_DIR) \
	$(SRC_DIR) \
	$(TB_DIR) \
	$(SM_DIR) \
	$(GPNAE_DIR) \
	$(MAXPOOL_DIR) \
	$(DROPOUT_DIR)

define copy_mem_files
	@echo "-- Copying memory/config files into $(1)"
	@mkdir -p $(1)
	@copied=0; \
	for d in $(MEM_DIRS); do \
		for p in $(MEM_PATTERNS); do \
			if ls $$d/$$p 1>/dev/null 2>&1; then \
				cp $$d/$$p $(1)/; \
				echo "   Copied $$p from $$d"; \
				copied=1; \
			fi; \
		done; \
	done; \
	if [ $$copied -eq 0 ]; then echo "   (no *.mem/*.hex found)"; fi
	@$(PYTHON) $(PRJ_DIR)/GPNAE/scripts/gpnae_model.py contents $(FMT) $(1)/coef_default.mem && echo "   Wrote coef_default.mem ($(FMT) reset image, TB_sienna's coefficient-image check)"
endef

# One verilation thread: Verilator 5.035 at -j 8 segfaulted in 3 of 63 pipeline bench builds on od-r7a-2xl (0 of 96 at -j 1, same wall time); the C++ build keeps every core.
VERILATOR_FLAGS = \
	--timing \
	--assert \
	--top-module $(TOP_MODULE) \
	--prefix V$(BUILD_NAME) \
	-GMODE=$(TB_MODE_NUM) \
	--threads $(SIM_THREADS) \
	-j 1 \
	--build-jobs $(shell nproc) \
	--output-split 20000 \
	--output-split-cfuncs 20000 \
	--output-groups 64 \
	-Wno-UNOPTTHREADS \
	-MAKEFLAGS OPT_FAST=$(OPT_FAST) \
	--sv \
	-I$(SRC_DIR)/top \
	-I$(TB_DIR)/top \
	-I$(SM_DIR) \
	-I$(SM_LIB_DIR) \
	-I$(GPNAE_DIR) \
	-I$(MAXPOOL_DIR) \
	-I$(DROPOUT_DIR) \
	--Mdir $(VERILATOR_DIR) \
	--Wno-WIDTHTRUNC \
	--Wno-WIDTHEXPAND \
	--Wno-WIDTHCONCAT \
	--Wno-CASEINCOMPLETE \
	--Wno-SELRANGE \
	--Wno-LATCH \
	--Wno-REALCVT \
	--Wno-SHORTREAL \
	--Wno-TIMESCALEMOD \
	--Wno-UNSIGNED

# The build's precision define, which fmt_pkg's map and the math modules read.
VERILATOR_FLAGS += $(FMT_DEF)

# Hook for one-off defines, e.g. make verilator EXTRA_FLAGS=-DBACK_TO_BACK; SIM_ARGS go to the simulator (e.g. +verilator+rand+reset+2)
VERILATOR_FLAGS += $(EXTRA_FLAGS)
# LARGE_CODE=1: the large code model, for a binary past 2 GB (collapse-k 0 at N = 64: regression.py sets it there); --no-relax as ld cannot relax GOTPCREL past 2 GB.
LARGE_CODE ?= 0
ifeq ($(LARGE_CODE),1)
VERILATOR_FLAGS += -CFLAGS -mcmodel=large -CFLAGS -fno-pie -LDFLAGS -no-pie -LDFLAGS -Wl,--no-relax
endif
ifneq ($(LINK_STAGES),0)
VERILATOR_FLAGS += -GLINK_STAGES=$(LINK_STAGES)
endif

ifeq ($(TRACE),fst)
VERILATOR_FLAGS += --trace-fst --trace-structs --trace-max-array 2048 --trace-max-width 1024 -DENABLE_TRACE -DTRACE_FST
else ifeq ($(TRACE),vcd)
VERILATOR_FLAGS += --trace --trace-structs --trace-max-array 2048 --trace-max-width 1024 -DENABLE_TRACE
endif

# VCS: the same include paths and define, EXTRA_FLAGS' -G as -pvalue+ and -D as +define+, LINK_STAGES; sim.mk keeps it plain (TRACE=vcd adds waveforms).
VCS_FLAGS = +incdir+$(SRC_DIR)/top +incdir+$(TB_DIR)/top +incdir+$(SM_DIR) +incdir+$(SM_LIB_DIR) +incdir+$(GPNAE_DIR) +incdir+$(MAXPOOL_DIR) +incdir+$(DROPOUT_DIR) \
	$(FMT_DEF) -pvalue+$(TOP_MODULE).MODE=$(TB_MODE_NUM) $(call vcs_g,$(TOP_MODULE),$(filter -G%,$(EXTRA_FLAGS))) $(patsubst -D%,+define+%,$(filter -D%,$(EXTRA_FLAGS))) \
	$(filter +define+%,$(EXTRA_FLAGS)) $(if $(filter-out 0,$(LINK_STAGES)),-pvalue+$(TOP_MODULE).LINK_STAGES=$(LINK_STAGES))
# A VCS build is <VCS_DIR>/<BUILD_NAME>_sim, run in VCS_DIR as Verilator's in VERILATOR_DIR; its key hashes every source and include file, as BUILD_KEY's dependency list does.
VCS_BIN = $(VCS_DIR)/$(BUILD_NAME)_sim
VCS_BUILD_KEY = { for f in $(sort $(DESIGN_FILES) $(TB_DIR)/top/$(TESTBENCH) $(wildcard $(TB_DIR)/top/*.svh $(SRC_DIR)/top/*.svh)); do md5sum "$$f"; done; \
	awk '!($$1 == "localparam" && $$3 ~ /^($(subst $(space),|,$(TB_KNOBS)))$$/)' $(PKG_FILE); \
	echo '$(TOP_MODULE) $(VCS_OPTS) $(VCS_FLAGS)'; }

default: help

help:
	@echo "=== SIENNA ==="
	@echo "  FMT=fp32|bf16|int8 picks the number format (default fp32); N, TILE, LANES the mesh size, tile size and lanes (default 16, 4, 32)."
	@echo ""
	@echo "  make regression SMALL=1           - every test at N = 8 and 16 (FMT=<f> narrows it to one format)"
	@echo "  make regression                   - every test at N = 8 to 64 (use make -jN; see the README for memory)"
	@echo "  make regression/<point>           - one point, e.g. regression/bf16/N8_T2/pipeline (python3 regression.py --action points lists them)"
	@echo "  make model FMT=bf16 [MODEL_DIR=d] - the models end to end on the RTL: the four MLPerf Tiny models, the SELU convnet, BERT-Tiny, the ECG5000 LSTM"
	@echo "       MODELS=a,b,.. TIER=0|1|2       (fp32, bf16; FMT=int8 runs the MLCommons int8 models; BERT_SEQ=, LSTM_BATCH=; make selu-model and lstm-model train the two)"
	@echo "  make verilator [TRACE=fst|vcd]    - one simulation of TB_sienna at FMT, N, TILE, LANES"
	@echo "  make vcs                          - the same on Synopsys VCS; SIM=vcs runs make regression on VCS (README: Running with VCS)"
	@echo "  make wave                         - open the last waveform"
	@echo "  make lint                         - Verilator lint of the RTL"
	@echo "  make clean                        - remove the builds and logs"
	@echo ""
	@echo "  make help-debug                   - targets for debugging a failing or slow run"

help-debug:
	@echo "=== SIENNA: debugging a run ==="
	@echo "  make pkg [TEST=<name>]            - write testbenches/test_config_pkg.sv and one test's stimulus for FMT, N, TILE (GEN_PKG=0 builds the one on disk)"
	@echo "  make gen-matmul | gen-conv        - write a matmul or conv stimulus by hand, then build it with GEN_PKG=0"
	@echo "  make sim                          - rerun the last TB_sienna build on new stimulus, no rebuild; refuses a build of other inputs or flags"
	@echo "  make build-key                    - print the key make sim compares with the build's"
	@echo "  make debug                        - build with GDB back-traces"
	@echo "  make perf                         - build with Verilator's profiling (where the simulator spends its time)"
	@echo "  COLLAPSE_K=1|0                    - the mesh mode for verilator, debug and sim (default 1)"

# ─────────────────────────────────────────────────────────────────────────────
# Vector generation convenience targets
# ─────────────────────────────────────────────────────────────────────────────

gen-matmul:
	@echo "=== Generating matmul stimulus (FMT=$(FMT), N=$(N), tile=$(TILE)) ==="
	$(PYTHON) regression.py \
		--action gen \
		--mode matmul \
		--format $(FMT) \
		--n $(N) \
		--tile-size $(TILE) \
		--lanes $(LANES) \
		--collapse-k $(COLLAPSE_K)

gen-conv:
	@echo "=== Generating conv stimulus (FMT=$(FMT), N=$(N), tile=$(TILE)) ==="
	$(PYTHON) regression.py \
		--action gen \
		--mode conv \
		--conv-type basic \
		--format $(FMT) \
		--n $(N) \
		--tile-size $(TILE) \
		--lanes $(LANES) \
		--collapse-k $(COLLAPSE_K)

# ─────────────────────────────────────────────────────────────────────────────
# Test package: written for FMT, then checked before every build
# ─────────────────────────────────────────────────────────────────────────────
pkg:
	@echo "=== Writing test_config_pkg.sv: FMT=$(FMT) N=$(N) TILE=$(TILE) LANES=$(LANES) COLLAPSE_K=$(COLLAPSE_K) TEST=$(PKG_TEST) ==="
	$(PYTHON) regression.py \
		--action pkg \
		--format $(FMT) \
		--n $(N) \
		--tile-size $(TILE) \
		--lanes $(LANES) \
		--collapse-k $(COLLAPSE_K) \
		--test $(PKG_TEST)

# What a build compiles: the package make pkg writes for FMT, N, TILE and TEST, or with GEN_PKG=0 the one on disk; the format is the define's.
# Fails the build unless the package's N, TILE_SIZE, NUM_LANES and COLLAPSE_K are N, TILE, LANES and COLLAPSE_K (a stale package of another size).
pkg-geometry: $(if $(filter 0,$(GEN_PKG)),,pkg)
	@[ -r $(PKG_FILE) ] || { echo "ERROR: $(PKG_FILE) is missing or unreadable: run make pkg, or build without GEN_PKG=0."; exit 1; }
	@field() { awk -v k="$$1" '$$1 == "localparam" && $$3 == k { sub(/;.*/, "", $$5); print $$5 }' $(PKG_FILE) 2>/dev/null; }; \
	n=$$(field N); t=$$(field TILE_SIZE); l=$$(field NUM_LANES); c=$$(field COLLAPSE_K); \
	if [ "$$n" != "$(N)" ] || [ "$$t" != "$(TILE)" ] || [ "$$l" != "$(LANES)" ] || [ "$$c" != "$(COLLAPSE_K)" ]; then \
		echo "ERROR: $(PKG_FILE) has N=$${n:-missing} TILE_SIZE=$${t:-missing} NUM_LANES=$${l:-missing} COLLAPSE_K=$${c:-missing}, but the build asks for N=$(N) TILE=$(TILE) LANES=$(LANES) COLLAPSE_K=$(COLLAPSE_K)."; \
		echo "       The package was written for another geometry: run make pkg with these, or pass the package's."; \
		exit 1; \
	fi; \
	echo "-- test_config_pkg.sv matches N=$(N) TILE=$(TILE) LANES=$(LANES) COLLAPSE_K=$(COLLAPSE_K); the format is the define's ($(or $(FMT_DEF),no define))"
PKG_DEP = pkg-geometry

# ─────────────────────────────────────────────────────────────────────────────
# Verilator — SIENNA Top
# ─────────────────────────────────────────────────────────────────────────────
# TB_sienna's pipeline mode reads these package items at run time from test_knobs.mem, so a build serves every test that agrees on the rest.
TB_KNOBS = ACTIVATION_CODE NUM_SETS HAS_BIAS WEIGHT_CACHE ACCUM_PASSES MIXED_LEN MIXED_ACTS PACKED TRAINING_MODE DROPOUT_SEED RESIDUAL
# What a build depends on: each Verilator input but the package by checksum, the package without TB_KNOBS, and the flags.
BUILD_KEY = { for f in $$(sed -e 's/^[^:]*://' -e 's/\\$$//' $(VERILATOR_DIR)/V$(BUILD_NAME)__ver.d | tr ' ' '\n' | sort -u); do \
	  [ -z "$$f" ] || [ "$$f" = "$(PKG_FILE)" ] || md5sum "$$f"; done; \
	awk '!($$1 == "localparam" && $$3 ~ /^($(subst $(space),|,$(TB_KNOBS)))$$/)' $(PKG_FILE); \
	echo '$(TOP_MODULE) $(VERILATOR_FLAGS)'; }

verilator: $(PKG_DEP)
	@echo "=== Verilator simulation: $(TOP_MODULE) $(TB_MODE)  FMT=$(FMT)  TRACE=$(TRACE) ==="
	@mkdir -p $(VERILATOR_DIR)
	@rm -f $(VERILATOR_DIR)/build_key.txt
	$(VERILATOR) --binary \
		$(VERILATOR_FLAGS) \
		$(DESIGN_FILES) \
		$(addprefix $(TB_DIR)/,$(TB_PKG_FILES)) \
		$(TB_DIR)/top/$(TESTBENCH) \
		-o $(BUILD_NAME)_sim
	@echo "-- Compiling Verilator C++ model"
	$(MAKE) -C $(VERILATOR_DIR) -f V$(BUILD_NAME).mk
	@$(BUILD_KEY) > $(VERILATOR_DIR)/build_key.txt
	$(call copy_mem_files,$(VERILATOR_DIR))
	@echo "-- Running simulation"
	cd $(VERILATOR_DIR) && ./$(BUILD_NAME)_sim $(SIM_ARGS)
	@echo "-- Done"
ifneq ($(TRACE),0)
	@echo "-- Trace ($(TRACE)) : $(VERILATOR_DIR)/$(TRACE_FILE)"
endif

# The last build, run on the stimulus now in testbenches/ without building; it refuses a build of other inputs, package items (but TB_KNOBS) or flags.
sim: $(PKG_DEP)
ifeq ($(SIM),vcs)
	@[ -x $(VCS_BIN) ] && [ -r $(VCS_BIN).build_key.txt ] || { echo "ERROR: no finished build in $(VCS_DIR): make vcs first"; exit 1; }
	@$(VCS_BUILD_KEY) | cmp -s - $(VCS_BIN).build_key.txt || { echo "ERROR: $(VCS_DIR) holds a build of other sources, package items or flags: make vcs"; exit 1; }
	$(call copy_mem_files,$(VCS_DIR))
	@echo "-- Running simulation (no build: $(VCS_DIR)'s inputs, package and flags are this run's)"
	cd $(VCS_DIR) && ./$(BUILD_NAME)_sim $(VCS_RUN) $(SIM_ARGS)
	@echo "-- Done"
else
	@[ -x $(VERILATOR_DIR)/$(BUILD_NAME)_sim ] && [ -r $(VERILATOR_DIR)/build_key.txt ] || { echo "ERROR: no finished build in $(VERILATOR_DIR): make verilator first"; exit 1; }
	@$(BUILD_KEY) | cmp -s - $(VERILATOR_DIR)/build_key.txt || { echo "ERROR: $(VERILATOR_DIR) holds a build of other sources, package items or flags: make verilator"; exit 1; }
	$(call copy_mem_files,$(VERILATOR_DIR))
	@echo "-- Running simulation (no build: $(VERILATOR_DIR)'s inputs, package and flags are this run's)"
	cd $(VERILATOR_DIR) && ./$(BUILD_NAME)_sim $(SIM_ARGS)
	@echo "-- Done"
endif

# The key make sim compares with the build's (BUILD_KEY), printed.
build-key:
	@$(if $(filter vcs,$(SIM)),$(VCS_BUILD_KEY),$(BUILD_KEY))

# ─────────────────────────────────────────────────────────────────────────────
# VCS
# ─────────────────────────────────────────────────────────────────────────────
vcs: $(PKG_DEP)
	@echo "=== VCS simulation: $(TOP_MODULE) $(TB_MODE)  FMT=$(FMT)  TRACE=$(TRACE) ==="
ifeq ($(TRACE),fst)
	@echo "-- WARNING: VCS's \$$dumpvars only produces VCD; this run will write"
	@echo "            TB_sienna.vcd, not FST (need \$$fsdbDumpvars/Verdi for FST)."
endif
	@mkdir -p $(VCS_DIR)
	@rm -f $(VCS_BIN).build_key.txt
	$(VCS) $(VCS_OPTS) -top $(TOP_MODULE) -Mdir=$(VCS_DIR)/csrc_$(BUILD_NAME) -o $(VCS_BIN) $(VCS_FLAGS) \
		$(DESIGN_FILES) \
		$(addprefix $(TB_DIR)/,$(TB_PKG_FILES)) \
		$(TB_DIR)/top/$(TESTBENCH)
	@$(VCS_BUILD_KEY) > $(VCS_BIN).build_key.txt
	$(call copy_mem_files,$(VCS_DIR))
	@echo "-- Running simulation"
	cd $(VCS_DIR) && ./$(BUILD_NAME)_sim $(VCS_RUN) $(SIM_ARGS)
	@echo "-- Done"

# ─────────────────────────────────────────────────────────────────────────────
# Waveform viewer
# ─────────────────────────────────────────────────────────────────────────────
wave:
	@if [ -f $(VERILATOR_DIR)/TB_sienna.fst ]; then \
		echo "-- Opening Verilator waveform (FST)"; \
		$(WAVE) $(VERILATOR_DIR)/TB_sienna.fst; \
	elif [ -f $(VERILATOR_DIR)/TB_sienna.vcd ]; then \
		echo "-- Opening Verilator waveform (VCD)"; \
		$(WAVE) $(VERILATOR_DIR)/TB_sienna.vcd; \
	elif compgen -G "$(VCS_DIR)/*.vpd" > /dev/null; then \
		echo "-- Opening VCS waveform"; \
		$(WAVE) $(VCS_DIR)/*.vpd; \
	else \
		echo "-- No waveform found. Run with TRACE=fst or TRACE=vcd first."; \
	fi

# ─────────────────────────────────────────────────────────────────────────────
# Lint / debug / perf
# ─────────────────────────────────────────────────────────────────────────────
lint: $(PKG_DEP)
	@echo "=== Linting $(TOP_MODULE) $(TB_MODE)  FMT=$(FMT) ==="
	@mkdir -p $(VERILATOR_DIR)
	$(VERILATOR) --lint-only \
		$(VERILATOR_FLAGS) \
		$(DESIGN_FILES) \
		$(addprefix $(TB_DIR)/,$(TB_PKG_FILES)) \
		$(TB_DIR)/top/$(TESTBENCH)
	@$(PYTHON) $(SM_LIB_DIR)/scripts/declared_first.py --label "sienna $(FMT)" --top sienna_top $(patsubst +define+%,-D %,$(FMT_DEF)) -D SYNTHESIS --root $(PRJ_DIR) -f $(PRJ_DIR)/src/sienna_rtl.f
	@$(PYTHON) $(SM_LIB_DIR)/scripts/declared_first.py --label "$(TOP_MODULE) $(TB_MODE) $(FMT)" --top $(TOP_MODULE) -G MODE=$(TB_MODE_NUM) $(patsubst +define+%,-D %,$(FMT_DEF)) --timescale 1ns/1ps $(addprefix -I,$(SRC_DIR)/top $(TB_DIR)/top $(SM_DIR) $(SM_LIB_DIR) $(GPNAE_DIR) $(MAXPOOL_DIR) $(DROPOUT_DIR)) $(DESIGN_FILES) $(addprefix $(TB_DIR)/,$(TB_PKG_FILES)) $(TB_DIR)/top/$(TESTBENCH)
	@echo "-- Lint complete"

debug: VERILATOR_FLAGS += --debug --gdbbt
debug: verilator

perf: VERILATOR_FLAGS += --stats --profile-cfuncs
perf: verilator

# check-fmt: no RTL outside the allowlist names a precision (commonLib's check_fmt.sh); GPNAE and SystolicMesh run their own; C4: a planted EXP_W must fail it.
FMT_ALLOW = ^(GPNAE|SystolicMesh)/
check-fmt:
	@bash $(SM_LIB_DIR)/scripts/check_fmt.sh $(PRJ_DIR) '$(FMT_ALLOW)' && echo "check-fmt OK: the tree passes" || { echo "check-fmt FAIL: the tree"; exit 1; }
	@t=$$(mktemp -d); mkdir -p $$t/src/pipeline; cp $(SRC_DIR)/pipeline/sienna_pipe.sv $$t/src/pipeline/; \
	sed -i 's/^endmodule/  localparam int EXP_W = 8;\nendmodule/' $$t/src/pipeline/sienna_pipe.sv; \
	if bash $(SM_LIB_DIR)/scripts/check_fmt.sh $$t '$(FMT_ALLOW)' > $$t/c4.log; then echo "check-fmt FAIL: C4 planted EXP_W passed"; exit 1; \
	elif ! /usr/bin/grep -q '^check-fmt: 1 RTL files outside the allowlist, 1 naming a precision$$' $$t/c4.log; then echo "check-fmt FAIL: C4 failed for another reason"; cat $$t/c4.log; exit 1; \
	else echo "check-fmt OK: C4 planted EXP_W in sienna_pipe.sv fails"; fi; rm -rf $$t

# check-hier: at fp32, bf16, int8 and no define, SET_PORT 1 (TB_sienna's pipeline mode) and 0 (its layer mode), Verilator's elaborated hierarchy holds only that precision's units (check_hier.py), the lanes' set exactly.
check-hier: $(PKG_DEP)
	@$(PYTHON) $(PRJ_DIR)/scripts/check_hier.py --verilator $(VERILATOR) --out $(PRJ_DIR)/Verilator_hier \
	  --inc $(SRC_DIR)/top $(TB_DIR)/top $(SM_DIR) $(SM_LIB_DIR) $(GPNAE_DIR) $(MAXPOOL_DIR) $(DROPOUT_DIR) --files $(DESIGN_FILES) $(PKG_FILE)

# ─────────────────────────────────────────────────────────────────────────────
# File listing / checking
# ─────────────────────────────────────────────────────────────────────────────
list-files:
	@echo "=== Design Files ==="
	@echo "Top Level ($(SRC_DIR)):"; \
	for f in $(TOP_FILES); do echo "  - $$f"; done
	@echo "Systolic Mesh ($(SM_DIR)):"; \
	for f in $(SM_FILES); do echo "  - $$f"; done
	@echo "SM commonLib ($(SM_LIB_DIR)):"; \
	for f in $(SM_LIB_FILES); do echo "  - $$f"; done
	@echo "GPNAE ($(GPNAE_DIR)):"; \
	for f in $(GPNAE_FILES); do echo "  - $$f"; done
	@echo "Maxpool ($(MAXPOOL_DIR)):"; \
	for f in $(MAXPOOL_FILES); do echo "  - $$f"; done
	@echo "Dropout ($(DROPOUT_DIR)):"; \
	for f in $(DROPOUT_FILES); do echo "  - $$f"; done
	@echo "Total: $(words $(DESIGN_FILES)) files"

check-files:
	@echo "=== Checking source files exist ==="
	@missing=0; \
	for f in $(DESIGN_FILES); do \
		if [ ! -f "$$f" ]; then \
			echo "  MISSING: $$f"; missing=$$((missing+1)); \
		fi; \
	done; \
	if [ $$missing -eq 0 ]; then \
		echo "  All $(words $(DESIGN_FILES)) files present."; \
	else \
		echo "  $$missing file(s) missing!"; exit 1; \
	fi

pipeline:
	@echo "=== Running Sienna Pipeline Regression: FMT=$(FMT) ==="
	$(PYTHON) regression.py \
		--matrix-size $(N) \
		--tile-size $(TILE) \
		--format $(FMT) \
		--lanes $(LANES) \
		--collapse-k $(COLLAPSE_K) \
		$(if $(TEST),--test $(TEST))

# ─────────────────────────────────────────────────────────────────────────────
# Format-aware runs (each script writes its own package and builds with GEN_PKG=0)
# ─────────────────────────────────────────────────────────────────────────────
model:
	@[ -n "$(MODEL_DIR)" ] || { echo "ERROR: make model needs MODEL_DIR=<directory of the .tflite models> (its default is models/)"; exit 1; }
	$(PYTHON) scripts/model_runner.py \
		--model-dir $(MODEL_DIR) \
		--n $(N) \
		--tile-size $(TILE) \
		--lanes $(LANES) \
		--format $(FMT) \
		--collapse-k $(COLLAPSE_K) \
		--count $(MODEL_COUNT) \
		--bert-seq $(BERT_SEQ) \
		--lstm-batch $(LSTM_BATCH) \
		--models $(MODELS) \
		--tier $(TIER)

# Trains the SELU CIFAR-10 convnet (TensorFlow; models/fetch_cifar10.sh train first) and saves MODEL_DIR/selu_cifar10.npz for make model MODELS=selu.
selu-model:
	$(PYTHON) regression.py --action selu-model $(MODEL_DIR) --epochs $(SELU_EPOCHS)
SELU_EPOCHS ?= 30

# Trains the ECG5000 LSTM classifier (TensorFlow; models/fetch_ecg5000.sh first) and saves MODEL_DIR/lstm_ecg5000.npz; make lstm runs it on the RTL.
lstm-model:
	$(PYTHON) regression.py --action lstm-model $(MODEL_DIR) --epochs $(LSTM_EPOCHS)
LSTM_EPOCHS ?= 60

# GEMM shape sweep on sienna_top's layer contract, built at N, TILE and LANES.
gemm:
	$(PYTHON) regression.py --action gemm \
		--n $(N) \
		--tile $(TILE) \
		--lanes $(LANES) \
		--format $(FMT) \
		--collapse-k $(COLLAPSE_K) \
		$(if $(filter 1,$(QUICK)),--quick)

perf-analysis:
	$(PYTHON) regression.py --action perf \
		--n $(N) \
		--tile-size $(TILE) \
		--lanes $(LANES) \
		--format $(FMT) \
		--collapse-k $(COLLAPSE_K)

tflite:
	@[ "$(FMT)" = int8 ] || { echo "ERROR: make tflite runs the int8 TFLite models only and needs FMT=int8 (FMT=$(FMT))"; exit 1; }
	$(PYTHON) scripts/model_runner.py --action tflite \
		--n $(N) \
		--tile-size $(TILE) \
		--lanes $(LANES) \
		--collapse-k $(COLLAPSE_K)
	@# the packed TFLite layers too, where a block of 8 fits N / 2 (N >= 16); the collapse-k 0 mesh refuses packed sets
	$(if $(shell [ $(N) -ge 16 ] && [ $(COLLAPSE_K) = 1 ] && echo y),$(PYTHON) scripts/model_runner.py --action tflite --pack --n $(N) --tile-size $(TILE) --lanes $(LANES))

# int8 residual layers and the residual-block TFLite models on TB_sienna's layer mode (regression.py --action residual); int8 only
residual:
	@[ "$(FMT)" = int8 ] || { echo "ERROR: make residual runs the int8 residual layers only and needs FMT=int8 (FMT=$(FMT))"; exit 1; }
	$(PYTHON) regression.py --action residual --n $(N) --tile $(TILE) --lanes $(LANES) --tflite --mid-reset

# A put on the unused contract must fire a_idle_contract: SET_PORT=0 TB_sienna's layer mode FAULT 4, SET_PORT=1 its pipeline mode FAULT 8 (regression.py --action idle-fault).
idle-fault:
	@case "$(SET_PORT)" in 0|1) ;; *) echo "ERROR: make idle-fault needs SET_PORT=0 or SET_PORT=1 (SET_PORT=$(SET_PORT))"; exit 1;; esac
	$(PYTHON) regression.py --action idle-fault --set-port $(SET_PORT)

# The coefficient-image check must fail on one word off: SET_PORT=0 TB_sienna's layer mode FAULT 5 (a load word corrupted), SET_PORT=1 its pipeline mode FAULT 9 (the reset image's word).
coef-fault:
	@case "$(SET_PORT)" in 0|1) ;; *) echo "ERROR: make coef-fault needs SET_PORT=0 or SET_PORT=1 (SET_PORT=$(SET_PORT))"; exit 1;; esac
	$(PYTHON) regression.py --action coef-fault --set-port $(SET_PORT)

# TB_sienna's copies mode: sienna_top at COPIES copies (SET_PORT = 1): one pipeline test's sets in FMT at N, TILE and LANES (regression.py --action multi).
COPIES ?= 2
multi:
	$(PYTHON) regression.py --action multi --format $(FMT) --n $(N) --tile $(TILE) --lanes $(LANES) --copies $(COPIES)$(if $(TEST), --test $(TEST))

# Packed layers against each job alone on sienna_top's layer contract (regression.py --action pack), in FMT at N, TILE and LANES.
pack:
	$(PYTHON) regression.py --action pack --format $(FMT) --n $(N) --tile $(TILE) --lanes $(LANES) --model-dir $(MODEL_DIR)

# add_lanes on regression.py --action add-vectors: fails unless the log has RESULT: PASSED and no error or failed assertion (patterns bracketed against make's echo), then gates its outputs on the true function
ADDL_DIR = $(if $(filter vcs,$(SIM)),$(VCS_DIR),$(VERILATOR_DIR))/add_lanes
add-lanes:
	mkdir -p $(ADDL_DIR)
	$(PYTHON) regression.py --action add-vectors $(TB_DIR)/add_lanes.mem --truth $(ADDL_DIR)/add_lanes_truth.json
ifeq ($(SIM),vcs)
	$(call vcs_build,TB_add_lanes,$(ADDL_DIR),$(SM_LIB_DIR)/Arithmetic/src/fmt/fmt_pkg.sv $(SM_LIB_DIR)/Arithmetic/src/multipliers/intMulPipe.sv $(SM_LIB_DIR)/Arithmetic/src/quantized/int8QuantizedAdder.sv $(SRC_DIR)/lanes/add_lanes.sv $(TB_DIR)/units/TB_add_lanes.sv,+define+FMT_INT8)
else
	$(VERILATOR) --binary --timing --assert --sv -j $(shell nproc) $(filter --Wno-%,$(VERILATOR_FLAGS)) -Werror-USERFATAL +define+FMT_INT8 --top-module TB_add_lanes --Mdir $(ADDL_DIR) \
	  $(SM_LIB_DIR)/Arithmetic/src/fmt/fmt_pkg.sv $(SM_LIB_DIR)/Arithmetic/src/multipliers/intMulPipe.sv $(SM_LIB_DIR)/Arithmetic/src/quantized/int8QuantizedAdder.sv $(SRC_DIR)/lanes/add_lanes.sv \
	  $(TB_DIR)/units/TB_add_lanes.sv -o sim
endif
	set -o pipefail; cd $(TB_DIR) && $(ADDL_DIR)/sim $(SIM_RUN) | tee $(ADDL_DIR)/sim.log && command grep -q '^RESULT: PASSED' $(ADDL_DIR)/sim.log && \
	  ! command grep -qE '%[E]rror|%[F]atal|\[[F]ATAL\]|Assertion [f]ailed|^([E]rror|[F]atal): "|^[E]rror-\[' $(ADDL_DIR)/sim.log || { echo "TB_add_lanes: failed ($(ADDL_DIR)/sim.log)"; exit 1; }
	$(PYTHON) regression.py --action add-vectors --check $(TB_DIR)/add_lanes_out.mem --truth $(ADDL_DIR)/add_lanes_truth.json

# requant_lanes on regression.py --action rq-vectors: fails unless the log has RESULT: PASSED and no error or failed assertion (patterns bracketed against make's echo), then gates its outputs on the true function
RQL_DIR = $(if $(filter vcs,$(SIM)),$(VCS_DIR),$(VERILATOR_DIR))/rq_lanes
rq-lanes:
	mkdir -p $(RQL_DIR)
	$(PYTHON) regression.py --action rq-vectors $(TB_DIR)/rq_lanes.mem --truth $(RQL_DIR)/rq_lanes_truth.json
ifeq ($(SIM),vcs)
	$(call vcs_build,TB_requant_lanes,$(RQL_DIR),$(SM_LIB_DIR)/Arithmetic/src/fmt/fmt_pkg.sv $(SM_LIB_DIR)/Arithmetic/src/multipliers/intMulPipe.sv $(SM_LIB_DIR)/Arithmetic/src/quantized/int8Requantizer.sv $(SRC_DIR)/lanes/requant_lanes.sv $(TB_DIR)/units/TB_requant_lanes.sv,+define+FMT_INT8)
else
	$(VERILATOR) --binary --timing --assert --sv -j $(shell nproc) $(filter --Wno-%,$(VERILATOR_FLAGS)) -Werror-USERFATAL +define+FMT_INT8 --top-module TB_requant_lanes --Mdir $(RQL_DIR) \
	  $(SM_LIB_DIR)/Arithmetic/src/fmt/fmt_pkg.sv $(SM_LIB_DIR)/Arithmetic/src/multipliers/intMulPipe.sv $(SM_LIB_DIR)/Arithmetic/src/quantized/int8Requantizer.sv $(SRC_DIR)/lanes/requant_lanes.sv $(TB_DIR)/units/TB_requant_lanes.sv -o sim
endif
	set -o pipefail; cd $(TB_DIR) && $(RQL_DIR)/sim $(SIM_RUN) | tee $(RQL_DIR)/sim.log && command grep -q '^RESULT: PASSED' $(RQL_DIR)/sim.log && \
	  ! command grep -qE '%[E]rror|%[F]atal|\[[F]ATAL\]|Assertion [f]ailed|^([E]rror|[F]atal): "|^[E]rror-\[' $(RQL_DIR)/sim.log || { echo "TB_requant_lanes: failed ($(RQL_DIR)/sim.log)"; exit 1; }
	$(PYTHON) regression.py --action rq-vectors --check $(TB_DIR)/rq_lanes_out.mem --truth $(RQL_DIR)/rq_lanes_truth.json

# make regression: SIENNA's points, each its own target (make -jN runs N side by side), then the table; FMT=<f> narrows it to one format.
comma := ,
empty :=
space := $(empty) $(empty)
REG_FORMATS = $(subst $(space),$(comma),$(strip $(or $(REG_FMT),$(FORMATS))))
REG_SELECT  = --formats $(REG_FORMATS)$(if $(filter 1,$(REG_SMALL)), --small)
REG_DIR    ?= $(TB_DIR)/results/regression
REG_SUMMARY = $(PYTHON) regression.py --action summary --results $(REG_DIR) $(REG_SELECT) --model-dir=$(abspath $(MODEL_DIR)) --sim $(SIM)
ifneq ($(filter regression,$(MAKECMDGOALS)),)
ifeq ($(origin REG_RUN),undefined)
REG_RUN := $(shell date +%Y%m%d-%H%M%S)-$(shell echo $$PPID)
endif
REG_POINTS := $(shell $(PYTHON) regression.py --action points $(REG_SELECT))
endif

# One point, e.g. make regression/bf16/N8_T2/pipeline: runs in a private copy of the tree, writes $(REG_DIR)/<point>.log and .json.
regression/%:
	@$(PYTHON) regression.py --action point --name $* --results $(REG_DIR) --model-dir=$(abspath $(MODEL_DIR)) --sim $(SIM)$(if $(REG_RUN), --run $(REG_RUN))$(if $(filter regression,$(MAKECMDGOALS)), --keep-going)

# The default point compares with its twin's finished result, so its twin runs first.
regression/default/N8_T2/pipeline: | regression/fp32/N8_T2/pipeline

regression: $(addprefix regression/,$(REG_POINTS))
	@$(REG_SUMMARY) --run $(REG_RUN)

# The table of the results already in REG_DIR (SMALL and FMT pick the points it expects); fails on any FAIL or NOT RUN.
regression-summary:
	@$(REG_SUMMARY)$(if $(REG_RUN), --run $(REG_RUN))

# ─────────────────────────────────────────────────────────────────────────────
# Clean
# ─────────────────────────────────────────────────────────────────────────────
clean:
	@echo "-- Cleaning simulation artifacts"
	-rm -rf $(VERILATOR_DIR) $(VCS_DIR)
	-rm -f *.vpd *.vcd *.wlf *.log
	-rm -f csrc simv simv.daidir *.key DVEfiles
	@echo "-- Clean complete"

clean-all: clean
	@echo "-- Cleaning subprojects"
	-$(MAKE) -C SystolicMesh clean 2>/dev/null || true
	-$(MAKE) -C GPNAE clean 2>/dev/null || true
	@echo "-- Deep clean complete"

.PHONY: default help help-debug verilator vcs selu-model lstm-model \
        wave lint debug perf list-files check-files clean clean-all \
        gen-matmul gen-conv pipeline pkg pkg-geometry model gemm perf-analysis tflite residual pack multi idle-fault coef-fault check-fmt check-hier add-lanes rq-lanes regression regression-summary sim build-key
