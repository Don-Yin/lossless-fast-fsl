FSLDIR ?=
FSL_SRC ?= $(if $(FSLDIR),$(FSLDIR)/src,)
BUILD_DIR ?= build
ARCH ?= cascadelake
CXX ?= c++

.PHONY: all build audit-fma verify-tool test test-native test-shell clean

all: build

build:
	@bash scripts/build.sh --fsldir "$(FSLDIR)" --fsl-src "$(FSL_SRC)" --build-dir "$(BUILD_DIR)" --arch "$(ARCH)"

audit-fma:
	@bash scripts/audit_zero_fma.sh \
		"$(BUILD_DIR)/obj/shared_newimage_conv.o" \
		"$(BUILD_DIR)/lib/liblossless_gzip_rw.so" \
		"$(BUILD_DIR)/lib/libfsl-warpfns.so" \
		"$(BUILD_DIR)/bin/lossless-fast-fsl-flirt" \
		"$(BUILD_DIR)/bin/lossless-fast-fsl-fnirt" \
		"$(BUILD_DIR)/bin/lossless-fast-fsl-post" \
		"$(BUILD_DIR)/bin/lossless-fast-fsl"

verify-tool:
	@mkdir -p "$(BUILD_DIR)/bin"
	$(CXX) -std=c++17 -O2 -fno-fast-math -ffp-contract=off \
		native/src/verify_parity.cpp -lz -o "$(BUILD_DIR)/bin/lossless-fast-fsl-verify"

test-native: verify-tool
	@mkdir -p "$(BUILD_DIR)/bin"
	$(CXX) -std=c++17 -O2 -fno-fast-math -ffp-contract=off -Inative/include \
		native/tests/test_native_unit.cpp -o "$(BUILD_DIR)/bin/test_native_unit"
	"$(BUILD_DIR)/bin/test_native_unit"

test-shell:
	@bash scripts/test_zero_fma_and_parity.sh "$(BUILD_DIR)/bin/lossless-fast-fsl-verify"

test: test-native test-shell

clean:
	rm -rf "$(BUILD_DIR)"
