cmake_minimum_required(VERSION 3.16)
project(lossless_fast_fsl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FSLDIR "$ENV{FSLDIR}" CACHE PATH "Path to installed FSL 6.0.7.18 root directory")
set(FSL_SRC "" CACHE PATH "Optional path to unmodified FSL 6.0.7.18 src/ (defaults to ${FSLDIR}/src)")
set(LOSSLESS_FSL_ARCH "cascadelake" CACHE STRING "Target x86-64 microarchitecture (-march=...)")

add_custom_target(lossless_fast_fsl_native ALL
  COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build.sh"
    --fsldir "${FSLDIR}"
    --fsl-src "${FSL_SRC}"
    --build-dir "${CMAKE_CURRENT_BINARY_DIR}"
    --arch "${LOSSLESS_FSL_ARCH}"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Building zero-FMA C++17 / AVX-512 lossless-fast-fsl binaries against FSL 6.0.7.18"
)

include(CTest)
if(BUILD_TESTING)
  add_executable(test_native_unit native/tests/test_native_unit.cpp)
  target_include_directories(test_native_unit PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/native/include")
  target_compile_options(test_native_unit PRIVATE -O2 -fno-fast-math -ffp-contract=off)
  add_test(NAME native_unit COMMAND test_native_unit)
endif()
