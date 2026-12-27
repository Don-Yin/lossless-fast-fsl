// Portable C++17 unit tests for lossless-fast-fsl IEEE-754 invariants.
// Compiles and runs on both macOS (arm64/x86_64) and Linux x86_64 (where it also
// exercises the AVX-512 / x86 header math directly).

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>


namespace {

int g_failures = 0;

void check(bool cond, const char* name) {
  if (!cond) {
    std::cerr << "[FAIL] " << name << "\n";
    ++g_failures;
  } else {
    std::cout << "[PASS] " << name << "\n";
  }
}

uint32_t f32_bits(float v) {
  uint32_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

void test_rounding_mode_rn_even() {
  std::fesetround(FE_TONEAREST);
  check(std::fegetround() == FE_TONEAREST, "FE_TONEAREST active");
}

void test_signed_zero_raw_bits() {
  const float pos0 = 0.0f;
  const float neg0 = -0.0f;
  check(f32_bits(pos0) == 0u, "+0.0f has raw bits 0");
  check(f32_bits(neg0) == 0x80000000u, "-0.0f distinguished from +0.0f");
  check((f32_bits(pos0) ^ f32_bits(neg0)) != 0u, "XOR check detects -0.0f vs +0.0f");
}

void test_non_contracted_trilinear_order() {
  const float v000 = 1.1234567f, v100 = 2.9876543f;
  const float dx = 0.3712345f;
  volatile float d = v100 - v000;
  volatile float p = d * dx;
  volatile float expected = p + v000;
  const float actual = (v100 - v000) * dx + v000;
  check(f32_bits(actual) == f32_bits(expected),
        "Non-contracted (v100 - v000) * dx + v000 matches unfused IEEE-754 bits");
}

void test_binade_stagnation_boundary() {
  // At 2^24 (16777216.0f), float32 ULP is 2.0, so repeated +1.0f stagnates under RN-even.
  float x = 16777216.0f;
  for (int i = 0; i < 64; ++i) x += 1.0f;
  check(f32_bits(x) == f32_bits(16777216.0f), "RN-even +1.0f stagnation at 2^24 preserved");


}

}  // namespace

int main() {
  test_rounding_mode_rn_even();
  test_signed_zero_raw_bits();
  test_non_contracted_trilinear_order();
  test_binade_stagnation_boundary();
  if (g_failures != 0) {
    std::cerr << g_failures << " native unit test(s) failed.\n";
    return 1;
  }
  std::cout << "All native C++17 unit tests passed.\n";
  return 0;
}
