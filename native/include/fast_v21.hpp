#pragma once
#include <cstdlib>
#include <cstdint>

namespace fast21 {

struct UninitBuf {
  std::unique_ptr<uint8_t[]> ptr;
  size_t cap = 0;
  uint8_t* ensure(size_t need) {
    if (need > cap) {
      ptr.reset(new uint8_t[need]);
      cap = need;
    }
    return ptr.get();
  }
};

}  // namespace fast21
