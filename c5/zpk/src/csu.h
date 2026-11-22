#pragma once

#include "instances/slice_uint8_t.h"

// tempory porting aids
static slice_uint8_t csu(_Slice<const, uint8_t> in) {
  return {
    .data=(uint8_t*)in.data,
    .len=in.length
  };
}

static _Slice<mut, uint8_t> usc(slice_uint8_t in) {
  return {
    .data=(uint8_t*)in.data,
    .length=in.len
  };
}
