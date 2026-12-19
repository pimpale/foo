#pragma once

#include <stdlib.h>
#include <string.h>
#include <assert.h>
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
    (uint8_t*)in.data,
    in.len
  };
}

static _Slice<const, uint8_t> str_to_slice(const char* str) {
  return {
    .data=(uint8_t*)str,
    .length=strlen(str)
  };
}

static char* slice_to_str(_Slice<const, uint8_t> s) {
  char* out = malloc(s.length + 1);
  assert(out != NULL);
  memcpy(out, s.data, s.length);
  out[s.length] = '\0';
  return out;
}
