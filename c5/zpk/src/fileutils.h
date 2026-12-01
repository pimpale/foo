#ifndef fileutils_h_INCLUDED
#define fileutils_h_INCLUDED

#include <c5vec/vec.h5>
#include <stdint.h>

int copy_file(const char *from, const char *to);

int read_file(const char* path, struct Vec<mut, uint8_t>* out);

#endif // fileutils_h_INCLUDED
