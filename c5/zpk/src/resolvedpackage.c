#include "resolvedpackage.h"
#include <stdlib.h>
#include <asprintf/asprintf.h>

void delete_ResolvedPackage(ResolvedPackage *rp) {
  vec_drop(&rp->source_uri_storage);
  free(rp->local_path);
}
