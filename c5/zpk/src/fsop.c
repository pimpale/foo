#include "fsop.h5"
#include <stdlib.h>

void delete_fsop(FsOp *o) {
  free(o->pkg);
  switch (o->kind) {
  case FSOP_RENAME:
    free(o->rename.from);
    free(o->rename.to);
    break;
  case FSOP_COPY:
    free(o->copy.from);
    free(o->copy.to);
    break;
  case FSOP_CREATEFILE:
    free(o->createfile.path);
    break;
  case FSOP_REMOVEFILE:
    free(o->removefile.path);
    break;
  case FSOP_MKDIR:
    free(o->mkdir.path);
    break;
  case FSOP_RMDIR:
    free(o->rmdir.path);
    break;
  }
}

static void drop_fsop_shim(FsOp *o, void* idc) {
  delete_fsop(o);
}

extern const Drop<FsOp> DROP_FSOP = {
  .env=NULL,
  .drop=drop_fsop_shim
};
