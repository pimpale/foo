#include <assert.h>
#include <errno.h>
#include <stddefer.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "error.h"
#include "fileutils.h"
#include "fsops.h5"
#include "index.h"
#include "instances/llrb_char_ptr_fileclaim.h"
#include "instances/llrb_path_indexdata.h"
#include "instances/vec_char_ptr.h"
#include "instances/vec_mz_zip_archive_ptr.h"
#include "miniz/miniz.h"
#include "oscompatlayer.h"
#include "pathutils.h5"
#include "csu.h"
#include <c5.h>
#include <c5/eq.h5>


// logging is mandatory here
void execute_fsops(Vec<mut, FsOp> *fsops, const bool dry_run) {
  for (size_t i = 0; i < vec_len(fsops); i++) {
    FsOp *o = vec_at(fsops, i);
    switch (o->kind) {

      case FSOP_RENAME:
        LOG_ERROR_ARGS(
          ERR_LEVEL_INFO,
          "%s %s: renaming from %s to %s",
          o->op,
          o->pkg,
          o->rename.from,
          o->rename.to
        );
        if (!dry_run && rename_portable(o->rename.from, o->rename.to) != 0) {
          LOG_ERROR_ARGS(
            ERR_LEVEL_ERROR,
            "%s %s: failed to rename file %s to %s: %s",
            o->op,
            o->pkg,
            o->rename.from,
            o->rename.to,
            strerror(errno)
          );
        }
        break;
      case FSOP_COPY:
        LOG_ERROR_ARGS(
          ERR_LEVEL_INFO,
          "%s %s: copying from %s to %s",
          o->op,
          o->pkg,
          o->copy.from,
          o->copy.to
        );
        if (!dry_run && copy_file(o->copy.from, o->copy.to) != 0) {
          LOG_ERROR_ARGS(
            ERR_LEVEL_ERROR,
            "%s %s: failed to copy file %s to %s: %s",
            o->op,
            o->pkg,
            o->copy.from,
            o->copy.to,
            strerror(errno)
          );
        }
        break;
      case FSOP_CREATEFILE:
        LOG_ERROR_ARGS(
          ERR_LEVEL_INFO,
          "%s %s: extracting file to %s",
          o->op,
          o->pkg,
          o->createfile.path
        );
        if (
          !dry_run
          && !mz_zip_reader_extract_to_file(
            o->createfile.zip,
            o->createfile.file_index,
            o->createfile.path,
            0
          )
        ) {
          LOG_ERROR_ARGS(
            ERR_LEVEL_ERROR,
            "%s %s: could not extract file %s: %s",
            o->op,
            o->pkg,
            o->createfile.path,
            mz_zip_get_error_string(mz_zip_get_last_error(o->createfile.zip))
          );
        }
        break;

      case FSOP_REMOVEFILE:
        LOG_ERROR_ARGS(
          ERR_LEVEL_INFO,
          "%s %s: removing file %s",
          o->op,
          o->pkg,
          o->removefile.path
        );
        if (!dry_run && remove(o->removefile.path) != 0) {
          LOG_ERROR_ARGS(
            ERR_LEVEL_ERROR,
            "%s %s: could not remove file %s: %s",
            o->op,
            o->pkg,
            o->removefile.path,
            strerror(errno)
          );
        }
        break;
      case FSOP_MKDIR:
        LOG_ERROR_ARGS(
          ERR_LEVEL_INFO,
          "%s %s: creating directory %s",
          o->op,
          o->pkg,
          o->mkdir.path
        );
        if (!dry_run && mkdir_portable(o->mkdir.path, 0o755) != 0) {
          LOG_ERROR_ARGS(
            ERR_LEVEL_ERROR,
            "%s %s: could not create directory %s: %s",
            o->op,
            o->pkg,
            o->mkdir.path,
            strerror(errno)
          );
        }
        break;
      case FSOP_RMDIR:
        LOG_ERROR_ARGS(
          ERR_LEVEL_INFO,
          "%s %s: removing directory %s",
          o->op,
          o->pkg,
          o->rmdir.path
        );
        if (!dry_run && rmdir_portable(o->rmdir.path) != 0) {
          LOG_ERROR_ARGS(
            ERR_LEVEL_ERROR,
            "%s %s: could not remove directory %s: %s",
            o->op,
            o->pkg,
            o->rmdir.path,
            strerror(errno)
          );
        }
        break;
    }
  }
}

static bool is_match(FileStatus fs, FileClaim claim) {
  if (!fs.existent) {
    return false;
  }
  if (fs.is_directory != claim.is_directory) {
    return false;
  }
  return fs.crc32 == claim.crc32;
}

// compute the status of the actual file wrt the package claims
static ErrVal compute_match_status(
  FileIndex *index,
  // for logging only
  const char *op,
  // package
  slice<const, uint8_t> package,
  // path to the file we're considering (relative to sysroot)
  char *fullpath,
  // the corresponding fileclaim
  FileClaim claim,

  // sets these 3 bools.
  bool *existent,
  bool *matchesus,
  bool *matchesother,
  // if matchesother is true, sets this string (borrowed from index)
  char **otherpackage
) {
  *existent = false;
  *matchesus = false;
  *matchesother = false;
  *otherpackage = NULL;

  FileStatus *filestatus = fileindex_ensure_actual(index, fullpath, op, csu(package));
  if (filestatus == NULL) {
    // something went wrong, bail
    return ERR_UNKNOWN;
  }
  if (!filestatus->existent) {
    return ERR_OK;
  }
  *existent = true;
  *matchesus = is_match(*filestatus, claim);

  IndexData *indexdata;
  if (llrb_path_indexdata_get_ref(&index->index, &fullpath, &indexdata)) {
    llrb_char_ptr_fileclaim_iter iter;
    llrb_char_ptr_fileclaim_iter_begin(&indexdata->claims, &iter);
    char_ptr package1;
    FileClaim claim1;
    while (llrb_char_ptr_fileclaim_iter_next(&iter, &package1, &claim1)) {
      slice<const, uint8_t> package1_slice = str_to_slice(package1);
      if (eq(&package1_slice, &package) == 0) {
        continue;
      }
      if (is_match(*filestatus, claim1)) {
        *matchesother = true;
        *otherpackage = package1;
        break;
      }
    }
  }

  return ERR_OK;
}

static bool
in_protected_paths(const Vec<const, Vec<const, uint8_t>> *protected_paths, char *path) {
  // TODO: implement this
  return false;
}

void fsops_emit_mkdir(
  // for logging only
  const char *op,
  slice<const, uint8_t> pkg,
  // takes ownership of path
  char *path,
  // appends to this
  Vec<mut, FsOp> *fsops,
  // simulates the behavior in fileindex
  FileIndex *index
) {
  FsOp o = {.op = op, .pkg = slice_to_str(pkg)};
  o.kind = FSOP_MKDIR;
  o.mkdir.path = path;
  vec_push(fsops, &o);

  FileStatus *status = fileindex_status_or_default(index, path, NULL);
  status->changed_during_transaction = true;
  status->existent = true;
}

void fsops_emit_install(
  // for logging only
  const char *op,
  slice<const, uint8_t> pkg,
  // takes ownership of path
  char *path,
  FileClaim claim,
  mz_zip_archive *zip,
  // appends to this
  Vec<mut, FsOp> *fsops,
  // simulates the behavior in fileindex
  FileIndex *index
) {

  if (claim.is_directory) {
    fsops_emit_mkdir(op, pkg, path, fsops, index);
  } else {
    FsOp o = {.op = op, .pkg = slice_to_str(pkg)};
    o.kind = FSOP_CREATEFILE;
    o.createfile.path = path;
    o.createfile.file_index = claim.file_index;
    o.createfile.zip = zip;

    vec_push(fsops, &o);

    // update filestatus
    FileStatus *status = fileindex_status_or_default(index, path, NULL);
    status->changed_during_transaction = true;
    status->existent = true;
    status->is_directory = false;
    status->crc32 = claim.crc32;
  }
}

ErrVal fsops_emit_mkdir_p(
  // logging only
  const char *op,
  // package
  slice<const, uint8_t> pkg,
  // takes ownership
  char *path,
  // file index op
  Vec<mut, FsOp> *fsops,
  // simulates the behavior in fileindex
  FileIndex *index
) {
  char *p = path;
  while (true) {
    bool nullbyte = *p == '\0';
    if (nullbyte || *p == '/') {
      *p = '\0';
      if (strlen(path) > 0) {
        FileStatus *fs = fileindex_ensure_actual(index, path, op, csu(pkg));
        if (!(fs->existent && fs->is_directory)) {
          char *ownedpath = strdup(path);
          fsops_emit_mkdir(op, pkg, ownedpath, fsops, index);
        }
      }
      *p = '/';
    }
    if (nullbyte) {
      break;
    }
    p++;
  }
  free(path);
  return ERR_OK;
}

void fsops_emit_rm(
  // logging
  const char *op,
  slice<const, uint8_t> pkg,
  // takes ownership
  char *path,
  Vec<mut, FsOp> *fsops,
  // simulates the behavior in fileindex
  FileIndex *index
) {
  FsOp o = {.op = op, .pkg = slice_to_str(pkg)};
  o.kind = FSOP_REMOVEFILE;
  o.removefile.path = path;
  vec_push(fsops, &o);

  FileStatus *status = fileindex_status_or_default(index, path, NULL);
  status->changed_during_transaction = true;
  status->existent = false;
}

void fsops_emit_rmdir(
  const char *op,
  slice<const, uint8_t> pkg,
  char *path,
  Vec<mut, FsOp> *fsops,
  // simulates the behavior in fileindex
  FileIndex *index
) {
  FsOp o = {.op = op, .pkg = slice_to_str(pkg)};
  o.kind = FSOP_RMDIR;
  o.rmdir.path = path;
  vec_push(fsops, &o);

  FileStatus *status = fileindex_status_or_default(index, path, NULL);
  status->changed_during_transaction = true;
  status->existent = false;
}

void fsops_emit_mv(
  const char *op,
  slice<const, uint8_t> pkg,
  char *from,
  char *to,
  Vec<mut, FsOp> *fsops,
  FileIndex *index
) {
  FsOp o = {
    .op = op,
    .pkg = slice_to_str(pkg),
    .kind = FSOP_RENAME,
    .rename = {.from = from, .to = to}
  };
  vec_push(fsops, &o);

  // these may alias
  FileStatus *fromstatus = fileindex_status_or_default(index, from, NULL);
  FileStatus *tostatus = fileindex_status_or_default(index, to, NULL);

  fromstatus->changed_during_transaction = true;
  *tostatus = *fromstatus;

  fromstatus->existent = false;
  tostatus->existent = true;
}

void fsops_emit_cp(
  const char *op,
  slice<const, uint8_t> pkg,
  char *from,
  char *to,
  Vec<mut, FsOp> *fsops,
  FileIndex *index
) {
  FsOp o = {
    .op = op,
    .pkg = slice_to_str(pkg),
    .kind = FSOP_COPY,
    .copy = {.from = from, .to = to}
  };
  vec_push(fsops, &o);

  // these may alias
  FileStatus *fromstatus = fileindex_status_or_default(index, from, NULL);
  FileStatus *tostatus = fileindex_status_or_default(index, to, NULL);

  *tostatus = *fromstatus;
  tostatus->changed_during_transaction = true;
}

// rm -rf on the path
// needed for when there is something blocking the way on our installation, and
// it's not a protected path
// doesn't log errors if it's not actually a directory. Only logs errors if we
// fail to read a file
ErrVal fsops_emit_rm_rf(
  const char *op,
  slice<const, uint8_t> pkg,
  // takes ownership
  char *path,
  Vec<mut, FsOp> *fsops,
  // simulates the behavior in fileindex
  FileIndex *index

) {
  switch (path_type_portable(path)) {
    case PATH_TYPE_MISSING:
      free(path);
      return ERR_OK;
    case PATH_TYPE_FILE:
    case PATH_TYPE_OTHER:
      fsops_emit_rm(op, pkg, path, fsops, index);
      return ERR_OK;
    case PATH_TYPE_ERROR:
      LOG_ERROR_ARGS(
        ERR_LEVEL_ERROR,
        "%s %.*s: could not stat %s: %s",
        op,
        (int)pkg.length,
        pkg.data,
        path,
        strerror(errno)
      );
      free(path);
      return ERR_NOSUCHFILE;
    case PATH_TYPE_DIR:
      break;
  }

  vec_char_ptr dirs_to_visit;
  vec_char_ptr_init(&dirs_to_visit);
  vec_char_ptr_push(&dirs_to_visit, &path);
  defer vec_char_ptr_delete_and_freeowned(&dirs_to_visit);

  vec_char_ptr dirs_visited;
  vec_char_ptr_init(&dirs_visited);
  defer vec_char_ptr_delete_and_freeowned(&dirs_visited);

  vec_char_ptr dir_entries;
  vec_char_ptr_init(&dir_entries);
  defer vec_char_ptr_delete_and_freeowned(&dir_entries);

  vec_char_ptr file_entries;
  vec_char_ptr_init(&file_entries);
  defer vec_char_ptr_delete_and_freeowned(&file_entries);

  while (vec_char_ptr_len(&dirs_to_visit) > 0) {
    char *p;
    vec_char_ptr_pop(&dirs_to_visit, &p);
    vec_char_ptr_push(&dirs_visited, &p);

    if (listdir_portable(p, &file_entries, &dir_entries) != 0) {
      LOG_ERROR_ARGS(
        ERR_LEVEL_ERROR,
        "%s %.*s: unable to list files in %s: %s",
        op,
        (int)pkg.length,
        pkg.data,
        p,
        strerror(errno)
      );
      return ERR_NOSUCHFILE;
    }

    // delete mere files
    for (size_t i = 0; i < vec_char_ptr_len(&file_entries); i++) {
      char *entry = *vec_char_ptr_at(&file_entries, i);
      fsops_emit_rm(op, pkg, joinpath(p, entry), fsops, index);
    }
    vec_char_ptr_clear_and_freeowned(&file_entries);

    // recurse into subfolders
    for (size_t i = 0; i < vec_char_ptr_len(&dir_entries); i++) {
      char *entry = *vec_char_ptr_at(&dir_entries, i);
      char *subdir = joinpath(p, entry);
      vec_char_ptr_push(&dirs_to_visit, &subdir);
    }
    vec_char_ptr_clear_and_freeowned(&dir_entries);
  }

  // now delete the seen dirs in reverse order
  for (size_t i_r = vec_char_ptr_len(&dirs_visited); i_r > 0; i_r--) {
    size_t i = i_r - 1;
    fsops_emit_rmdir(op, pkg, *vec_char_ptr_at(&dirs_visited, i), fsops, index);
  }
  return ERR_OK;
}

// always mallocs
// note that only one diversion may be applied per path. This is fine for
// .zpknew
static char *maybe_divert_path(
  const char *path,
  vec_char_ptr *src_diverted_prefixes,
  vec_char_ptr *dest_diverted_prefixes
) {
  size_t diversions_len = vec_char_ptr_len(src_diverted_prefixes);
  assert(vec_char_ptr_len(dest_diverted_prefixes) == diversions_len);
  for (size_t i = 0; i < diversions_len; i++) {
    char *src_prefix = *vec_char_ptr_at(src_diverted_prefixes, i);
    char *dest_prefix = *vec_char_ptr_at(dest_diverted_prefixes, i);

    size_t prefix_strlen = strlen(src_prefix);
    if (
      strncmp(path, src_prefix, prefix_strlen) == 0
      && (path[prefix_strlen] == '/' || path[prefix_strlen] == '\0')
    ) {
      return joinstr2(dest_prefix, path + prefix_strlen);
    }
  }
  return strdup(path);
}

ErrVal fsops_emit_install_package(
  const char *op,
  // the name of the package
  slice<const, uint8_t> package,
  // appends to this if the operation would succeed
  Vec<mut, FsOp> *fsops,
  // fsops refer to indexes in the zips. appends to this if the operation
  // would succeed
  vec_mz_zip_archive_ptr *zips,
  // file index (for file conflict identification)
  FileIndex *index,

  // zip file to install
  char *package_path,
  // where to install
  slice<const, uint8_t> sysroot,
  // protected paths
  const Vec<const, Vec<const, uint8_t>> *protected_paths,
  // refuse to proceed if a duplicate existent
  bool flag_duplicate
) {
  bool changed_during_transaction = false;
  if (flag_duplicate && fileindex_contains_package(index, csu(package), &changed_during_transaction)) {
    LOG_ERROR_ARGS(
      ERR_LEVEL_ERROR,
      "install %.*s: package %.*s %s",
      (int)package.length,
      package.data,
      (int)package.length,
      package.data,
      changed_during_transaction ? "was already installed earlier in this transaction"
                                 : "is already installed"
    );
    return ERR_UNKNOWN;
  }

  llrb_char_ptr_fileclaim claims;
  mz_zip_archive *pZip = malloc(sizeof(mz_zip_archive));
  mz_zip_zero_struct(pZip);
  if (!mz_zip_reader_init_file(pZip, package_path, 0)) {
    LOG_ERROR_ARGS(
      ERR_LEVEL_ERROR,
      "%s %.*s: could not open zip archive %s: %s",
      op,
      (int)package.length,
      package.data,
      package_path,
      mz_zip_get_error_string(mz_zip_get_last_error(pZip))
    );
    free(pZip);
    return ERR_UNKNOWN;
  }
  fileclaims_collect(pZip, op, csu(package), csu(sysroot), &claims);
  defer fileclaims_delete(&claims);

  Vec<mut, FsOp> pkfsops;
  vec_init(&pkfsops);
  defer vec_drop(&pkfsops);

  // set this to true if we reach a package-fatal error that means it shouldn't
  // be installed we want to surface all errors though rather than just the
  // first one
  bool should_not_install = false;

  // in protected directories, we may need to install to $FILE.zpknew
  // recursively. This helps with that
  vec_char_ptr src_diverted_prefixes;
  vec_char_ptr_init(&src_diverted_prefixes);
  defer vec_char_ptr_delete_and_freeowned(&src_diverted_prefixes);
  vec_char_ptr dest_diverted_prefixes;
  vec_char_ptr_init(&dest_diverted_prefixes);
  defer vec_char_ptr_delete_and_freeowned(&dest_diverted_prefixes);

  llrb_char_ptr_fileclaim_iter iter;
  llrb_char_ptr_fileclaim_iter_begin(&claims, &iter);
  char_ptr raw_path;
  FileClaim claim;
  while (llrb_char_ptr_fileclaim_iter_next(&iter, &raw_path, &claim)) {
    char *path = maybe_divert_path(raw_path, &src_diverted_prefixes, &dest_diverted_prefixes);
    defer free(path);

    bool existent;
    bool matchesus;
    bool matchesother;
    char *otherpackage = NULL;
    compute_match_status(
      index,
      op,
      package,
      path,
      claim,
      &existent,
      &matchesus,
      &matchesother,
      &otherpackage
    );

    if (existent) {
      if (matchesus) {
        // already existent and matches us, do nothing
      } else if (matchesother) {
        LOG_ERROR_ARGS(
          ERR_LEVEL_ERROR,
          "%s %.*s: file conflict on %s: file existent and matches %s",
          op,
          (int)package.length,
          package.data,
          path,
          otherpackage
        );
        should_not_install = true;
      } else {
        if (in_protected_paths(protected_paths, path)) {
          if (fsops_emit_rm_rf(op, package, joinstr2(path, ".zpknew"), &pkfsops, index) != ERR_OK) {
            should_not_install = true;
            continue;
          }
          LOG_ERROR_ARGS(
            ERR_LEVEL_WARN,
            "%s %.*s: installing new %s as %s.zpknew (no match + "
            "in protected path)",
            op,
            (int)package.length,
            package.data,
            path,
            path
          );
          fsops_emit_install(op, package, joinstr2(path, ".zpknew"), claim, pZip, &pkfsops, index);

          // emit diversion for future files
          char *src = strdup(path);
          char *dest = joinstr2(path, ".zpknew");
          vec_char_ptr_push(&src_diverted_prefixes, &src);
          vec_char_ptr_push(&dest_diverted_prefixes, &dest);
        } else {
          LOG_ERROR_ARGS(
            ERR_LEVEL_WARN,
            "%s %.*s: renaming old %s to %s.zpksave (no match + "
            "not in protected path)",
            op,
            (int)package.length,
            package.data,
            path,
            path
          );
          if (
            fsops_emit_rm_rf(op, package, joinstr2(path, ".zpksave"), &pkfsops, index) != ERR_OK
          ) {
            should_not_install = true;
            continue;
          }
          fsops_emit_mv(op, package, strdup(path), joinstr2(path, ".zpksave"), &pkfsops, index);
          fsops_emit_install(op, package, strdup(path), claim, pZip, &pkfsops, index);
        }
      }
    } else {
      fsops_emit_install(op, package, strdup(path), claim, pZip, &pkfsops, index);
    }
  }

  if (should_not_install) {
    mz_zip_reader_end(pZip);
    free(pZip);
    return ERR_UNSAFE;
  }

  // if all good transfer ownership of newly created pkgs and zip
  vec_pushv(fsops, vec_as_slice(&pkfsops));
  pkfsops.len = 0;
  vec_mz_zip_archive_ptr_push(zips, &pZip);

  // add to index
  merge_claims_into_index(index, csu(package), &claims, true);
  return ERR_OK;
}

ErrVal fsops_emit_uninstall_package(
  //
  const char *op,
  // the name of the package
  slice<const, uint8_t> package,
  // appends to this if the operation would succeed
  Vec<mut, FsOp> *fsops,
  // file index (for file conflict identification)
  FileIndex *index,
  // zip file to uninstall
  char *package_path,
  // where to uninstall
  slice<const, uint8_t> sysroot,
  // protected paths
  const Vec<const, Vec<const, uint8_t>> *protected_paths
) {
  bool changed_during_transaction = false;
  if (!fileindex_contains_package(index, csu(package), &changed_during_transaction)) {
    LOG_ERROR_ARGS(
      ERR_LEVEL_ERROR,
      "%s %.*s: package %.*s %s",
      op,
      (int)package.length,
      package.data,
      (int)package.length,
      package.data,
      changed_during_transaction ? "would be uninstalled earlier during this transaction"
                                 : "is not currently installed"
    );
    return ERR_UNKNOWN;
  }

  mz_zip_archive *zip = malloc(sizeof(mz_zip_archive));
  mz_zip_zero_struct(zip);
  if (!mz_zip_reader_init_file(zip, package_path, 0)) {
    LOG_ERROR_ARGS(
      ERR_LEVEL_ERROR,
      "%s %.*s: could not open zip archive %s: %s",
      op,
      (int)package.length,
      package.data,
      package_path,
      mz_zip_get_error_string(mz_zip_get_last_error(zip))
    );
    free(zip);
    return ERR_UNKNOWN;
  }
  llrb_char_ptr_fileclaim claims;
  fileclaims_collect(zip, op, csu(package), csu(sysroot), &claims);
  defer fileclaims_delete(&claims);
  mz_zip_reader_end(zip);
  free(zip);

  Vec<mut, FsOp> pkfsops;
  vec_init(&pkfsops);
  defer vec_drop(&pkfsops);

  // remember: we go in reverse direction than installation,
  // because we must remove children before parents
  llrb_char_ptr_fileclaim_iter iter;
  llrb_char_ptr_fileclaim_iter_rbegin(&claims, &iter);
  char_ptr path;
  FileClaim claim;
  while (llrb_char_ptr_fileclaim_iter_prev(&iter, &path, &claim)) {
    bool existent;
    bool matchesus;
    bool matchesother;
    char *otherpackage = NULL;
    compute_match_status(
      index,
      op,
      package,
      path,
      claim,
      &existent,
      &matchesus,
      &matchesother,
      &otherpackage
    );

    if (existent) {
      if (matchesus) {
        if (matchesother) {
          // if it matches some other package too, we do nothing
          // it'll get removed when the last owning package is removed
        } else {
          // if it matches us and doesn't match other, it belongs to us and we
          // remove it
          if (claim.is_directory) {
            fsops_emit_rmdir(op, package, strdup(path), &pkfsops, index);
          } else {
            fsops_emit_rm(op, package, strdup(path), &pkfsops, index);
          }
        }
      } else if (matchesother) {
        LOG_ERROR_ARGS(
          ERR_LEVEL_WARN,
          "%s %.*s: file %s seems to match %s instead of "
          "this package. Leaving in place.",
          op,
          (int)package.length,
          package.data,
          path,
          otherpackage
        );
      } else {
        LOG_ERROR_ARGS(
          ERR_LEVEL_WARN,
          "%s %.*s: file %s does not match any package. "
          "Leaving in place.",
          op,
          (int)package.length,
          package.data,
          path
        );
      }
    } else {
      LOG_ERROR_ARGS(
        ERR_LEVEL_WARN,
        "%s %.*s: file %s is already missing",
        op,
        (int)package.length,
        package.data,
        path
      );
    }
  }

  remove_claims_from_index(index, csu(package), &claims, true);

  // if all good transfer ownership of newly created pkgs
  vec_pushv(fsops, vec_as_slice(&pkfsops));
  pkfsops.len = 0;
  return ERR_OK;
}
