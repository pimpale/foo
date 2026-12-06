#include "error.h"
#include <errno.h>
#include <fcntl.h>
#include <io.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include <direct.h>
#include <windows.h>

#include "asprintf/asprintf.h"
#include "oscompatlayer.h"

// every path this shim hands back speaks '/' like the rest of the program;
// the Win32 API accepts either separator, so nothing is lost by folding
static void backslashes_to_slashes(char *path) {
  for (char *p = path; *p != '\0'; p++) {
    if (*p == '\\') {
      *p = '/';
    }
  }
}

char *getenv_home_portable(void) {
  char *home = strdup(getenv("USERPROFILE"));
  backslashes_to_slashes(home);
  return home;
}

char *getcwd_portable(void) {
  // the Windows CRT allocates for us when given a NULL buffer
  char *cwd = _getcwd(NULL, 0);
  if (cwd == NULL) {
    LOG_ERROR_ARGS(ERR_LEVEL_FATAL, "could not get current working directory: %s", strerror(errno));
    PANIC();
  }
  backslashes_to_slashes(cwd);
  return cwd;
}

int mkdir_portable(const char *path, int mode) {
  (void)mode; // mode is ignored on Windows
  return _mkdir(path);
}

int rmdir_portable(const char *path) {
  return _rmdir(path);
}

// maps a Win32 error code onto errno so callers can use strerror as usual
static void set_errno_from_win32(DWORD error) {
  switch (error) {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
      errno = ENOENT;
      break;
    case ERROR_ACCESS_DENIED:
    case ERROR_SHARING_VIOLATION:
      errno = EACCES;
      break;
    case ERROR_ALREADY_EXISTS:
    case ERROR_FILE_EXISTS:
      errno = EEXIST;
      break;
    case ERROR_NOT_SAME_DEVICE:
      errno = EXDEV;
      break;
    default:
      errno = EINVAL;
      break;
  }
}

PathType path_type_portable(const char *path) {
  DWORD attrs = GetFileAttributesA(path);
  if (attrs == INVALID_FILE_ATTRIBUTES) {
    DWORD error = GetLastError();
    if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) {
      return PATH_TYPE_MISSING;
    }
    set_errno_from_win32(error);
    return PATH_TYPE_ERROR;
  }
  return (attrs & FILE_ATTRIBUTE_DIRECTORY) ? PATH_TYPE_DIR : PATH_TYPE_FILE;
}

// like POSIX rename: atomically replaces newpath if it already exists.
// (the Windows CRT rename fails on an existing target, so we go through
// MoveFileEx instead)
int rename_portable(const char *oldpath, const char *newpath) {
  if (MoveFileExA(oldpath, newpath, MOVEFILE_REPLACE_EXISTING)) {
    return 0;
  }
  set_errno_from_win32(GetLastError());
  return -1;
}

static void listdir_push(vec_char_ptr *out, const char *name) {
  char *copy = strdup(name);
  if (copy == NULL) {
    LOG_ERROR(ERR_LEVEL_FATAL, "could not allocate memory for directory listing");
    PANIC();
  }
  vec_char_ptr_push(out, &copy);
}

int listdir_portable(const char *path, vec_char_ptr *out_files, vec_char_ptr *out_dirs) {
  // FindFirstFile takes a pattern, not a directory
  char *pattern;
  if (asprintf(&pattern, "%s/*", path) < 0) {
    LOG_ERROR(ERR_LEVEL_FATAL, "could not allocate memory for directory listing");
    PANIC();
  }
  WIN32_FIND_DATAA find_data;
  HANDLE handle = FindFirstFileA(pattern, &find_data);
  free(pattern);
  if (handle == INVALID_HANDLE_VALUE) {
    DWORD error = GetLastError();
    // no entries at all (not even "."): an empty match, not a failure
    if (error == ERROR_FILE_NOT_FOUND) {
      return 0;
    }
    set_errno_from_win32(error);
    return -1;
  }
  do {
    if (strcmp(find_data.cFileName, ".") != 0 && strcmp(find_data.cFileName, "..") != 0) {
      // reparse points (symlinks, junctions) count as files even when the
      // directory attribute is also set
      bool is_dir = (find_data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0
        && (find_data.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) == 0;
      vec_char_ptr *dest = is_dir ? out_dirs : out_files;
      if (dest != NULL) {
        listdir_push(dest, find_data.cFileName);
      }
    }
  } while (FindNextFileA(handle, &find_data));
  DWORD error = GetLastError();
  FindClose(handle);
  if (error != ERROR_NO_MORE_FILES) {
    set_errno_from_win32(error);
    return -1;
  }
  return 0;
}

static bool endswith(const char *str, const char *suffix) {
  size_t len = strlen(str);
  size_t suflen = strlen(suffix);
  if (suflen > len) {
    return false;
  }
  return strcmp(str + (len - suflen), suffix) == 0;
}

char *abspath_portable(const char *path) {
  char *full = _fullpath(NULL, path, 0);
  if (full == NULL) {
    LOG_ERROR_ARGS(ERR_LEVEL_FATAL, "could not resolve absolute path of %s", path);
    PANIC();
  }
  // strip trailing \ if it has one unless it's a root path (eg C:\\)
  size_t len = strlen(full);
  bool rootpath = len == 3 && endswith(full, ":\\");
  if (!rootpath && full[len - 1] == '\\') {
    full[len - 1] = '\0';
  }
  backslashes_to_slashes(full);
  return full;
}

static bool is_sep(char c) {
    return c == '/' || c == '\\';
}

bool path_is_absolute_portable(const char *p, size_t n) {
    // UNC and namespace prefixes.
    if (n >= 2 && is_sep(p[0]) && is_sep(p[1])) {
        return true;
    }

    // Drive letter followed by colon and root separator.
    return n >= 3
        && ((p[0] >= 'A' && p[0] <= 'Z')
            || (p[0] >= 'a' && p[0] <= 'z'))
        && p[1] == ':'
        && is_sep(p[2]);
}

FILE *fopen_nolock_portable(const char *restrict filename, const char *restrict modes) {
  if (filename == NULL || modes == NULL) {
    errno = EINVAL;
    return NULL;
  }

  DWORD access;
  DWORD creation;
  int descriptor_flags;
  if (strcmp(modes, "rb") == 0) {
    access = GENERIC_READ;
    creation = OPEN_EXISTING;
    descriptor_flags = _O_RDONLY | _O_BINARY;
  } else if (strcmp(modes, "wb") == 0) {
    access = GENERIC_WRITE;
    creation = CREATE_ALWAYS;
    descriptor_flags = _O_WRONLY | _O_BINARY;
  } else {
    errno = EINVAL;
    return NULL;
  }

  HANDLE handle = CreateFileA(
    filename,
    access,
    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
    NULL,
    creation,
    FILE_ATTRIBUTE_NORMAL,
    NULL
  );
  if (handle == INVALID_HANDLE_VALUE) {
    set_errno_from_win32(GetLastError());
    return NULL;
  }

  int descriptor = _open_osfhandle((intptr_t)handle, descriptor_flags);
  if (descriptor == -1) {
    int saved_errno = errno;
    CloseHandle(handle);
    errno = saved_errno;
    return NULL;
  }

  FILE *stream = _fdopen(descriptor, modes);
  if (stream == NULL) {
    int saved_errno = errno;
    // _open_osfhandle transferred ownership of handle to descriptor.
    _close(descriptor);
    errno = saved_errno;
  }
  return stream;
}
