TARGET_NAME ?= zpk

ifeq ($(OS),Windows_NT)
HOST := windows
else
HOST := posix
endif

# target defaults to HOST, do `make PLATFORM=windows` for cross-compiling.
PLATFORM ?= $(HOST)

BUILD_DIR ?= ./build/$(PLATFORM)
SRC_DIRS ?= src vendor platsrc/$(PLATFORM)

SRCS := $(shell find $(SRC_DIRS) -type f -name *.c -o -name *.c5)
RPOS := $(SRCS:%=$(BUILD_DIR)/%.rpo)
OBJS := $(SRCS:%=$(BUILD_DIR)/%.o)
INST_OBJS := $(SRCS:%=$(BUILD_DIR)/%.inst.o)


INC_FLAGS := -Isrc -isystem vendor

DEFINES := -DMINIZ_NO_ZLIB_COMPATIBLE_NAMES

LDFLAGS := 

C5C := c5proc
C5FLAGS ?= $(INC_FLAGS) $(DEFINES)

CC := c5proc
CFLAGS ?= $(INC_FLAGS) $(DEFINES)

# CC := clang
# CFLAGS ?= $(INC_FLAGS) $(DEFINES) -std=c2y -fdefer-ts -MMD -MP -O0 -g3 -Wall -Weverything -pedantic \
#  -Wno-padded -Wno-switch-enum -Wno-declaration-after-statement -Wno-unsafe-buffer-usage \
#  -Wno-implicit-void-ptr-cast -Wno-pre-c2y-compat -Wno-pre-c23-compat -Wno-pre-c11-compat \
#  -Wno-switch-default -Wno-disabled-macro-expansion -Wno-nrvo


ifeq ($(PLATFORM),windows)
CROSSFLAGS := --target=x86_64-w64-windows-gnu
CFLAGS += $(CROSSFLAGS)
LDFLAGS += $(CROSSFLAGS) -fuse-ld=lld -lws2_32
endif

ifeq ($(PLATFORM),posix)
ifeq ($(CC),clang)
CFLAGS  += -fsanitize=address
LDFLAGS += -fsanitize=address
endif
endif

# c5 source (compiles to .o and .rpo)
$(BUILD_DIR)/%.c5.o: %.c5
	$(MKDIR_P) $(dir $@)
	$(C5C) $(C5FLAGS) -frepo -c $< -o $(BUILD_DIR)/$*.c5.o

# c source
$(BUILD_DIR)/%.c.o: %.c
	$(MKDIR_P) $(dir $@)
	$(CC) $(CFLAGS) -frepo -c $< -o $(BUILD_DIR)/$*.c.o

# the record is written beside the object, by the same compilation
$(BUILD_DIR)/%.rpo: $(BUILD_DIR)/%.o ;

# the one global step
$(BUILD_DIR)/collect.stamp: $(RPOS)
	$(C5C) --collect $(RPOS)
	touch $@

$(BUILD_DIR)/%.inst.list: $(BUILD_DIR)/collect.stamp ;

# build the instantiation objects
$(INST_OBJS): $(BUILD_DIR)/%.inst.o: % $(BUILD_DIR)/%.inst.list $(BUILD_DIR)/%.o
	$(C5C) $(C5FLAGS) -c --instantiate=$(BUILD_DIR)/$*.inst.list -o $@ $<

# supress warnings on vendored libs
$(BUILD_DIR)/vendor/%.c.o: CFLAGS += -w

$(BUILD_DIR)/vendor/miniz/%.c.o: CFLAGS += -D_DEFAULT_SOURCE -DMZ_PLATFORM=0 

$(BUILD_DIR)/vendor/bearssl/%.c.o: CFLAGS += -D_DEFAULT_SOURCE -Ivendor/bearssl/inc -Ivendor/bearssl/src

ifeq ($(PLATFORM),windows)
TARGET_EXEC ?= $(TARGET_NAME).exe 
else
TARGET_EXEC ?= $(TARGET_NAME)
endif

$(BUILD_DIR)/$(TARGET_EXEC): $(OBJS) $(INST_OBJS)
	$(CC) $(OBJS) $(INST_OBJS) -o $@ $(LDFLAGS)


.DEFAULT_GOAL := $(BUILD_DIR)/$(TARGET_EXEC)

.PHONY: clean
clean:
	$(RM) -r $(BUILD_DIR)

DEPS := $(OBJS:.o=.d)

-include $(DEPS)

MKDIR_P ?= mkdir -p
