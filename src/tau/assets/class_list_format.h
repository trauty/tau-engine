#pragma once

#include "tau/defines.h"

#include <string_view>

namespace tau
{
    // the cooked material class list: classes in id order, then the engine passes cooked against it
    constexpr u32_t TAU_CLASS_LIST_MAGIC = 0x534c4354; // "TCLS"
    constexpr u32_t TAU_CLASS_LIST_VERSION = 2;
    // class_list_class_t.flags: an IShadedClass
    constexpr u32_t CLASS_LIST_SHADED = 1;

    // under each cooked tree: <ns>://assets/.classes/
    inline constexpr std::string_view CLASS_LIST_DIR = ".classes";
    inline constexpr std::string_view CLASS_LIST_FILE = "classes.tauclasses";
    // the generated module class-dependent passes import
    inline constexpr std::string_view CLASS_MODULE_NAME = "tau_classes";

    struct class_list_header_t
    {
        u32_t magic = TAU_CLASS_LIST_MAGIC;
        u32_t version = TAU_CLASS_LIST_VERSION;
        u32_t class_count = 0;
        u32_t override_count = 0;
    };

    struct class_list_class_t
    {
        // the class's shader asset
        u64_t guid = 0;
        u32_t flags = 0;
        u32_t _pad = 0;
        char name[64] = {};
        char path[256] = {};
    };

    // an engine pass's source path; its cooked file sits in the list's folder at the pass's own relative path
    struct class_list_override_t
    { char path[256] = {}; };
} // namespace tau
