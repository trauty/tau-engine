#pragma once

#include "tau/defines.h"

#include <string_view>

namespace tau
{
    // the cooked material class list: classes in id order, then the engine passes cooked against it
    constexpr u32 TAU_CLASS_LIST_MAGIC = 0x534c4354; // "TCLS"
    constexpr u32 TAU_CLASS_LIST_VERSION = 3;
    // class_list_class_t.flags: an IShadedClass
    constexpr u32 CLASS_LIST_SHADED = 1;

    // under each cooked tree: <ns>://assets/.classes/
    inline constexpr std::string_view CLASS_LIST_DIR = ".classes";
    inline constexpr std::string_view CLASS_LIST_FILE = "classes.tauclasses";
    // the generated module class-dependent passes import
    inline constexpr std::string_view CLASS_MODULE_NAME = "tau_classes";

    struct class_list_header_t
    {
        u32 magic = TAU_CLASS_LIST_MAGIC;
        u32 version = TAU_CLASS_LIST_VERSION;
        u32 class_count = 0;
        u32 override_count = 0;
    };

    struct class_list_class_t
    {
        // the class's shader asset
        u64 guid = 0;
        u32 flags = 0;
        u32 _pad = 0;
        char name[64] = {};
        char path[256] = {};
    };

    // an engine pass's shader guid; its cooked file sits in the list's folder under its cooked name
    struct class_list_override_t
    { u64 guid = 0; };
} // namespace tau
