#pragma once

#include "tau/defines.h"

#include <string_view>

namespace tau
{
    // the cooked class list: the material and the particle classes, each kind in id order, then the engine passes
    // cooked against them
    constexpr u32 TAU_CLASS_LIST_MAGIC = 0x534c4354; // "TCLS"
    constexpr u32 TAU_CLASS_LIST_VERSION = 4;
    // class_list_class_t.flags: an IShadedClass, an IParticlePixel
    constexpr u32 CLASS_LIST_SHADED = 1;
    constexpr u32 CLASS_LIST_PIXEL = 2;

    // [MaterialClass], [ParticleClass]: ids count per kind
    enum class class_kind_e : u32
    {
        MATERIAL,
        PARTICLE,
        COUNT,
    };

    // under each cooked tree: <ns>://assets/.classes/
    inline constexpr std::string_view CLASS_LIST_DIR = ".classes";
    inline constexpr std::string_view CLASS_LIST_FILE = "classes.tauclasses";
    // the generated modules class-dependent passes import, by kind: a kind's change recooks its own passes only
    inline constexpr std::string_view CLASS_MODULE_NAMES[] = {"tau_classes", "tau_particle_classes"};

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
        class_kind_e kind = class_kind_e::MATERIAL;
        char name[64] = {};
        char path[256] = {};
    };

    // an engine pass's shader guid; its cooked file sits in the list's folder under its cooked name
    struct class_list_override_t
    { u64 guid = 0; };
} // namespace tau
