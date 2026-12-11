#pragma once

#include "tau/defines.h"
#include "tau/scalar.h"

namespace tau
{
    constexpr u32 TAU_SCENE_MAGIC = 0x4e435354; // "TSCN"
    constexpr u32 TAU_SCENE_VERSION = 8;

    enum class scene_value_type_e : u8
    {
        I32 = 0,
        U32 = 1,
        F32 = 2,
        BOOL = 3,
        STRING = 4,
        VEC3 = 5,
        ASSET_REF = 6,
        ASSET_REF_LIST = 7,
        ENTITY = 8,
        STRUCT = 9,
        LIST = 10,
        VEC2 = 11,
        VEC4 = 12,
        QUAT = 13,
        I64 = 14,
        U64 = 15,
        F64 = 16,
        ENUM = 17,
        I8 = 18,
        U8 = 19,
        I16 = 20,
        U16 = 21,
    };

    constexpr u32 MAX_POD_SIZE = 16;

    constexpr pod_layout_t pod_layout(scene_value_type_e type)
    {
        switch (type)
        {
        case scene_value_type_e::BOOL: return {scalar_e::BOOL, 1};
        case scene_value_type_e::I8: return {scalar_e::I8, 1};
        case scene_value_type_e::U8: return {scalar_e::U8, 1};
        case scene_value_type_e::I16: return {scalar_e::I16, 1};
        case scene_value_type_e::U16: return {scalar_e::U16, 1};
        case scene_value_type_e::I32: return {scalar_e::I32, 1};
        case scene_value_type_e::U32: return {scalar_e::U32, 1};
        case scene_value_type_e::I64: return {scalar_e::I64, 1};
        case scene_value_type_e::U64: return {scalar_e::U64, 1};
        case scene_value_type_e::F32: return {scalar_e::F32, 1};
        case scene_value_type_e::F64: return {scalar_e::F64, 1};
        case scene_value_type_e::VEC2: return {scalar_e::F32, 2};
        case scene_value_type_e::VEC3: return {scalar_e::F32, 3};
        case scene_value_type_e::VEC4:
        case scene_value_type_e::QUAT: return {scalar_e::F32, 4};
        default: return {};
        }
    }

    // ENTITY values and parents are entity guids, 0 for none

    // after an entity's components: a u8 of these, then per flag set
    //   PART: u64 instance, u64 source
    //   ROOT: u64 prefab guid, str path, u32 count + u64 removed sources
    //   UNRESOLVED: str (the instance entry as saved, its prefab missing)
    enum scene_prefab_flags_e : u8
    {
        SCENE_PREFAB_PART = 1,
        SCENE_PREFAB_ROOT = 2,
        SCENE_PREFAB_UNRESOLVED = 4,
    };

    struct scene_header_t
    {
        u32 magic = TAU_SCENE_MAGIC;
        u32 version = TAU_SCENE_VERSION;
        u32 entity_count = 0;
    };
} // namespace tau
