#pragma once

#include "tau/assets/scene.h"
#include "tau/bytes.h"

// the binary form of scene_property_t, shared by scenes, prefabs and data assets
namespace tau::value_io
{
    // false: the reader failed
    bool read_property(byte_reader_t& in, scene_property_t& prop, u32 depth = 0);
    void write_property(byte_writer_t& out, const scene_property_t& prop);
} // namespace tau::value_io
