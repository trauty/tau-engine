#include "tau/asset_types.h"
#include "tau/assets/clip.h"
#include "tau/assets/data.h"
#include "tau/assets/font.h"
#include "tau/assets/import_settings.h"
#include "tau/assets/lut.h"
#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/assets/model.h"
#include "tau/assets/prefab.h"
#include "tau/assets/scene.h"
#include "tau/assets/shader.h"
#include "tau/assets/skeleton.h"
#include "tau/assets/sound.h"
#include "tau/assets/texture.h"
#include "tau/physics/collision_mesh.h"

namespace tau::assets
{
    void register_engine_types()
    {
        reg<model_t>({
            .display_name = "Model",
            .cooked_extension = ".taumodel",
            .source_extensions = {".gltf", ".glb"},
            .import_type = hash_string(type_key<model_import_t>()),
            .has_sub_assets = true,
        });
        reg<mesh_t>({.display_name = "Mesh", .cooked_extension = ".taumesh", .sub_extension = ".mesh", .async = true});
        reg<skeleton_t>(
            {.display_name = "Skeleton", .cooked_extension = ".tauskel", .sub_extension = ".skeleton", .async = true});
        reg<clip_t>({.display_name = "Clip", .cooked_extension = ".tauclip", .sub_extension = ".clip", .async = true});
        reg<collision_mesh_t>({.display_name = "Collision Mesh",
                               .cooked_extension = ".taucollision",
                               .sub_extension = ".collision",
                               .async = true});
        reg<material_t>({.display_name = "Material",
                         .cooked_extension = ".taumat",
                         .source_extensions = {".mat"},
                         .guid_in_source = true,
                         .async = true});
        reg<texture_t>({
            .display_name = "Texture",
            .cooked_extension = ".ktx2",
            .source_extensions = {".png", ".jpg", ".jpeg", ".ktx2", ".hdr"},
            .import_type = hash_string(type_key<texture_import_t>()),
            .async = true,
        });
        reg<lut_t>({.display_name = "LUT", .cooked_extension = ".ktx2", .source_extensions = {".cube"}, .async = true});
        reg<sound_t>({
            .display_name = "Sound",
            .cooked_extension = ".tausound",
            .source_extensions = {".wav", ".mp3", ".ogg"},
            .import_type = hash_string(type_key<sound_import_t>()),
            .async = true
        });
        reg<font_t>({
            .display_name = "Font",
            .cooked_extension = ".taufont",
            .source_extensions = {".ttf", ".otf"},
            .import_type = hash_string(type_key<font_import_t>()),
            .async = true
        });
        reg<shader_t>({.display_name = "Shader", .cooked_extension = ".taushader", .source_extensions = {".slang"}});
        reg<scene_t>({.display_name = "Scene",
                      .cooked_extension = ".tauscene",
                      .source_extensions = {".scene"},
                      .guid_in_source = true});
        reg<data_asset_t>({.display_name = "Data",
                           .cooked_extension = ".taudata",
                           .source_extensions = {".data"},
                           .guid_in_source = true});
        reg<prefab_t>({.display_name = "Prefab",
                       .cooked_extension = ".tauprefab",
                       .source_extensions = {".prefab"},
                       .guid_in_source = true});
    }
} // namespace tau::assets
