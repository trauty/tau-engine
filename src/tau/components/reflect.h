#pragma once

namespace tau::reflection
{
    struct types_t;

    void reflect_transform(types_t& types);
    void reflect_camera(types_t& types);
    void reflect_light(types_t& types);
    void reflect_environment(types_t& types);
    void reflect_decal(types_t& types);
    void reflect_view_link(types_t& types);
    void reflect_clip_plane(types_t& types);
    void reflect_irradiance_volume(types_t& types);
    void reflect_reflection_probe(types_t& types);
    void reflect_fog_volume(types_t& types);
    void reflect_force_field(types_t& types);
    void reflect_sway(types_t& types);
    void reflect_flicker(types_t& types);
    void reflect_view_profile(types_t& types);
    void reflect_profile_volume(types_t& types);
    void reflect_physics(types_t& types);
    void reflect_mesh_renderer(types_t& types);
    void reflect_skinning(types_t& types);
    void reflect_graphics_settings(types_t& types);
    void reflect_project(types_t& types);
    void reflect_input(types_t& types);
    void reflect_audio(types_t& types);
    void reflect_audio_source(types_t& types);
    void reflect_curves(types_t& types);
    void reflect_nodes(types_t& types);
    void reflect_particles(types_t& types);
    void reflect_ui(types_t& types);
} // namespace tau::reflection
