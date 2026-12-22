#include "sound_edit.h"

#include "imgui.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/history.h"
#include "tau-editor/icons.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/scene_view.h"
#include "tau-editor/settings.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/assets/sound.h"
#include "tau/audio/audio.h"
#include "tau/audio/audio_internal.h"
#include "tau/audio/mixer.h"
#include "tau/components/audio.h"
#include "tau/components/transform.h"
#include "tau/entity.h"
#include "tau/guid.h"
#include "tau/systems/guid.h"
#include "tau/world.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tau::editor::sound_edit
{
    namespace
    {
        using commands::command_e;
        using theme::color_e;

        bool g_muted = false;

        // ---- an asset, over everything the world plays

        struct preview_t
        {
            asset_handle_t sound;
            audio::voice_t voice;
            bool loop = false;
            // its inspector was there this frame, and since it started
            bool shown = false;
            bool seen = false;
        };
        preview_t g_preview;

        bool previewing(asset_handle_t sound) { return g_preview.sound == sound && audio::is_playing(g_preview.voice); }

        void stop_preview()
        {
            constexpr f32 FADE = 0.02f;
            audio::stop(std::exchange(g_preview.voice, {}), FADE);
        }

        void play_preview(asset_handle_t sound, f32 from = 0.0f)
        {
            // from the middle: no click
            constexpr f32 SOFT = 0.01f;
            stop_preview();
            g_preview.sound = sound;
            // the inspector comes a frame after a double click
            g_preview.shown = true;
            g_preview.seen = false;
            g_preview.voice = audio::play(
                asset_t<sound_t>{sound},
                {.bus = audio::MASTER, .loop = g_preview.loop, .fade_in = from > 0.0f ? SOFT : 0.0f, .start = from});
        }

        // ---- the waveform of the one inspected, read a few milliseconds a frame

        constexpr u32 COLUMNS = 512;
        constexpr u32 CHUNK = 4096;
        constexpr std::chrono::microseconds READ_BUDGET{2000};

        struct wave_t
        {
            // the samples it shows: others after a recook
            std::shared_ptr<sound_data_t> data;
            std::unique_ptr<audio::decoder_t> decoder;
            u32 channels = 0;
            u64 frames = 0;
            u64 read = 0;
            // lowest and highest sample
            std::array<vec2, COLUMNS> columns = {};
        };
        wave_t g_wave;
        bool g_wave_shown = false;

        u32 read_samples(wave_t& w, f32* const* out)
        {
            const u32 count = static_cast<u32>(std::min<u64>(CHUNK, w.frames - w.read));
            if (w.data->format != audio::sound_format_e::PCM16)
            {
                return w.decoder ? w.decoder->read(out, count, false) : 0;
            }
            const i16* from = w.data->samples.data() + w.read * w.channels;
            for (u32 i = 0; i < count; i++)
            {
                for (u32 c = 0; c < w.channels; c++)
                {
                    out[c][i] = static_cast<f32>(from[i * w.channels + c]) / 32768.0f;
                }
            }
            return count;
        }

        void read_wave(const sound_t& sound)
        {
            wave_t& w = g_wave;
            if (w.data != sound.data)
            {
                w = {.data = sound.data, .channels = sound.channels, .frames = sound.frames};
                if (w.data->format != audio::sound_format_e::PCM16)
                {
                    w.decoder = audio::decoder_t::open(w.data->format, w.data->file, w.data->mixed_down);
                }
            }

            const auto until = std::chrono::steady_clock::now() + READ_BUDGET;
            while (w.read < w.frames && std::chrono::steady_clock::now() < until)
            {
                static f32 samples[audio::MAX_CHANNELS][CHUNK];
                f32* const out[audio::MAX_CHANNELS] = {samples[0], samples[1]};
                const u32 count = read_samples(w, out);
                // the file ends early
                if (count == 0) { w.frames = w.read; }
                for (u32 i = 0; i < count; i++)
                {
                    vec2& column = w.columns[(w.read + i) * COLUMNS / sound.frames];
                    for (u32 c = 0; c < w.channels; c++)
                    {
                        column.x = std::min(column.x, samples[c][i]);
                        column.y = std::max(column.y, samples[c][i]);
                    }
                }
                w.read += count;
            }
            if (w.read >= w.frames) { w.decoder.reset(); }
        }

        std::string time_text(f32 seconds)
        {
            const i32 tenths = static_cast<i32>(std::max(seconds, 0.0f) * 10.0f);
            return std::format("{}:{:02}.{}", tenths / 600, tenths / 10 % 60, tenths % 10);
        }

        void draw_wave(const sound_t& sound, asset_handle_t handle)
        {
            read_wave(sound);
            g_wave_shown = true;

            const ImVec2 size = {ImGui::GetContentRegionAvail().x, ImGui::GetFontSize() * 6.0f};
            if (size.x < 1.0f) { return; }
            const ImVec2 at = ImGui::GetCursorScreenPos();
            ImGui::InvisibleButton("##wave", size);
            const bool hovered = ImGui::IsItemHovered();
            const f32 mouse = std::clamp((ImGui::GetIO().MousePos.x - at.x) / size.x, 0.0f, 1.0f) * sound.duration();
            if (ImGui::IsItemClicked()) { play_preview(handle, mouse); }
            if (hovered) { ImGui::SetTooltip("%s, click to play from here", time_text(mouse).c_str()); }

            ImDrawList* draw = ImGui::GetWindowDrawList();
            draw->AddRectFilled(at, {at.x + size.x, at.y + size.y}, theme::color(color_e::CANVAS),
                                theme::radius(theme::radius_e::SMALL));
            const f32 middle = at.y + size.y * 0.5f;
            const f32 half = size.y * 0.5f - theme::space(theme::space_e::XXS);
            const f32 position = previewing(handle) ? audio::position(g_preview.voice) / sound.duration() : -1.0f;
            const f32 step = size.x / static_cast<f32>(COLUMNS);
            for (u32 i = 0; i < COLUMNS; i++)
            {
                const vec2 column = g_wave.columns[i];
                const f32 x = at.x + static_cast<f32>(i) * step;
                const bool passed = static_cast<f32>(i) < position * static_cast<f32>(COLUMNS);
                draw->AddRectFilled({x, middle - std::min(column.y, 1.0f) * half - 0.5f},
                                    {x + step, middle - std::max(column.x, -1.0f) * half + 0.5f},
                                    theme::color(passed ? color_e::ACCENT : color_e::TEXT_MUTED));
            }
            const auto line = [&](f32 t, color_e ink)
            {
                const f32 x = std::round(at.x + t * size.x);
                draw->AddLine({x, at.y}, {x, at.y + size.y}, theme::color(ink));
            };
            if (position >= 0.0f) { line(position, color_e::TEXT); }
            if (hovered) { line(mouse / sound.duration(), color_e::TEXT_SECONDARY); }
        }

        std::string size_text(size_t bytes)
        {
            const f64 kb = static_cast<f64>(bytes) / 1024.0;
            return kb < 1024.0 ? std::format("{:.0f} KB", kb) : std::format("{:.1f} MB", kb / 1024.0);
        }

        std::string format_text(const sound_data_t& data)
        {
            switch (data.format)
            {
            case audio::sound_format_e::MP3: return size_text(data.file.size()) + " of mp3, decoded while it plays";
            case audio::sound_format_e::VORBIS: return size_text(data.file.size()) + " of ogg, decoded while it plays";
            case audio::sound_format_e::PCM16: break;
            }
            return size_text(data.samples.size() * sizeof(i16)) + " of samples";
        }

        void sound_inspector(world_t&, editor_context_t&, const std::string&, asset_handle_t handle)
        {
            const sound_t* sound = assets::get(asset_t<sound_t>{handle});
            if (!sound || !sound->data) { return; }
            if (g_preview.sound == handle) { g_preview.shown = g_preview.seen = true; }

            const bool playing = previewing(handle);
            if (widgets::icon_button("##play", playing ? "stop" : "play", playing ? "Stop" : "Play"))
            {
                if (playing) { stop_preview(); }
                else
                {
                    play_preview(handle);
                }
            }
            ImGui::SameLine();
            if (widgets::icon_button("##loop", "loop", "Loop", widgets::button_e::NORMAL, g_preview.loop))
            {
                g_preview.loop = !g_preview.loop;
                audio::set_loop(g_preview.voice, g_preview.loop);
            }
            ImGui::SameLine();
            ImGui::AlignTextToFramePadding();
            ImGui::Text("%s / %s", time_text(playing ? audio::position(g_preview.voice) : 0.0f).c_str(),
                        time_text(sound->duration()).c_str());

            draw_wave(*sound, handle);
            ImGui::TextDisabled("%s, %g kHz, %s", sound->channels == 1 ? "Mono" : "Stereo",
                                static_cast<f64>(sound->source_rate) / 1000.0, format_text(*sound->data).c_str());
        }

        void open_sound(world_t&, editor_context_t&, const std::string& vfs)
        {
            const asset_handle_t sound = assets::load_async<sound_t>(vfs).handle;
            if (previewing(sound)) { stop_preview(); }
            else
            {
                play_preview(sound);
            }
        }

        // ---- a source in the world

        void place_sound(world_t& world, editor_context_t& ctx, const std::string& vfs, const vec3& at,
                         ecs::entity_t parent)
        {
            const u64 guid = guid::generate();
            const history::target_t target = history::entity_target(guid);
            const std::string name = std::filesystem::path(vfs).stem().string();
            history::begin(world, "Create " + name, {&target, 1});

            const entity_ref_t entity = entity::create(world, name, guid);
            entity.get<transform_t>().local_position = at;
            entity.add<audio_source_t>().sound = assets::load<sound_t>(vfs);
            // a point in the world, or the parent's own place
            const bool keep_world = parent == ecs::NULL_ENTITY;
            if (keep_world) { parent = prefab_stage::root(world); }
            if (parent != ecs::NULL_ENTITY)
            {
                guid_system::ensure(world.registry, parent);
                entity.set_parent(entity.other(parent), keep_world);
            }

            ctx.selection.set(guid);
            history::end(world);
        }

        void drop_in_viewport(world_t& world, editor_context_t& ctx, const std::string& vfs, const vec3& at)
        { place_sound(world, ctx, vfs, at, ecs::NULL_ENTITY); }

        void drop_on_entity(world_t& world, editor_context_t& ctx, const std::string& vfs, ecs::entity_t parent)
        { place_sound(world, ctx, vfs, {}, parent); }

        struct listening_t
        {
            ecs::entity_t entity = ecs::NULL_ENTITY;
            audio::voice_t voice;
            bool shown = false;
        };
        listening_t g_listening;

        void draw_progress(const audio_source_t& source, audio::voice_t voice)
        {
            const sound_t* sound = assets::get(source.sound);
            if (!sound || !audio::is_playing(voice)) { return; }
            ImGui::SameLine();
            ImGui::TextDisabled("%s / %s%s", time_text(audio::position(voice)).c_str(),
                                time_text(sound->duration()).c_str(),
                                audio::detail::is_mixed(voice) ? "" : ", not heard here");
        }

        void source_footer(world_t& world, editor_context_t& ctx, ecs::entity_t entity)
        {
            const audio_source_t& source = world.registry.get<audio_source_t>(entity);
            if (ctx.mode != editor_mode_e::EDIT)
            {
                const audio::voice_t voice = audio::voice_of({&world, entity});
                if (!audio::is_playing(voice)) { return; }
                ImGui::TextDisabled("Playing");
                draw_progress(source, voice);
                return;
            }

            const bool on = g_listening.entity == entity;
            g_listening.shown |= on;
            ImGui::BeginDisabled(!source.sound.handle.is_valid());
            const std::string label = icons::label(on ? "stop" : "asset.sound", on ? "Stop" : "Listen") + "###listen";
            if (ImGui::Button(label.c_str()))
            {
                g_listening = {.entity = on ? ecs::NULL_ENTITY : entity, .shown = true};
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            {
                ImGui::SetTooltip("Hear it as the game would from the scene view's camera, its fields as they change");
            }
            draw_progress(source, g_listening.entity == entity ? g_listening.voice : audio::voice_t{});
        }

        std::vector<std::string> source_notes(world_t& world, ecs::entity_t entity)
        {
            const audio_source_t& source = world.registry.get<audio_source_t>(entity);
            std::vector<std::string> out;
            if (!source.sound.handle.is_valid()) { out.push_back("No sound: nothing plays"); }
            if (!source.bus.empty() && !audio::detail::has_bus(source.bus))
            {
                out.push_back("The mixer has no bus '" + source.bus + "': it plays on the default one");
            }
            return out;
        }

        std::vector<std::string> listener_notes(world_t& world, ecs::entity_t)
        {
            u32 count = 0;
            for ([[maybe_unused]] const ecs::entity_t entity : world.registry.view<audio_listener_t, transform_t>())
            {
                count++;
            }
            if (count < 2) { return {}; }
            return {"More than one listener: only one of them hears"};
        }
    } // namespace

    bool muted() { return g_muted; }

    void set_muted(bool muted)
    {
        g_muted = muted;
        audio::detail::set_muted(muted);
    }

    void init(editor_context_t&)
    {
        asset_editors::add({
            .type_id = get_type_id<sound_t>(),
            .open = &open_sound,
            .load_when_inspected = true,
            .draw_inspector = &sound_inspector,
            .drop_in_viewport = &drop_in_viewport,
            .drop_on_entity = &drop_on_entity,
        });
        panels::add_component_notes(reflection::type_hash<audio_source_t>(), &source_notes);
        panels::add_component_notes(reflection::type_hash<audio_listener_t>(), &listener_notes);
        panels::add_component_footer(reflection::type_hash<audio_source_t>(), &source_footer);
        commands::set(command_e::MUTE_SOUND, {.id = "mute_sound",
                                              .label = "Mute Sound",
                                              .icon = "sound_on",
                                              .checked = [](const editor_context_t&, u32) { return g_muted; },
                                              .run =
                                                  [](world_t&, editor_context_t&, const commands::request_t&)
                                              {
                                                  set_muted(!g_muted);
                                                  settings::save();
                                              }});
    }

    void update(world_t& world, editor_context_t& ctx)
    {
        if (!std::exchange(g_wave_shown, false)) { g_wave = {}; }
        if (!std::exchange(g_preview.shown, false))
        {
            // no inspector to stop it with: once
            if (g_preview.seen) { stop_preview(); }
            else
            {
                audio::set_loop(g_preview.voice, false);
            }
        }

        const bool shown = std::exchange(g_listening.shown, false);
        if (g_listening.entity == ecs::NULL_ENTITY) { return; }
        if (!shown || ctx.mode != editor_mode_e::EDIT || !world.registry.valid(g_listening.entity))
        {
            g_listening = {};
            return;
        }
        const editor_camera_t& camera = scene_view::get().camera;
        g_listening.voice = audio::detail::audition(world, g_listening.entity,
                                                    trs(camera.position, camera.rotation, {1.0f, 1.0f, 1.0f}));
        if (!g_listening.voice) { g_listening = {}; }
    }
} // namespace tau::editor::sound_edit
