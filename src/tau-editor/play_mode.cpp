#include "play_mode.h"

#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/prefab_stage.h"
#include "tau/asset.h"
#include "tau/options.h"
#include "tau/scene_internal.h"
#include "tau/snapshot.h"
#include "tau/systems/guid.h"
#include "tau/world.h"

#include <string>

namespace tau::editor::play_mode
{
    namespace
    {
        snapshot::snapshot_t g_backup;
        // the edited scene's, for the scene restored at Stop
        std::string g_backup_path;

        void start(world_t& world, editor_context_t& ctx)
        {
            events::emit(events::event_e::PLAY_STARTING, world, ctx);

            g_backup = snapshot::capture(world);
            g_backup_path = scene::path(world, scene::active(world));
            // as the game starts; the graphics stay the editor's
            options::load(options::graphics_e::HOST);
            world.begin_play();
            ctx.mode = editor_mode_e::PLAY;
        }

        void stop(world_t& world, editor_context_t& ctx)
        {
            world.end_play();

            // the same content again: the renderer keeps its slots by guid; after a scene switch another level
            world.announce(scene::detail::switched(world) ? content_e::LOAD : content_e::REPLACED);
            world.clear();
            snapshot::restore(world, g_backup);
            scene::detail::set_path(world, scene::active(world), g_backup_path);
            snapshot::release(g_backup);
            assets::collect();

            ctx.mode = editor_mode_e::EDIT;
            // entities made during Play are gone
            ctx.selection.remove_if([&](u64 guid)
                                    { return guid_system::find(world.registry, guid) == ecs::NULL_ENTITY; });
            events::emit(events::event_e::PLAY_STOPPED, world, ctx);
        }
    } // namespace

    void init(editor_context_t&)
    {
        using commands::command_e;
        using commands::request_t;

        commands::set(command_e::PLAY,
                      {.id = "play",
                       .label = "Play",
                       .icon = "play",
                       .enabled = [](const editor_context_t& ctx)
                       { return ctx.project.loaded && ctx.mode == editor_mode_e::EDIT && !prefab_stage::is_open(); },
                       .run = [](world_t& world, editor_context_t& ctx, const request_t&) { start(world, ctx); }});
        commands::set(command_e::STOP,
                      {.id = "stop",
                       .label = "Stop",
                       .icon = "stop",
                       .enabled = [](const editor_context_t& ctx) { return ctx.mode != editor_mode_e::EDIT; },
                       .run = [](world_t& world, editor_context_t& ctx, const request_t&) { stop(world, ctx); }});

        // the old world went with its project, nothing to restore
        events::on(events::event_e::PROJECT_OPENED,
                   [](world_t&, editor_context_t& ctx)
                   {
                       ctx.mode = editor_mode_e::EDIT;
                       snapshot::release(g_backup);
                   });
    }
} // namespace tau::editor::play_mode
