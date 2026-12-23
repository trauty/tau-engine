#include "classes.h"

#include "tau/assets/class_list_format.h"
#include "tau/assets/shader.h"
#include "tau/bytes.h"
#include "tau/log.h"
#include "tau/render/materials.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"
#include "tau/vfs.h"

#include <algorithm>
#include <mutex>
#include <string>
#include <vector>

namespace tau::renderer::classes
{
    namespace
    {
        struct class_t
        {
            asset_guid_t guid = 0;
            std::string name;
            bool shaded = false;
        };

        std::mutex g_mutex;
        // the applied list: class ids
        std::vector<class_t> g_classes;
        // read by prepare(), applied by apply()
        std::vector<class_t> g_prepared;
        bool g_have_prepared = false;
        std::string g_prepared_from;
        std::vector<asset_guid_t> g_changing;
        // cooked engine pass paths served from the list's folder
        std::vector<std::string> g_mounted;

        struct list_t
        {
            std::vector<class_t> classes;
            // alias -> physical file
            std::vector<std::pair<std::string, std::string>> mounts;
        };

        // dir: "<ns>://assets/.classes"
        bool read_list(const std::string& dir, const std::string& file, list_t& out)
        {
            const std::vector<u8> bytes = vfs::read_bytes(file).value_or(std::vector<u8>{});
            byte_reader_t in{bytes};
            const class_list_header_t header = in.read<class_list_header_t>();
            if (!in.ok || header.magic != TAU_CLASS_LIST_MAGIC || header.version != TAU_CLASS_LIST_VERSION)
            {
                TAU_LOG_ERROR("CLASSES", "{} is no class list of this engine version, recook", file);
                return false;
            }

            for (u32 i = 0; i < header.class_count; i++)
            {
                class_list_class_t entry = in.read<class_list_class_t>();
                if (!in.ok) { return false; }
                entry.name[sizeof(entry.name) - 1] = '\0';
                out.classes.push_back({entry.guid, entry.name, (entry.flags & CLASS_LIST_SHADED) != 0});
            }

            for (u32 i = 0; i < header.override_count; i++)
            {
                const class_list_override_t entry = in.read<class_list_override_t>();
                if (!in.ok) { return false; }

                const std::string name = assets::cooked_name(get_type_id<shader_t>(), entry.guid);
                if (name.empty()) { continue; }
                out.mounts.emplace_back(vfs::asset_path(vfs::ENGINE_NS, name), vfs::resolve(dir + "/" + name));
            }
            return true;
        }
    } // namespace

    void load()
    {
        prepare();
        apply();
    }

    void prepare(std::span<const asset_guid_t> changing)
    {
        list_t list;
        std::string from;
        for (const std::string_view ns : {vfs::GAME_NS, vfs::ENGINE_NS})
        {
            const std::string dir = vfs::asset_path(ns, CLASS_LIST_DIR);
            const std::string file = dir + "/" + std::string(CLASS_LIST_FILE);
            if (!vfs::exists(file)) { continue; }
            if (read_list(dir, file, list)) { from = file; }
            break;
        }
        if (from.empty())
        {
            TAU_LOG_WARN("CLASSES", "No material class list: every material shades as a plain surface");
        }

        {
            std::scoped_lock lock(g_mutex);
            for (const std::string& alias : g_mounted) { vfs::unmount(alias); }
            g_mounted.clear();
            for (const auto& [alias, physical] : list.mounts)
            {
                vfs::mount(alias, physical);
                g_mounted.push_back(alias);
            }
            g_prepared = std::move(list.classes);
            g_have_prepared = true;
            g_prepared_from = from;
            g_changing.assign(changing.begin(), changing.end());
        }

        // the changing classes' materials to the placeholder
        if (!changing.empty()) { materials::resolve_classes(); }
    }

    void apply()
    {
        {
            std::scoped_lock lock(g_mutex);
            if (g_have_prepared)
            {
                g_classes = std::move(g_prepared);
                g_prepared.clear();
                g_have_prepared = false;
            }
            g_changing.clear();

            std::vector<std::string> names;
            for (const class_t& c : g_classes) { names.push_back(c.name); }
            pipelines::set_class_names(names);

            if (!g_prepared_from.empty())
            {
                TAU_LOG_INFO("CLASSES", "{} material classes, {} passes cooked against them ({})", g_classes.size(),
                             g_mounted.size(), g_prepared_from);
            }
        }

        materials::resolve_classes();
    }

    void shutdown()
    {
        std::scoped_lock lock(g_mutex);
        for (const std::string& alias : g_mounted) { vfs::unmount(alias); }
        g_mounted.clear();
        g_classes.clear();
        g_prepared.clear();
        g_have_prepared = false;
        g_changing.clear();
    }

    u32 index_of(asset_guid_t shader)
    {
        std::scoped_lock lock(g_mutex);
        for (u32 i = 0; i < g_classes.size(); i++)
        {
            if (g_classes[i].guid == shader) { return i; }
        }
        return TAU_MATERIAL_CLASS_NONE;
    }

    bool is_class(asset_guid_t shader)
    {
        std::scoped_lock lock(g_mutex);
        const auto has = [shader](const std::vector<class_t>& list)
        { return std::ranges::any_of(list, [shader](const class_t& c) { return c.guid == shader; }); };
        return has(g_classes) || (g_have_prepared && has(g_prepared));
    }

    bool changing(asset_guid_t shader)
    {
        std::scoped_lock lock(g_mutex);
        return std::ranges::find(g_changing, shader) != g_changing.end();
    }

    u32 count()
    {
        std::scoped_lock lock(g_mutex);
        return static_cast<u32>(g_classes.size());
    }

    std::string name(u32 index)
    {
        std::scoped_lock lock(g_mutex);
        return index < g_classes.size() ? g_classes[index].name : std::string{};
    }

    bool shaded(u32 index)
    {
        std::scoped_lock lock(g_mutex);
        return index < g_classes.size() && g_classes[index].shaded;
    }
} // namespace tau::renderer::classes
