#include "classes.h"

#include "tau/assets/class_list_format.h"
#include "tau/assets/shader.h"
#include "tau/log.h"
#include "tau/render/materials.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"
#include "tau/vfs.h"

#include <cstring>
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
        std::vector<class_t> g_classes;
        // cooked engine pass paths served from the list's folder
        std::vector<std::string> g_mounted;

        struct list_t
        {
            std::vector<class_t> classes;
            // alias -> physical file
            std::vector<std::pair<std::string, std::string>> mounts;
        };

        template <typename T>
        bool read(const std::vector<u8_t>& bytes, std::size_t& at, T& out)
        {
            if (at + sizeof(T) > bytes.size()) { return false; }
            std::memcpy(&out, bytes.data() + at, sizeof(T));
            at += sizeof(T);
            return true;
        }

        // dir: "<ns>://assets/.classes"
        bool read_list(const std::string& dir, const std::string& file, list_t& out)
        {
            const std::vector<u8_t> bytes = vfs::read_bytes(file).value_or(std::vector<u8_t>{});
            std::size_t at = 0;
            class_list_header_t header;
            if (!read(bytes, at, header) || header.magic != TAU_CLASS_LIST_MAGIC ||
                header.version != TAU_CLASS_LIST_VERSION)
            {
                TAU_LOG_ERROR("CLASSES", "{} is no class list of this engine version, recook", file);
                return false;
            }

            for (u32_t i = 0; i < header.class_count; i++)
            {
                class_list_class_t entry;
                if (!read(bytes, at, entry)) { return false; }
                out.classes.push_back({entry.guid, entry.name, (entry.flags & CLASS_LIST_SHADED) != 0});
            }

            for (u32_t i = 0; i < header.override_count; i++)
            {
                class_list_override_t entry;
                if (!read(bytes, at, entry)) { return false; }

                const std::string cooked = assets::cooked_path(get_type_id<shader_t>(), entry.path);
                const std::optional<vfs::asset_path_parts_t> parts = vfs::split_asset_path(cooked);
                if (!parts) { continue; }
                out.mounts.emplace_back(cooked, vfs::resolve(dir + "/" + std::string(parts->rel)));
            }
            return true;
        }
    } // namespace

    void load()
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
            g_classes = std::move(list.classes);

            std::vector<std::string> names;
            for (const class_t& c : g_classes) { names.push_back(c.name); }
            pipelines::set_class_names(names);

            if (!from.empty())
            {
                TAU_LOG_INFO("CLASSES", "{} material classes, {} passes cooked against them ({})", g_classes.size(),
                             g_mounted.size(), from);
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
    }

    u32_t index_of(asset_guid_t shader)
    {
        std::scoped_lock lock(g_mutex);
        for (u32_t i = 0; i < g_classes.size(); i++)
        {
            if (g_classes[i].guid == shader) { return i; }
        }
        return TAU_MATERIAL_CLASS_NONE;
    }

    u32_t count()
    {
        std::scoped_lock lock(g_mutex);
        return static_cast<u32_t>(g_classes.size());
    }

    std::string name(u32_t index)
    {
        std::scoped_lock lock(g_mutex);
        return index < g_classes.size() ? g_classes[index].name : std::string{};
    }

    bool shaded(u32_t index)
    {
        std::scoped_lock lock(g_mutex);
        return index < g_classes.size() && g_classes[index].shaded;
    }
} // namespace tau::renderer::classes
