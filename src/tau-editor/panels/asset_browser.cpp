#include "asset_browser.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/commands.h"
#include "tau-editor/data_edit.h"
#include "tau-editor/events.h"
#include "tau-editor/file_tree.h"
#include "tau-editor/history.h"
#include "tau-editor/multi_select.h"
#include "tau-editor/panels/hierarchy.h"
#include "tau-editor/prefab_edit.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/project_manager.h"
#include "tau-editor/thumbnails.h"
#include "tau/asset.h"
#include "tau/assets/model.h"
#include "tau/assets/texture.h"
#include "tau/engine.h"
#include "tau/log.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/systems/guid.h"
#include "tau/vfs.h"

#include <SDL3/SDL_misc.h>
#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace tau::editor::panels
{
    namespace
    {
        enum class root_e : u8
        {
            GAME,
            ENGINE,
        };

        struct item_t
        {
            std::string name;
            std::string rel;
            bool is_dir = false;
            const asset_type_t* type = nullptr;
            // part of a model, shown in its band: read-only, rel is <model rel>/<name>
            bool sub = false;

            // made at the listing
            std::string vfs;
            // the stem, a folder's name
            std::string label;
            // the type's key in capitals
            std::string type_label;
            // the label cut to fitted_width at fitted_font
            std::string fitted;
            f32 fitted_width = -1.0f;
            f32 fitted_font = 0.0f;
        };

        struct folder_t
        {
            std::string name;
            std::string rel;
            std::vector<folder_t> children;
        };

        enum class action_kind_e : u8
        {
            NONE,
            NEW_FOLDER,
            NEW_ASSET,
            NEW_DATA,
            RENAME,
            DUPLICATE,
            REMOVE,
            MOVE,
            MAKE_PREFAB,
            EXTRACT,
        };

        struct action_t
        {
            action_kind_e kind = action_kind_e::NONE;
            std::string rel;
            std::vector<std::string> rels;
            u64 entity = 0;
            // NEW_ASSET
            u64 type_id = 0;
            // NEW_DATA
            u32 data_type = 0;
        };

        constexpr f32 TILE_MIN = 48.0f;
        constexpr f32 TILE_MAX = 160.0f;

        struct state_t
        {
            root_e root = root_e::GAME;
            std::string dir;

            std::vector<item_t> items;
            // by rel, views of the items' own
            std::unordered_map<std::string_view, i32> index;
            folder_t game_tree;
            folder_t engine_tree;
            // the file tree's, at the listing
            u64 listed_generation = 0;
            bool stale = true;

            // rels; the primary is the clicked or keyboard-moved tile, the inspector shows it
            selection_t<std::string> selection;
            multi_select::anchor_t<std::string> anchor;
            // the tile with the keyboard focus this frame
            i32 focused = -1;
            // takes the keyboard focus when drawn: the tile after a delete, the folder left by a step up
            std::string focus;
            // a tile being dragged: drawn while scrolled away, its drag keeps its preview
            std::string drag_source;

            std::string renaming;
            bool rename_focus = false;
            char rename_buf[256] = {};

            char search[128] = {};
            f32 tile = 76.0f;
            // Ctrl + wheel, applied by whole notches
            f32 zoom_wheel = 0.0f;

            // models whose band is open, by rel
            std::unordered_set<std::string> open_models;

            action_t action;
        };

        state_t g;

        fs::path root_dir(const editor_context_t& ctx, root_e root)
        { return root == root_e::GAME ? fs::path(ctx.project.assets_dir) : project_manager::engine_layout().assets; }

        std::string vfs_of(root_e root, const std::string& rel)
        { return vfs::asset_path(root == root_e::GAME ? vfs::GAME_NS : vfs::ENGINE_NS, rel); }

        std::string join(const std::string& dir, const std::string& name)
        { return dir.empty() ? name : dir + "/" + name; }

        bool editable(const editor_context_t& ctx)
        { return g.root == root_e::GAME && ctx.mode == editor_mode_e::EDIT && !ctx.project.assets_dir.empty(); }

        bool can_edit_assets(const editor_context_t& ctx) { return editable(ctx) && g.renaming.empty(); }

        // percent-encoded; a drive letter goes after a third slash (file:///C:/...)
        std::string file_url(const fs::path& path)
        {
            const std::u8string utf8 = path.generic_u8string();
            std::string url = "file://";
            if (!utf8.starts_with(u8'/')) { url += '/'; }
            for (const char8_t c : utf8)
            {
                const bool plain = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                                   std::strchr("-._~/:", static_cast<char>(c)) != nullptr;
                if (plain && c != 0) { url += static_cast<char>(c); }
                else
                {
                    char hex[4];
                    std::snprintf(hex, sizeof(hex), "%%%02X", static_cast<unsigned>(c));
                    url += hex;
                }
            }
            return url;
        }

        bool contains_ci(std::string_view haystack, std::string_view needle)
        {
            auto lower = [](unsigned char c) { return std::tolower(c); };
            return std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end(),
                               [&](char a, char b) { return lower(a) == lower(b); }) != haystack.end();
        }

        // not hidden, not a sidecar
        bool listed(std::string_view name) { return !name.empty() && name.front() != '.' && !name.ends_with(".meta"); }

        // no hidden folder on the way
        bool listed_path(std::string_view rel)
        {
            for (size_t start = 0; start <= rel.size();)
            {
                const size_t slash = std::min(rel.find('/', start), rel.size());
                if (!listed(rel.substr(start, slash - start))) { return false; }
                start = slash + 1;
            }
            return true;
        }

        std::string_view name_of(std::string_view rel)
        {
            const size_t slash = rel.rfind('/');
            return slash == std::string_view::npos ? rel : rel.substr(slash + 1);
        }

        const file_tree::root_t* tree_root(const file_tree::tree_t* tree, const fs::path& dir)
        {
            if (!tree || dir.empty()) { return nullptr; }
            for (const file_tree::root_t& root : tree->roots)
            {
                if (root.dir == dir) { return &root; }
            }
            return nullptr;
        }

        void build_tree(const file_tree::root_t* root, folder_t& folder)
        {
            folder.children.clear();
            if (!root) { return; }
            file_tree::for_children(root->entries, folder.rel,
                                    [&](const file_tree::entry_t& entry)
                                    {
                                        const std::string_view name = name_of(entry.rel);
                                        if (!entry.is_dir || !listed(name)) { return; }
                                        folder_t& child = folder.children.emplace_back();
                                        child.name = name;
                                        child.rel = entry.rel;
                                    });
            for (folder_t& child : folder.children) { build_tree(root, child); }
        }

        std::string type_label(const item_t& item)
        {
            if (item.is_dir) { return {}; }
            if (!item.type) { return "FILE"; }

            std::string label(item.type->key);
            std::transform(label.begin(), label.end(), label.begin(), [](unsigned char c) { return std::toupper(c); });
            return label;
        }

        item_t make_item(std::string rel, bool is_dir, const asset_type_t* type, bool sub)
        {
            item_t item;
            item.name = name_of(rel);
            item.rel = std::move(rel);
            item.is_dir = is_dir;
            item.type = type;
            item.sub = sub;
            item.vfs = vfs_of(g.root, item.rel);
            item.label = is_dir ? item.name : fs::path(item.name).stem().string();
            item.type_label = type_label(item);
            return item;
        }

        // from the file tree, no disk access
        void relist(const editor_context_t& ctx)
        {
            const std::shared_ptr<const file_tree::tree_t> tree = file_tree::tree();
            g.listed_generation = tree ? tree->generation : 0;
            const file_tree::root_t* root = tree_root(tree.get(), root_dir(ctx, g.root));

            g.index.clear();
            g.items.clear();
            auto add = [&](const file_tree::entry_t& entry)
            {
                const asset_type_t* type = entry.is_dir ? nullptr : assets::type_by_path(name_of(entry.rel));
                g.items.push_back(make_item(entry.rel, entry.is_dir, type, false));
            };

            if (root && g.search[0] != '\0')
            {
                for (const file_tree::entry_t& entry : root->entries)
                {
                    if (!entry.is_dir && contains_ci(name_of(entry.rel), g.search) && listed_path(entry.rel))
                    {
                        add(entry);
                    }
                }
            }
            else if (root)
            {
                file_tree::for_children(root->entries, g.dir,
                                        [&](const file_tree::entry_t& entry)
                                        {
                                            if (listed(name_of(entry.rel))) { add(entry); }
                                        });
            }

            std::sort(g.items.begin(), g.items.end(),
                      [](const item_t& a, const item_t& b)
                      {
                          if (a.is_dir != b.is_dir) { return a.is_dir; }
                          return std::lexicographical_compare(a.name.begin(), a.name.end(), b.name.begin(),
                                                              b.name.end(), [](unsigned char x, unsigned char y)
                                                              { return std::tolower(x) < std::tolower(y); });
                      });

            for (size_t i = 0; i < g.items.size(); i++)
            {
                const item_t& model = g.items[i];
                if (!model.type || !model.type->has_sub_assets || !g.open_models.contains(model.rel)) { continue; }

                const model_t* manifest = assets::get(assets::load<model_t>(model.vfs));
                if (!manifest) { continue; }

                std::vector<item_t> parts;
                for (const model_sub_asset_t& sub : manifest->sub_assets)
                {
                    parts.push_back(
                        make_item(model.rel + "/" + sub.name, false, assets::type_by_id(sub.type_id), true));
                }
                g.items.insert(g.items.begin() + static_cast<std::ptrdiff_t>(i) + 1,
                               std::make_move_iterator(parts.begin()), std::make_move_iterator(parts.end()));
                i += parts.size();
            }

            g.index.reserve(g.items.size());
            for (size_t i = 0; i < g.items.size(); i++) { g.index.emplace(g.items[i].rel, static_cast<i32>(i)); }
            g.selection.remove_if([](const std::string& rel) { return !g.index.contains(rel); });
            g.anchor.list_changed = true;

            g.game_tree.name = "Assets";
            build_tree(tree_root(tree.get(), root_dir(ctx, root_e::GAME)), g.game_tree);
            g.engine_tree.name = "Engine";
            build_tree(tree_root(tree.get(), root_dir(ctx, root_e::ENGINE)), g.engine_tree);

            g.stale = false;
        }

        void navigate(root_e root, const std::string& dir)
        {
            g.root = root;
            g.dir = dir;
            g.search[0] = '\0';
            g.selection.clear();
            g.renaming.clear();
            g.focus.clear();
            g.stale = true;
        }

        // -1 when not listed
        i32 item_index(std::string_view rel)
        {
            const auto it = g.index.find(rel);
            return it != g.index.end() ? it->second : -1;
        }

        const item_t* find_item(std::string_view rel)
        {
            const i32 i = item_index(rel);
            return i >= 0 ? &g.items[static_cast<size_t>(i)] : nullptr;
        }

        void inspect(editor_context_t& ctx, const std::string& rel)
        {
            const item_t* item = find_item(rel);
            if (!item || item->is_dir || !item->type) { return; }

            ctx.inspected_asset = vfs_of(g.root, rel);
            ctx.selection.clear();
        }

        void start_rename(const std::string& rel)
        {
            const item_t* item = find_item(rel);
            if (!item) { return; }

            const std::string name = item->is_dir ? item->name : fs::path(item->name).stem().string();
            std::snprintf(g.rename_buf, sizeof(g.rename_buf), "%s", name.c_str());
            g.renaming = rel;
            g.rename_focus = true;
        }

        // the selection in listing order when the tile is in it, else the tile
        std::string drag_payload(const item_t& tile, bool selected)
        {
            std::string data;
            for (const item_t& item : g.items)
            {
                if (selected ? g.selection.contains(item.rel) : &item == &tile)
                {
                    data += item.vfs;
                    data += '\0';
                }
            }
            return data;
        }

        // call between Begin/EndDragDropTarget
        void accept_drops(const std::string& dir)
        {
            // the project's assets: the engine's stay
            std::vector<std::string> rels;
            for (const std::string& path : payload_paths(ImGui::GetDragDropPayload()))
            {
                if (std::string rel = asset_files::rel_of(path); !rel.empty()) { rels.push_back(std::move(rel)); }
            }
            if (!rels.empty() && ImGui::AcceptDragDropPayload(ASSET_PAYLOAD))
            {
                g.action = {action_kind_e::MOVE, dir, std::move(rels)};
            }

            if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(ENTITY_PAYLOAD))
            {
                g.action = {action_kind_e::MAKE_PREFAB, dir, {}, *static_cast<const u64*>(payload->Data)};
            }
        }

        void folder_drop_target(const editor_context_t& ctx, const std::string& dir)
        {
            if (!editable(ctx) || !ImGui::BeginDragDropTarget()) { return; }
            accept_drops(dir);
            ImGui::EndDragDropTarget();
        }

        // whole grid, folder tiles get prio as smaller targets
        void grid_drop_target(const editor_context_t& ctx)
        {
            ImGuiWindow* window = ImGui::GetCurrentWindow();
            if (!editable(ctx) || !ImGui::BeginDragDropTargetCustom(window->InnerRect, window->GetID("##grid_drop")))
            {
                return;
            }
            accept_drops(g.dir);
            ImGui::EndDragDropTarget();
        }

        void draw_folder(const editor_context_t& ctx, root_e root, const folder_t& folder)
        {
            ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth;
            if (folder.children.empty()) { flags |= ImGuiTreeNodeFlags_Leaf; }
            if (g.root == root && g.dir == folder.rel && g.search[0] == '\0') { flags |= ImGuiTreeNodeFlags_Selected; }
            if (folder.rel.empty() || (g.root == root && g.dir.starts_with(folder.rel + "/")))
            {
                ImGui::SetNextItemOpen(true, folder.rel.empty() ? ImGuiCond_Once : ImGuiCond_Appearing);
            }

            const bool open =
                ImGui::TreeNodeEx(folder.rel.empty() ? folder.name.c_str() : (folder.rel + "##dir").c_str(), flags,
                                  "%s", folder.name.c_str());
            if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) { navigate(root, folder.rel); }
            if (root == root_e::GAME) { folder_drop_target(ctx, folder.rel); }

            if (open)
            {
                for (const folder_t& child : folder.children) { draw_folder(ctx, root, child); }
                ImGui::TreePop();
            }
        }

        void draw_breadcrumbs(const editor_context_t& ctx)
        {
            const char* root_name = g.root == root_e::GAME ? "Assets" : "Engine";
            if (ImGui::SmallButton(root_name)) { navigate(g.root, {}); }
            if (g.root == root_e::GAME) { folder_drop_target(ctx, {}); }

            std::string path;
            size_t start = 0;
            while (!g.dir.empty() && start <= g.dir.size())
            {
                const size_t slash = g.dir.find('/', start);
                const std::string part =
                    g.dir.substr(start, slash == std::string::npos ? std::string::npos : slash - start);
                path = join(path, part);

                ImGui::SameLine(0.0f, 2.0f);
                ImGui::TextDisabled("/");
                ImGui::SameLine(0.0f, 2.0f);
                if (ImGui::SmallButton((part + "##crumb" + path).c_str())) { navigate(g.root, path); }
                if (g.root == root_e::GAME) { folder_drop_target(ctx, path); }

                if (slash == std::string::npos) { break; }
                start = slash + 1;
            }
        }

        void new_menu_items(const editor_context_t& ctx)
        {
            const bool can = editable(ctx);
            if (ImGui::MenuItem("Folder", nullptr, false, can)) { g.action = {action_kind_e::NEW_FOLDER}; }
            for (const asset_editors::asset_editor_t& editor : asset_editors::all())
            {
                if (editor.create && ImGui::MenuItem(editor.create_label, nullptr, false, can))
                {
                    g.action = {action_kind_e::NEW_ASSET};
                    g.action.type_id = editor.type_id;
                }
            }
            if (const u32 data_type = data_edit::new_menu(can))
            {
                g.action = {action_kind_e::NEW_DATA};
                g.action.data_type = data_type;
            }
        }

        ImU32 type_color(const item_t& item)
        {
            if (item.is_dir) { return IM_COL32(200, 170, 90, 255); }
            if (!item.type) { return IM_COL32(110, 110, 110, 255); }

            const asset_editors::asset_editor_t* editor = asset_editors::of(item.type->id);
            return editor ? editor->color : IM_COL32(150, 150, 150, 255);
        }

        // cut with an ellipsis to width, at a character's start
        std::string fit(const std::string& text, f32 width)
        {
            if (ImGui::CalcTextSize(text.c_str()).x <= width) { return text; }

            const f32 room = std::max(width - ImGui::CalcTextSize("...").x, 0.0f);
            const char* end = text.c_str();
            ImGui::GetFont()->CalcTextSizeA(ImGui::GetFontSize(), room, 0.0f, text.c_str(), text.c_str() + text.size(),
                                            &end);
            return std::string(text.c_str(), end) + "...";
        }

        const std::string& fitted(item_t& item, f32 width)
        {
            if (item.fitted_width != width || item.fitted_font != ImGui::GetFontSize())
            {
                item.fitted = fit(item.label, width);
                item.fitted_width = width;
                item.fitted_font = ImGui::GetFontSize();
            }
            return item.fitted;
        }

        void draw_icon(ImDrawList* draw, const item_t& item, ImVec2 min, ImVec2 max)
        {
            const asset_editors::asset_editor_t* editor = item.type ? asset_editors::of(item.type->id) : nullptr;
            if (editor && editor->subject)
            {
                if (const std::optional<thumbnails::tile_t> tile = thumbnails::request(item.vfs))
                {
                    draw->AddImage((ImTextureID)(intptr_t)tile->image, min, max, ImVec2(tile->uv0.x, tile->uv0.y),
                                   ImVec2(tile->uv1.x, tile->uv1.y));
                    return;
                }
            }

            const ImU32 color = type_color(item);
            if (item.is_dir)
            {
                const f32 w = max.x - min.x;
                const f32 h = max.y - min.y;
                draw->AddRectFilled(ImVec2(min.x, min.y + h * 0.12f), ImVec2(min.x + w * 0.42f, min.y + h * 0.3f),
                                    color, 3.0f);
                draw->AddRectFilled(ImVec2(min.x, min.y + h * 0.24f), max, color, 4.0f);
                return;
            }

            draw->AddRectFilled(min, max, color & IM_COL32(255, 255, 255, 90), 4.0f);
            draw->AddRect(min, max, color, 4.0f, 0, 2.0f);

            const ImVec2 size = ImGui::CalcTextSize(item.type_label.c_str());
            draw->AddText(ImVec2((min.x + max.x - size.x) * 0.5f, (min.y + max.y - size.y) * 0.5f),
                          ImGui::GetColorU32(ImGuiCol_Text), item.type_label.c_str());
        }

        bool unsaved(const item_t& item)
        {
            if (item.is_dir || !item.type) { return false; }
            const asset_editors::asset_editor_t* editor = asset_editors::of(item.type->id);
            return history::is_dirty(history::asset_doc(item.vfs)) ||
                   (editor && editor->unsaved && editor->unsaved(item.vfs));
        }

        void item_context_menu(const editor_context_t& ctx, const item_t& item)
        {
            if (!ImGui::BeginPopupContextItem()) { return; }

            using commands::command_e;
            commands::menu_item(ctx, {.command = command_e::OPEN_ASSET, .path = item.rel});
            ImGui::Separator();

            const bool editing = ctx.mode == editor_mode_e::EDIT;
            const history::doc_t doc = history::asset_doc(item.vfs);
            if (ImGui::MenuItem("Save", nullptr, false, editing && unsaved(item))) { history::save_asset(doc); }
            if (ImGui::MenuItem("Revert", nullptr, false, editing && unsaved(item))) { history::revert_asset(doc); }
            ImGui::Separator();

            const asset_editors::asset_editor_t* editor = item.type ? asset_editors::of(item.type->id) : nullptr;
            if (item.sub && editor && editor->extract)
            {
                if (ImGui::MenuItem(("Extract " + std::string(item.type->display_name)).c_str(), nullptr, false,
                                    editable(ctx)))
                {
                    g.action = {action_kind_e::EXTRACT, item.rel};
                }
                if (ImGui::IsItemHovered())
                {
                    ImGui::SetTooltip("Writes an editable copy beside the model and draws the model with it");
                }
                ImGui::Separator();
            }
            // the right click selected the item
            ImGui::BeginDisabled(item.sub);
            commands::menu_item(ctx, {.command = command_e::RENAME_ASSET, .path = item.rel});
            ImGui::BeginDisabled(item.is_dir);
            commands::menu_item(ctx, command_e::DUPLICATE_ASSETS);
            ImGui::EndDisabled();
            commands::menu_item(ctx, command_e::DELETE_ASSETS);
            ImGui::EndDisabled();
            ImGui::Separator();
            if (ImGui::MenuItem("Show in File Manager"))
            {
                const fs::path at = root_dir(ctx, g.root) / item.rel;
                const fs::path dir = item.is_dir ? at : at.parent_path();
                SDL_OpenURL(file_url(dir).c_str());
            }
            ImGui::EndPopup();
        }

        void toggle_band(const std::string& rel)
        {
            if (!g.open_models.erase(rel)) { g.open_models.insert(rel); }
            g.stale = true;
        }

        // a folder entered, a model's parts shown or hidden, else the asset's editor
        void open_item(world_t& world, editor_context_t& ctx, const item_t& item)
        {
            if (item.is_dir) { navigate(g.root, item.rel); }
            else if (item.type && item.type->has_sub_assets) { toggle_band(item.rel); }
            else if (const asset_editors::asset_editor_t* editor =
                         item.type ? asset_editors::of(item.type->id) : nullptr;
                     editor && editor->open)
            {
                editor->open(world, ctx, item.vfs);
            }
        }

        // the folder left keeps the selection and the keyboard
        void go_up()
        {
            const std::string left = g.dir;
            const size_t slash = left.rfind('/');
            navigate(g.root, slash == std::string::npos ? std::string() : left.substr(0, slash));
            g.selection.set(left);
            g.focus = left;
        }

        // ImGui's rule: the first tile after the primary that stays, else the last one before it
        std::string after_removal()
        {
            const i32 from = item_index(g.selection.primary());
            if (from < 0) { return {}; }

            // selected, or inside a selected folder or model
            const auto goes = [](const item_t& item)
            {
                for (size_t end = item.rel.find('/'); end != std::string::npos; end = item.rel.find('/', end + 1))
                {
                    if (g.selection.contains(item.rel.substr(0, end))) { return true; }
                }
                return g.selection.contains(item.rel);
            };
            const i32 count = static_cast<i32>(g.items.size());
            for (i32 i = from + 1; i < count; i++)
            {
                if (!goes(g.items[static_cast<size_t>(i)])) { return g.items[static_cast<size_t>(i)].rel; }
            }
            for (i32 i = from - 1; i >= 0; i--)
            {
                if (!goes(g.items[static_cast<size_t>(i)])) { return g.items[static_cast<size_t>(i)].rel; }
            }
            return {};
        }

        void draw_tile(world_t& world, editor_context_t& ctx, item_t& item, i32 index, ImVec2 pos)
        {
            const f32 text_h = ImGui::GetTextLineHeightWithSpacing();
            const ImVec2 size(g.tile, g.tile + text_h);
            const ImVec2 max(pos.x + size.x, pos.y + size.y);
            const bool renaming = g.renaming == item.rel;
            const bool model = item.type && item.type->has_sub_assets;
            bool selected = g.selection.contains(item.rel);

            ImGui::PushID(item.rel.c_str());
            ImGui::SetCursorScreenPos(pos);
            ImGui::SetNextItemSelectionUserData(index);
            // the highlight is drawn below, rounded; the gaps stay empty for box selection
            ImGuiSelectableFlags flags = ImGuiSelectableFlags_NoPadWithHalfSpacing;
            if (renaming || model) { flags |= ImGuiSelectableFlags_AllowOverlap; }
            for (const ImGuiCol col : {ImGuiCol_Header, ImGuiCol_HeaderHovered, ImGuiCol_HeaderActive})
            {
                ImGui::PushStyleColor(col, IM_COL32(0, 0, 0, 0));
            }
            ImGui::Selectable("##tile", selected, flags, size);
            ImGui::PopStyleColor(3);
            if (ImGui::IsItemToggledSelection()) { selected = !selected; }
            const bool hovered = ImGui::IsItemHovered();
            if (ImGui::IsItemFocused()) { g.focused = index; }
            if (g.focus == item.rel)
            {
                ImGui::SetKeyboardFocusHere(-1);
                g.focus.clear();
            }

            // box selection submits rows out of view: no drawing, no thumbnail requests there
            if (ImGui::IsRectVisible(pos, max))
            {
                ImDrawList* draw = ImGui::GetWindowDrawList();
                if (item.sub)
                {
                    draw->AddRectFilled(ImVec2(pos.x - 2.0f, pos.y), ImVec2(max.x + 2.0f, max.y),
                                        ImGui::GetColorU32(ImGuiCol_FrameBg), 0.0f);
                }
                if (selected || hovered)
                {
                    draw->AddRectFilled(pos, max,
                                        ImGui::GetColorU32(selected ? ImGuiCol_Header : ImGuiCol_HeaderHovered), 4.0f);
                }

                const f32 pad = g.tile * 0.12f;
                draw_icon(draw, item, ImVec2(pos.x + pad, pos.y + pad),
                          ImVec2(pos.x + g.tile - pad, pos.y + g.tile - pad));

                if (!renaming)
                {
                    const char* mark = unsaved(item) ? "*" : "";
                    const std::string name = fitted(item, g.tile - 4.0f - ImGui::CalcTextSize(mark).x) + mark;
                    const f32 w = ImGui::CalcTextSize(name.c_str()).x;
                    draw->AddText(ImVec2(pos.x + (g.tile - w) * 0.5f, pos.y + g.tile),
                                  ImGui::GetColorU32(ImGuiCol_Text), name.c_str());
                }
            }

            if (hovered && !ImGui::IsMouseDragging(ImGuiMouseButton_Left))
            {
                ImGui::SetTooltip("%s\n%s", item.rel.c_str(),
                                  item.is_dir ? "Folder"
                                  : item.type ? item.type->display_name.data()
                                              : "Not an asset");
            }
            if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) { open_item(world, ctx, item); }

            if (ImGui::BeginDragDropSource())
            {
                g.drag_source = item.rel;
                if (!ImGui::GetDragDropPayload())
                {
                    const std::string data = drag_payload(item, selected);
                    ImGui::SetDragDropPayload(ASSET_PAYLOAD, data.data(), data.size());
                }
                const ImGuiPayload* payload = ImGui::GetDragDropPayload();
                const char* data = static_cast<const char*>(payload->Data);
                const auto count = std::count(data, data + payload->DataSize, '\0');
                if (count > 1) { ImGui::Text("%d items", static_cast<i32>(count)); }
                else
                {
                    ImGui::TextUnformatted(item.name.c_str());
                }
                ImGui::EndDragDropSource();
            }
            if (item.is_dir && g.root == root_e::GAME) { folder_drop_target(ctx, item.rel); }

            item_context_menu(ctx, item);

            if (renaming)
            {
                ImGui::SetCursorScreenPos(ImVec2(pos.x, pos.y + g.tile));
                ImGui::SetNextItemWidth(g.tile);
                if (g.rename_focus)
                {
                    ImGui::SetKeyboardFocusHere();
                    g.rename_focus = false;
                }

                constexpr ImGuiInputTextFlags input_flags =
                    ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll;
                const bool commit = ImGui::InputText("##rename", g.rename_buf, sizeof(g.rename_buf), input_flags);
                if (commit || ImGui::IsItemDeactivated())
                {
                    if (commit || !ImGui::IsKeyPressed(ImGuiKey_Escape, false))
                    {
                        g.action = {action_kind_e::RENAME, item.rel, {g.rename_buf}};
                    }
                    g.renaming.clear();
                }
            }

            // the chevron opens the model's parts in a band beside it
            if (model)
            {
                const f32 arrow = ImGui::GetFrameHeight();
                ImGui::SetCursorScreenPos(ImVec2(pos.x + g.tile - arrow, pos.y + (g.tile - arrow) * 0.5f));
                const bool open = g.open_models.contains(item.rel);
                ImGui::PushItemFlag(ImGuiItemFlags_NoNav, true);
                if (ImGui::ArrowButton("##parts", open ? ImGuiDir_Left : ImGuiDir_Right)) { toggle_band(item.rel); }
                ImGui::PopItemFlag();
                if (ImGui::IsItemHovered())
                {
                    ImGui::SetTooltip(open ? "Hide the model's parts" : "Show the model's parts");
                }
            }

            ImGui::PopID();
        }

        // Ctrl + wheel: the tile size, the tile under the mouse kept under it
        void zoom_tiles(ImVec2 start, ImVec2 step, i32 columns, f32 avail)
        {
            const ImGuiIO& io = ImGui::GetIO();
            if (ImGui::IsWindowAppearing()) { g.zoom_wheel = 0.0f; }
            if (!io.KeyCtrl || io.MouseWheel == 0.0f || !ImGui::IsWindowHovered() || ImGui::IsAnyItemActive())
            {
                return;
            }

            g.zoom_wheel += io.MouseWheel;
            const f32 notches = std::trunc(g.zoom_wheel);
            if (notches == 0.0f) { return; }
            g.zoom_wheel -= notches;

            const f32 tile = std::clamp(std::round(g.tile * std::pow(1.1f, notches)), TILE_MIN, TILE_MAX);
            if (tile == g.tile) { return; }
            g.tile = tile;

            const f32 nx = (io.MousePos.x - start.x) / step.x;
            const f32 ny = (io.MousePos.y - start.y) / step.y;
            const i32 count = static_cast<i32>(g.items.size());
            if (nx < 0.0f || ny < 0.0f || count == 0) { return; }
            const i32 under =
                std::min(static_cast<i32>(ny) * columns + std::min(static_cast<i32>(nx), columns - 1), count - 1);

            // next frame's layout
            const f32 gap = ImGui::GetStyle().ItemSpacing.x;
            const f32 step_x = tile + gap;
            const f32 step_y = tile + ImGui::GetTextLineHeightWithSpacing() + gap;
            const i32 next_columns = std::max(1, static_cast<i32>((avail + gap) / step_x));
            const f32 y = (static_cast<f32>(under / next_columns) + (ny - std::floor(ny))) * step_y;
            const f32 start_content = start.y - ImGui::GetWindowPos().y + ImGui::GetScrollY();
            ImGui::SetScrollY(start_content + y - (io.MousePos.y - ImGui::GetWindowPos().y));
        }

        void draw_grid(world_t& world, editor_context_t& ctx)
        {
            const f32 gap = ImGui::GetStyle().ItemSpacing.x;
            const ImVec2 step(g.tile + gap, g.tile + ImGui::GetTextLineHeightWithSpacing() + gap);
            const f32 avail = ImGui::GetContentRegionAvail().x;
            const i32 columns = std::max(1, static_cast<i32>((avail + gap) / step.x));
            const i32 count = static_cast<i32>(g.items.size());
            const ImVec2 start = ImGui::GetCursorScreenPos();

            if (!ImGui::GetDragDropPayload()) { g.drag_source.clear(); }

            // selected on release: a drag from a tile moves it, a box selection starts from the gaps and below
            constexpr ImGuiMultiSelectFlags ms_flags =
                ImGuiMultiSelectFlags_ClearOnEscape | ImGuiMultiSelectFlags_ClearOnClickVoid |
                ImGuiMultiSelectFlags_BoxSelect2d | ImGuiMultiSelectFlags_SelectOnClickRelease |
                ImGuiMultiSelectFlags_NavWrapX;
            const auto rel_at = [](i32 i) -> const std::string& { return g.items[static_cast<size_t>(i)].rel; };
            g.focused = -1;
            multi_select::restore(g.anchor, g.selection, &item_index);
            ImGuiMultiSelectIO* io = ImGui::BeginMultiSelect(ms_flags, static_cast<int>(g.selection.size()), count);
            multi_select::apply(io, g.selection, count, g.focused, rel_at);

            // by rows, the tiles in view; drawn wherever they are: the range's source, the renamed, the dragged and
            // the one taking the keyboard
            ImGuiListClipper clipper;
            clipper.Begin((count + columns - 1) / columns, step.y);
            if (io->RangeSrcItem >= 0 && io->RangeSrcItem < count)
            {
                clipper.IncludeItemByIndex(static_cast<i32>(io->RangeSrcItem) / columns);
            }
            for (const std::string* kept : {&g.renaming, &g.drag_source, &g.focus})
            {
                if (const i32 i = kept->empty() ? -1 : item_index(*kept); i >= 0)
                {
                    clipper.IncludeItemByIndex(i / columns);
                }
            }
            while (clipper.Step())
            {
                for (i32 row = clipper.DisplayStart; row < clipper.DisplayEnd; row++)
                {
                    for (i32 col = 0, i = row * columns; col < columns && i < count; col++, i++)
                    {
                        const ImVec2 pos(start.x + static_cast<f32>(col) * step.x,
                                         start.y + static_cast<f32>(row) * step.y);
                        draw_tile(world, ctx, g.items[static_cast<size_t>(i)], i, pos);
                    }
                }
            }
            clipper.End();

            if (g.items.empty()) { ImGui::TextDisabled(g.search[0] != '\0' ? "Nothing matches" : "Empty folder"); }

            // reserves the space without an item: a click there clears, a box selection starts there
            const ImVec2 rest = ImGui::GetContentRegionAvail();
            ImGui::Dummy(ImVec2(std::max(rest.x, 1.0f), std::max(rest.y, 24.0f)));
            if (ImGui::BeginPopupContextWindow("##grid_menu",
                                               ImGuiPopupFlags_MouseButtonRight | ImGuiPopupFlags_NoOpenOverItems))
            {
                new_menu_items(ctx);
                ImGui::EndPopup();
            }

            io = ImGui::EndMultiSelect();
            const bool changed = multi_select::apply(io, g.selection, count, g.focused, rel_at);
            multi_select::keep(g.anchor, g.selection, count, rel_at);
            // the clicked or keyboard-moved tile
            if (changed && g.focused >= 0 && g.selection.primary() == rel_at(g.focused))
            {
                inspect(ctx, g.selection.primary());
            }

            if (g.root == root_e::GAME && g.search[0] == '\0') { grid_drop_target(ctx); }
            zoom_tiles(start, step, columns, avail);
        }

        // the folders an action wrote into, listed again before the browser relists
        void sync_folders(const editor_context_t& ctx, const action_t& action, const std::vector<std::string>& rels)
        {
            const fs::path root = root_dir(ctx, g.root);
            std::vector<fs::path> dirs = {root / g.dir};
            const auto parent = [&](const std::string& rel) { dirs.push_back((root / rel).parent_path()); };
            parent(action.rel);
            for (const std::string& rel : action.rels) { parent(rel); }
            for (const std::string& rel : rels) { parent(rel); }
            if (action.kind == action_kind_e::MOVE || action.kind == action_kind_e::MAKE_PREFAB)
            {
                dirs.push_back(root / action.rel);
            }
            file_tree::sync(dirs);
        }

        void run_action(world_t& world, editor_context_t& ctx)
        {
            const action_t action = std::move(g.action);
            g.action = {};
            if (action.kind == action_kind_e::NONE || ctx.mode != editor_mode_e::EDIT) { return; }
            // a remove clears it
            const std::vector<std::string> touched(g.selection.keys().begin(), g.selection.keys().end());

            // a model's parts are no files: no rename, duplicate, delete or move
            const auto is_part = [](const std::string& rel)
            { return assets::split_sub_asset(vfs_of(g.root, rel)).has_value(); };
            if (action.kind != action_kind_e::EXTRACT)
            {
                g.selection.remove_if(is_part);
                if (!action.rel.empty() && is_part(action.rel) && action.kind != action_kind_e::MOVE) { return; }
            }

            std::string made;
            switch (action.kind)
            {
            case action_kind_e::NONE: return;
            case action_kind_e::NEW_FOLDER: made = asset_files::create_folder(world, g.dir); break;
            case action_kind_e::NEW_ASSET:
                if (const asset_editors::asset_editor_t* editor = asset_editors::of(action.type_id))
                {
                    made = editor->create(world, g.dir);
                }
                break;
            case action_kind_e::NEW_DATA: made = data_edit::create(world, g.dir, action.data_type); break;
            case action_kind_e::RENAME:
                if (action.rels.empty()) { start_rename(action.rel); }
                else
                {
                    asset_files::rename(world, action.rel, action.rels.front());
                }
                break;
            case action_kind_e::DUPLICATE:
            {
                const std::vector<std::string> copies = asset_files::duplicate(world, g.selection.keys());
                if (!copies.empty()) { g.selection.assign(copies); }
                break;
            }
            case action_kind_e::REMOVE:
                if (prefab_stage::is_open())
                {
                    // the open prefab or a folder holding it
                    const std::string open = assets::path_of(prefab_stage::prefab().handle);
                    const bool inside = std::any_of(g.selection.keys().begin(), g.selection.keys().end(),
                                                    [&](const std::string& rel)
                                                    {
                                                        const std::string vfs = vfs_of(g.root, rel);
                                                        return open == vfs || open.starts_with(vfs + "/");
                                                    });
                    if (inside) { prefab_stage::close(world, ctx); }
                }
                {
                    // the keyboard moves on to the next tile, as file managers do
                    const std::string next = after_removal();
                    if (asset_files::remove(world, g.selection.keys()))
                    {
                        g.selection.clear();
                        if (!next.empty())
                        {
                            g.selection.set(next);
                            g.focus = next;
                        }
                    }
                    break;
                }
            case action_kind_e::MOVE:
            {
                std::vector<std::string> rels = action.rels;
                std::erase_if(rels, is_part);
                asset_files::move(world, rels, action.rel);
                break;
            }
            case action_kind_e::EXTRACT:
            {
                const std::string vfs = vfs_of(g.root, action.rel);
                const asset_editors::asset_editor_t* editor = asset_editors::of_path(vfs);
                if (editor && editor->extract) { editor->extract(world, vfs); }
                break;
            }
            case action_kind_e::MAKE_PREFAB:
            {
                const ecs::entity_t entity = guid_system::find(world.registry, action.entity);
                if (entity != ecs::NULL_ENTITY)
                {
                    const std::string made_prefab = prefab_edit::create(world, entity, action.rel);
                    sync_folders(ctx, action, touched);
                    relist(ctx);
                    if (!made_prefab.empty()) { g.selection.set(made_prefab); }
                }
                return;
            }
            }

            std::vector<std::string> written = touched;
            written.insert(written.end(), g.selection.keys().begin(), g.selection.keys().end());
            if (!made.empty()) { written.push_back(made); }
            sync_folders(ctx, action, written);
            relist(ctx);

            if (!made.empty() && find_item(made))
            {
                g.selection.set(made);
                start_rename(made);
            }
        }

        // a command at the frame's start: right away, on the request's asset, else the selection
        void run_on(world_t& world, editor_context_t& ctx, const commands::request_t& request, action_kind_e kind)
        {
            if (!request.path.empty()) { g.selection.set(request.path); }
            if (g.selection.empty()) { return; }

            g.action = {kind, kind == action_kind_e::RENAME ? g.selection.primary() : std::string()};
            run_action(world, ctx);
        }
    } // namespace

    std::vector<std::string> payload_paths(const ImGuiPayload* payload)
    {
        std::vector<std::string> paths;
        if (!payload || !payload->IsDataType(ASSET_PAYLOAD)) { return paths; }

        const char* data = static_cast<const char*>(payload->Data);
        const char* end = data + payload->DataSize;
        while (data < end)
        {
            const size_t length = strnlen(data, static_cast<size_t>(end - data));
            if (length > 0) { paths.emplace_back(data, length); }
            data += length + 1;
        }
        return paths;
    }

    void init_asset_browser(editor_context_t&)
    {
        using commands::command_e;
        using commands::request_t;
        constexpr commands::scope_e ASSETS = commands::scope_e::ASSETS;

        commands::set(command_e::RENAME_ASSET,
                      {.id = "rename_asset",
                       .label = "Rename",
                       .keys = {ImGuiKey_F2},
                       .scope = ASSETS,
                       .enabled = &can_edit_assets,
                       .run = [](world_t& world, editor_context_t& ctx, const request_t& request)
                       { run_on(world, ctx, request, action_kind_e::RENAME); }});
        commands::set(command_e::DUPLICATE_ASSETS,
                      {.id = "duplicate_assets",
                       .label = "Duplicate",
                       .keys = {ImGuiMod_Ctrl | ImGuiKey_D},
                       .scope = ASSETS,
                       .enabled = &can_edit_assets,
                       .run = [](world_t& world, editor_context_t& ctx, const request_t& request)
                       { run_on(world, ctx, request, action_kind_e::DUPLICATE); }});
        commands::set(command_e::DELETE_ASSETS,
                      {.id = "delete_assets",
                       .label = "Delete",
                       .keys = {ImGuiKey_Delete},
                       .scope = ASSETS,
                       .enabled = &can_edit_assets,
                       .run = [](world_t& world, editor_context_t& ctx, const request_t& request)
                       { run_on(world, ctx, request, action_kind_e::REMOVE); }});
        commands::set(command_e::OPEN_ASSET,
                      {
                          .id = "open_asset",
                          .label = "Open",
                          .keys = {ImGuiKey_Enter, ImGuiKey_KeypadEnter},
                          .scope = ASSETS,
                          .enabled = [](const editor_context_t&) { return !g.selection.empty() && g.renaming.empty(); },
                          .run =
                              [](world_t& world, editor_context_t& ctx, const request_t& request)
                          {
                              const item_t* item =
                                  find_item(request.path.empty() ? g.selection.primary() : request.path);
                              if (item) { open_item(world, ctx, *item); }
                                   }
        });
        commands::set(command_e::PARENT_FOLDER,
                      {
                          .id = "parent_folder",
                          .label = "Parent Folder",
                          .keys = {ImGuiKey_Backspace, ImGuiMod_Alt | ImGuiKey_UpArrow},
                          .scope = ASSETS,
                          .enabled = [](const editor_context_t&) { return !g.dir.empty() && g.renaming.empty(); },
                          .run = [](world_t&, editor_context_t&, const request_t&) { go_up(); }
        });

        events::on(events::event_e::PROJECT_OPENED,
                   [](world_t&, editor_context_t&)
                   {
                       const f32 tile = g.tile;
                       g = {};
                       g.tile = tile;
                   });
    }

    void draw_asset_browser(world_t& world, editor_context_t& ctx)
    {
        if (ImGui::Begin("Assets"))
        {
            const std::shared_ptr<const file_tree::tree_t> tree = file_tree::tree();
            if (g.stale || (tree ? tree->generation : 0) != g.listed_generation) { relist(ctx); }

            ImGui::BeginDisabled(!editable(ctx));
            if (ImGui::Button("+ New")) { ImGui::OpenPopup("##new_asset"); }
            ImGui::EndDisabled();
            if (ImGui::BeginPopup("##new_asset"))
            {
                new_menu_items(ctx);
                ImGui::EndPopup();
            }

            ImGui::SameLine();
            draw_breadcrumbs(ctx);

            constexpr f32 right = 260.0f;
            ImGui::SameLine();
            const f32 room = ImGui::GetContentRegionAvail().x;
            if (room > right) { ImGui::SetCursorPosX(ImGui::GetCursorPosX() + room - right); }
            ImGui::SetNextItemWidth(150.0f);
            if (ImGui::InputTextWithHint("##search", "search", g.search, sizeof(g.search))) { g.stale = true; }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(-FLT_MIN);
            ImGui::SliderFloat("##tile", &g.tile, TILE_MIN, TILE_MAX, "%.0f px");
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) { ImGui::SetTooltip("Tile size (Ctrl + wheel)"); }

            ImGui::BeginChild("##folders", ImVec2(180.0f, 0.0f), ImGuiChildFlags_ResizeX | ImGuiChildFlags_Borders);
            draw_folder(ctx, root_e::GAME, g.game_tree);
            if (!g.engine_tree.name.empty()) { draw_folder(ctx, root_e::ENGINE, g.engine_tree); }
            ImGui::EndChild();

            if (g.stale) { relist(ctx); }

            // the multi-select's scope (box selection, a click on nothing) is this child
            ImGui::SameLine();
            ImGui::BeginChild("##grid", ImVec2(0.0f, 0.0f));
            draw_grid(world, ctx);
            const bool grid_focused = ImGui::IsWindowFocused();
            ImGui::EndChild();

            // the browser's keys act on the grid's selection: not while the folders have the keyboard
            if (grid_focused || ImGui::IsWindowFocused()) { commands::set_focus(commands::scope_e::ASSETS); }
        }

        ImGui::End();
    }

    void update_asset_browser(world_t& world, editor_context_t& ctx) { run_action(world, ctx); }
} // namespace tau::editor::panels
