#pragma once

#include "tau/defines.h"

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

// folders kept as a tree by a thread of their own: OS change events (inotify, ReadDirectoryChangesW) name the folders
// to list again; a walk stands in at the start, after a lost event queue and where a folder gives no events. The tree
// goes out as an immutable snapshot, the files that moved as a queue
namespace tau::editor::file_tree
{
    struct entry_t
    {
        // inside its root, generic
        std::string rel;
        bool is_dir = false;
    };

    struct root_t
    {
        std::filesystem::path dir;
        // by rel: a folder's subtree is one run after it
        std::vector<entry_t> entries;
    };

    struct tree_t
    {
        // in start's order
        std::vector<root_t> roots;
        // new when an entry comes or goes, never repeated (a restart goes on counting)
        u64 generation = 0;
    };

    // walks the roots on the caller (the first tree is there on return, its files count as unchanged), then watches
    void start(std::span<const std::filesystem::path> roots);
    void stop();

    // null when not started
    std::shared_ptr<const tree_t> tree();

    // since the last call: files whose size or write time moved, gone files by their exact names
    void take_changes(std::vector<std::filesystem::path>& changed, std::vector<std::filesystem::path>& gone);

    // the caller's own writes are in the tree and the queue on return: the folders listed again, every event so far
    // taken; blocks the caller
    void sync(std::span<const std::filesystem::path> dirs);

    // the direct children of a folder of entries ("" the root), in name order
    template <typename F>
    void for_children(std::span<const entry_t> entries, const std::string& rel, F&& fn);
} // namespace tau::editor::file_tree

#include <algorithm>

namespace tau::editor::file_tree
{
    template <typename F>
    void for_children(std::span<const entry_t> entries, const std::string& rel, F&& fn)
    {
        const std::string prefix = rel.empty() ? std::string() : rel + "/";
        const auto by_rel = [](const entry_t& e, const std::string& key) { return e.rel < key; };
        auto it = std::lower_bound(entries.begin(), entries.end(), prefix, by_rel);
        while (it != entries.end() && it->rel.starts_with(prefix))
        {
            const size_t slash = it->rel.find('/', prefix.size());
            if (slash == std::string::npos)
            {
                fn(*it);
                ++it;
                continue;
            }
            // below a child: past its subtree ('0' follows '/')
            it = std::lower_bound(it, entries.end(), it->rel.substr(0, slash) + "0", by_rel);
        }
    }
} // namespace tau::editor::file_tree
