#pragma once

namespace tau { struct editor_context_t; } // namespace tau

// an audio mixer's inspector: its buses as a tree, each with its volume on its row
namespace tau::editor::mixer_edit { void init(editor_context_t& ctx); } // namespace tau::editor::mixer_edit
