#include "tau-editor/logo.h"

#include "imgui_internal.h"
#include "stb/stb_image.h"
#include "stb/stb_image_resize2.h"
#include "tau-editor/project_manager.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/window.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace tau::editor::logo
{
    namespace
    {
        struct master_t
        {
            i32 width = 0;
            i32 height = 0;
            std::vector<u8> rgba;
        };
        master_t g_master;

        struct sized_t
        {
            i32 pixels = 0;
            ImTextureData* texture = nullptr;
            i32 last_frame = 0;
        };
        std::vector<sized_t> g_sizes;

        // frames a size may go undrawn before it goes
        constexpr i32 UNUSED_FRAMES = 120;

        std::vector<u8> resample(i32 pixels)
        {
            std::vector<u8> out(static_cast<size_t>(pixels) * static_cast<size_t>(pixels) * 4);
            // filtered in linear light, weighted by alpha
            stbir_resize_uint8_srgb(g_master.rgba.data(), g_master.width, g_master.height, 0, out.data(), pixels,
                                    pixels, 0, STBIR_RGBA);
            return out;
        }

        bool live(const ImTextureData* texture)
        { return texture->Status == ImTextureStatus_OK || texture->Status == ImTextureStatus_WantCreate; }

        ImTextureData* texture(i32 pixels)
        {
            const i32 frame = ImGui::GetFrameCount();
            for (sized_t& sized : g_sizes)
            {
                if (sized.pixels == pixels && live(sized.texture))
                {
                    sized.last_frame = frame;
                    return sized.texture;
                }
            }

            const std::vector<u8> rgba = resample(pixels);
            ImTextureData* texture = IM_NEW(ImTextureData)();
            texture->Create(ImTextureFormat_RGBA32, pixels, pixels);
            std::memcpy(texture->GetPixels(), rgba.data(), rgba.size());
            ImGui::RegisterUserTexture(texture);
            g_sizes.push_back({pixels, texture, frame});
            return texture;
        }

        void release(ImTextureData* texture)
        {
            ImGui::UnregisterUserTexture(texture);
            IM_DELETE(texture);
        }

        // Windows takes the exe's icon resource, all its sizes (tau-editor.rc)
        void set_window_icon()
        {
#if !TAU_PLATFORM_WIN
            const std::vector<u8> base = resample(128);
            const std::vector<u8> twice = resample(256);
            const window::icon_image_t images[] = {
                {128, 128, base },
                {256, 256, twice},
            };
            window::set_icon(images);
#endif
        }
    } // namespace

    void init()
    {
        const std::filesystem::path file =
            project_manager::engine_layout().root / "src" / "tau-editor" / "resources" / "logo" / "tau.png";
        const std::optional<std::string> png = os::read_file(file);
        int width = 0, height = 0, channels = 0;
        u8* pixels = png ? stbi_load_from_memory(reinterpret_cast<const u8*>(png->data()),
                                                 static_cast<int>(png->size()), &width, &height, &channels, 4)
                         : nullptr;
        if (!pixels)
        {
            TAU_LOG_WARN("EDITOR", "No logo: {} could not be read", file.generic_string());
            return;
        }

        g_master.width = width;
        g_master.height = height;
        g_master.rgba.assign(pixels, pixels + static_cast<size_t>(width) * static_cast<size_t>(height) * 4);
        stbi_image_free(pixels);

        set_window_icon();
    }

    void update()
    {
        const i32 frame = ImGui::GetFrameCount();
        for (size_t i = 0; i < g_sizes.size();)
        {
            ImTextureData* texture = g_sizes[i].texture;
            // the backend freed it with the last frame's textures
            if (texture->Status == ImTextureStatus_Destroyed)
            {
                release(texture);
                g_sizes.erase(g_sizes.begin() + static_cast<std::ptrdiff_t>(i));
                continue;
            }
            if (texture->Status == ImTextureStatus_OK && frame - g_sizes[i].last_frame > UNUSED_FRAMES)
            {
                // without pixels it stays destroyed
                texture->DestroyPixels();
                texture->SetStatus(ImTextureStatus_WantDestroy);
            }
            i++;
        }
    }

    void shutdown()
    {
        for (const sized_t& sized : g_sizes) { release(sized.texture); }
        g_sizes.clear();
        g_master = {};
    }

    void draw(ImDrawList* draw, ImVec2 min, f32 size)
    {
        if (g_master.rgba.empty() || size < 1.0f) { return; }

        // window coordinates to pixels (Wayland's scale)
        const f32 scale = std::max(ImGui::GetIO().DisplayFramebufferScale.x, 1.0f);
        const i32 pixels = std::max(1, static_cast<i32>(std::lround(size * scale)));
        const ImVec2 at = {std::round(min.x * scale) / scale, std::round(min.y * scale) / scale};
        const f32 side = static_cast<f32>(pixels) / scale;
        draw->AddImage(texture(pixels)->GetTexRef(), at, {at.x + side, at.y + side});
    }

    void image(f32 size)
    {
        const ImVec2 at = ImGui::GetCursorScreenPos();
        ImGui::Dummy({size, size});
        draw(ImGui::GetWindowDrawList(), at, size);
    }
} // namespace tau::editor::logo
