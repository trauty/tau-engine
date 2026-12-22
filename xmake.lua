set_project("tau-engine")
set_version("0.1.0")

includes("xmake/rules/*.lua")
includes("xmake/release.lua")
includes("xmake/toolchain.lua")
add_moduledirs("xmake/modules")

set_languages("cxx20")
add_rules("mode.debug", "mode.release", "mode.releasedbg")

add_rules("plugin.compile_commands.autoupdate", {outputdir = "$(projectdir)"})

option("profiling")
    set_default(false)
    set_showmenu(true)
    set_description("Enable Tracy Profiling")
    add_defines("TAU_ENABLE_PROFILING")
    add_defines("TRACY_ENABLE")
option_end()

option("shader_debug_info")
    set_default(false)
    set_showmenu(true)
    set_description("Keep debug info in cooked shaders (a Debug build always does)")
option_end()

local function tau_warnings()
    set_warnings("allextra")
    add_cxxflags("-Wno-missing-field-initializers", "-Wshadow", "-Wimplicit-fallthrough", "-Wshorten-64-to-32",
                 "-Wrange-loop-bind-reference", "-Wextra-semi", {tools = {"clang", "clang_cl"}})
end

local function vendor_platdir()
    return is_plat("windows") and "windows" or "linux"
end

target("tau-interface")
    set_kind("headeronly")

    add_sysincludedirs("include", {public = true})
    add_includedirs("src", {public = true})

    add_defines("VK_NO_PROTOTYPES", {public = true})
    -- windows.h's min / max macros break reflection's .min()
    if is_plat("windows") then
        add_defines("NOMINMAX", {public = true})
    end
target_end()

for _, variant in ipairs({"shared", "static"}) do
local is_static = (variant == "static")

target(is_static and "tau-engine-static" or "tau-engine")
    set_kind(is_static and "static" or "shared")

    if is_static then
        set_default(false)
        -- built with lto, its archive holds bitcode: a standalone game links with lto too (game.lua)
        if is_mode("release") then
            set_policy("build.optimization.lto", true)
        end
        add_defines("TAU_STATIC_LINK", {public = true})
    else
        if is_plat("linux") then
            add_shflags("-Wl,-Bsymbolic")
            add_rpathdirs("$ORIGIN")
        end
    end

    add_rules("tau.common", "tau.engine_stamp")
    tau_warnings()
    if not is_static then
        add_rules("tau.reexports")
    end
    add_options("profiling", {public = true})
    add_defines("TAU_ENGINE_EXPORT")
    add_deps("tau-interface")

    add_sysincludedirs("lib/JoltPhysics")
    add_sysincludedirs("lib/tinybvh")
    add_sysincludedirs("lib/dr_libs", "lib/stb")
    add_defines("JPH_OBJECT_LAYER_BITS=16", "JPH_PROFILE_ENABLED", "JPH_DEBUG_RENDERER", "JPH_OBJECT_STREAM")
    if not is_mode("debug") then
        add_defines("JPH_NO_DEBUG")
    end
    add_undefines("JPH_FLOATING_POINT_EXCEPTIONS_ENABLED")

    if has_config("profiling") then
        add_sysincludedirs("lib/tracy", {public = true})
        add_files("lib/tracy/TracyClient.cpp", {warnings = "none"})
    end

    if not is_plat("windows") then
        add_syslinks("dl")
    end

    -- only TAU_ENGINE_API leaves the library, as on windows, so a missing export fails on linux too
    if not is_static and is_plat("linux") then
        add_files("src/tau/**.cpp", {cxflags = {"-fvisibility=hidden", "-fvisibility-inlines-hidden"}})
    else
        add_files("src/tau/**.cpp")
    end
    add_files("lib/vma/vk_mem_alloc.cpp", {warnings = "none"})
    add_files("lib/volk/volk.c", {warnings = "none"})
    add_files("lib/fmt/format.cc", "lib/fmt/os.cc", {warnings = "none"})
    -- mp3 and ogg music, decoded from memory
    add_files("lib/dr_libs/dr_mp3.c", {warnings = "none", defines = {"DR_MP3_NO_STDIO", "DR_MP3_FLOAT_OUTPUT"}})
    add_files("lib/stb/stb_vorbis.c",
              {warnings = "none", defines = {"STB_VORBIS_NO_STDIO", "STB_VORBIS_NO_PUSHDATA_API"}})
    add_files("lib/JoltPhysics/Jolt/**.cpp", {warnings = "none"})

    add_linkdirs(path.join("lib", "ktx", vendor_platdir()), {public = true})
    add_links("ktx", {public = true})
    add_linkdirs(path.join("lib", "SDL3", vendor_platdir()))
    if not is_static then
        add_links("SDL3")
    end
    if is_plat("linux") then
        add_syslinks("pthread", "m", {public = true})
    elseif is_plat("windows") then
        add_defines("KHRONOS_STATIC", {public = true})
        add_syslinks("user32", "gdi32", "winmm", "imm32", "ole32", "oleaut32",
                     "version", "uuid", "advapi32", "setupapi", "shell32",
                     "cfgmgr32", "kernel32", "dwmapi", {public = true})
    end

    add_sysincludedirs("include", {public = true})
    add_sysincludedirs("include/imgui", {public = true})
    add_includedirs("src", {public = true})

    -- games build with the engine's toolchain (tau.common): C++ objects cross the library boundary
    after_build(function (target)
        import("core.project.config")
        import("tau_toolchain")
        local file = path.join(target:targetdir(), "toolchain.txt")
        local name = config.get("toolchain") or ""
        if not os.isfile(file) or io.readfile(file) ~= name then
            io.writefile(file, name)
        end
        -- the release is this folder: a PC without the VC++ redistributable runs it too
        if target:is_plat("windows") then
            tau_toolchain.copy_runtime(target:targetdir())
        end
    end)
target_end()
end

target("tau-runtime")
    set_kind("binary")
    add_rules("tau.common")
    tau_warnings()
    add_deps("tau-engine", "tau-assets")

    if is_plat("windows") then
        if is_mode("release") then
            add_ldflags("/subsystem:windows", "/entry:mainCRTStartup", {force = true})
        end
    elseif is_plat("linux") then
        add_ldflags("-rdynamic", {force = true})
    end

    add_files("src/tau-runtime/main.cpp")

target_end()

-- measurement runs over a project: fixed render size, frame count, HDR dump, GPU pass and CPU stage timings, shader
-- statistics (a dev tool, never shipped)
target("tau-runner")
    set_kind("binary")
    add_rules("tau.common")
    tau_warnings()
    add_deps("tau-engine", "tau-assets")

    if is_plat("linux") then
        add_ldflags("-rdynamic", {force = true})
    end

    add_files("src/tau-runner/*.cpp")

target_end()

-- the LTC table (src/tau/render/ltc_data.h) fitted to tau_brdf.slang's GGX; only after changing that BRDF:
-- xmake build tau-ltc-fit && xmake run tau-ltc-fit
target("tau-ltc-fit")
    set_kind("binary")
    set_default(false)
    -- baseline x86-64: the same table on every machine
    add_rules("tau.common", {march = false})
    tau_warnings()
    add_deps("tau-interface")
    add_files("src/tau-ltc-fit/*.cpp")
    set_rundir("$(projectdir)")
target_end()

target("tau-cooker")
    set_kind("binary")
    -- baseline x86-64 for the cooker's own code: under -march=x86-64-v3 float math contracts into fma and cooked
    -- meshes round differently, so cooked bytes would follow the engine's -march
    add_rules("tau.common", {march = false})
    tau_warnings()
    add_deps("tau-engine")

    add_files("src/tau-cooker/**.cpp")
    if is_mode("debug") or has_config("shader_debug_info") then
        add_defines("TAU_SHADER_DEBUG_INFO")
    end

    add_files("lib/cgltf/cgltf.cpp", {warnings = "none"})
    add_files("lib/dr_libs/dr_wav.c", {warnings = "none", defines = "DR_WAV_NO_STDIO"})
    add_sysincludedirs("lib/dr_libs", "lib/stb")
    -- MSDFGEN_PUBLIC: its symbols' attribute, none
    add_defines("MSDFGEN_PUBLIC=", "MSDFGEN_USE_CPP11")
    add_files("lib/msdfgen/core/*.cpp", {warnings = "none"})
    add_sysincludedirs("lib/msdfgen")
    add_files("lib/stb/*.cpp", {warnings = "none"})
    add_files("lib/meshoptimizer/*.cpp", {warnings = "none"})

    add_sysincludedirs("include/slang")

    local slang_libdir = path.join(os.scriptdir(), "lib", "slang", vendor_platdir())
    add_linkdirs(slang_libdir)
    if is_plat("windows") then
        add_links("slang-compiler")
    else
        local so = os.files(path.join(slang_libdir, "libslang-compiler.so*"))[1]
        if so then add_links(":" .. path.filename(so)) end
    end

    -- Slang's runtime is two libraries: the compiler, and slang-glslang, which the compiler
    -- loads from beside itself to validate and optimise the SPIR-V it emits. Without it Slang
    -- still compiles but silently skips both -- or picks up whichever copy is on PATH, such as
    -- the Vulkan SDK's, of some other Slang version. The cooker refuses to run without it.
    local slang_runtime = path.join(slang_libdir, is_plat("windows") and "*.dll" or "libslang-*.so*")

    -- only a changed library: a cooker running meanwhile has it mapped, rewriting it in place kills that cook
    after_build(function (target)
        for _, from in ipairs(os.files(slang_runtime)) do
            local to = path.join(target:targetdir(), path.filename(from))
            if not os.isfile(to) or os.mtime(from) > os.mtime(to) or os.filesize(from) ~= os.filesize(to) then
                os.cp(from, to)
            end
        end
    end)
target_end()

-- fills toolchain/<platform>/ from xmake/toolchain.json: xmake, LLVM, Microsoft's C++ library and SDK
target("tau-toolchain")
    set_kind("binary")
    add_rules("tau.common", {march = false})
    tau_warnings()
    add_deps("tau-interface")
    add_files("src/tau-toolchain/*.cpp")

    add_files("lib/stb/stb_image.cpp", {warnings = "none"})
    add_files("lib/zstd/common/*.c", "lib/zstd/decompress/*.c", {warnings = "none"})
    add_files("lib/xz-embedded/*.c", {warnings = "none"})
    add_includedirs("lib/zstd", "lib/xz-embedded")
    add_defines("ZSTD_DISABLE_ASM", "XZ_USE_CRC64", "XZ_USE_SHA256", "XZ_DEC_CONCATENATED", "XZ_DEC_X86")
    if is_plat("windows") then
        add_syslinks("winhttp")
        add_defines("_CRT_SECURE_NO_WARNINGS")
    end
target_end()

target("tau-assets")
    set_kind("phony")
    add_rules("tau.assets")
    add_deps("tau-cooker", {inherit = false})
target_end()

target("tau-editor")
    set_kind("binary")
    add_rules("tau.common")
    tau_warnings()
    add_deps("tau-engine", "tau-assets")

    add_files("lib/volk/volk.c", {warnings = "none"})

    if is_plat("windows") and is_mode("release") then
        add_ldflags("/subsystem:windows", "/entry:mainCRTStartup", {force = true})
    end

    add_files("src/tau-editor/**.cpp")

    if is_mode("debug") then
        add_defines("TAU_EDITOR_MODE=\"debug\"")
    elseif is_mode("releasedbg") then
        add_defines("TAU_EDITOR_MODE=\"releasedbg\"")
    else
        add_defines("TAU_EDITOR_MODE=\"release\"")
    end
    
    add_files("lib/imgui/**.cpp", {warnings = "none"})
    -- thumbnails: PNG files; the logo resampled
    add_files("lib/stb/stb_image.cpp", "lib/stb/stb_image_write.cpp", "lib/stb/stb_image_resize2.cpp",
              {warnings = "none"})

    -- the exe's icon and version block, its numbers from VERSION (read at load: no io in the description scope)
    if is_plat("windows") then
        on_load(function (target)
            local version = io.readfile(path.join(os.scriptdir(), "VERSION")):trim()
            local major, minor, patch = version:match("^(%d+)%.(%d+)%.(%d+)")
            target:add("files", path.join(os.scriptdir(), "src", "tau-editor", "resources", "tau-editor.rc"),
                       {defines = "TAU_VERSION_NUMBERS=" .. major .. "," .. minor .. "," .. patch .. ",0"})
        end)
    end
target_end()
