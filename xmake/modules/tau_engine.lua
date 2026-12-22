import("core.project.config")

function exe(name)
    if config.get("plat") == "windows" or (not config.get("plat") and os.host() == "windows") then
        return name .. ".exe"
    end
    return name
end

function builddir(engine_dir)
    local plat = config.get("plat") or os.host()
    local arch = config.get("arch") or os.arch()
    local mode = config.get("mode") or "debug"
    return path.join(engine_dir, "build", plat, arch, mode)
end

function resolve(engine_dir)
    if not engine_dir or engine_dir == "" or not os.isdir(engine_dir) then
        raise("No tau-engine found at '" .. tostring(engine_dir) .. "'.")
    end

    local info = { dir = engine_dir }

    info.builddir = builddir(engine_dir)
    info.includedirs = {
        path.join(engine_dir, "include"),
        path.join(engine_dir, "include", "imgui"),
        path.join(engine_dir, "src"),
    }
    info.header_root = path.join(engine_dir, "src")
    info.engine_assets = path.join(engine_dir, "assets")
    -- shaders #include "tau/rhi/shader_shared.h", the same path C++ uses
    info.shader_include = path.join(engine_dir, "src")
    info.engine_cooked = path.join(info.builddir, "assets", "engine")
    info.version_file = path.join(engine_dir, "VERSION")

    info.cooker = path.join(info.builddir, exe("tau-cooker"))
    info.runtime_main = path.join(engine_dir, "src", "tau-runtime", "main.cpp")
    info.volk_source = path.join(engine_dir, "lib", "volk", "volk.c")

    return info
end

function link_name(static)
    return static and "tau-engine-static" or "tau-engine"
end

function library_file(info, target, static)
    local name = link_name(static)
    if target:is_plat("windows") then
        return path.join(info.builddir, name .. ".lib")
    elseif static then
        return path.join(info.builddir, "lib" .. name .. ".a")
    end
    return path.join(info.builddir, "lib" .. name .. ".so")
end

local function build_first_error(info, problem, wanted)
    local mode = config.get("mode") or "debug"
    local how = "build it in the engine folder:\n" ..
        "  cd " .. path.normalize(info.dir) .. "\n" ..
        "  xmake f -m " .. mode .. "\n" ..
        "  xmake"
    if wanted == "static" then
        how = how .. "\n  xmake build tau-engine-static\n\n" ..
            "the static engine is not part of a plain 'xmake', and it has to be built in\n" ..
            "the same mode (" .. mode .. ") as this game"
    end
    raise("tau-engine: " .. problem .. "\n" .. how)
end

function missing_artifact_error(info, what, wanted)
    build_first_error(info, "missing " .. what, wanted)
end

-- a plain 'xmake' leaves the static engine as it is: a game would ship an old one, or not link
function check_static_engine(info, libfile)
    import("tau_stamp")
    local built_from = libfile .. ".sources"
    if not os.isfile(built_from) or io.readfile(built_from) ~= tau_stamp.sources(info.header_root) then
        build_first_error(info, path.filename(libfile) .. " is out of date: the engine's sources have changed", "static")
    end
end

function apply_links(target, info, static)
    target:add("linkdirs", info.builddir)
    target:add("links", link_name(static))

    if target:is_plat("linux") then
        target:add("rpathdirs", info.builddir, "$ORIGIN")
    end

    if not static then
        return
    end

    target:add("linkdirs", path.join(info.dir, "lib", "ktx", vendor_platdir(target)))
    target:add("links", "ktx")
    target:add("linkdirs", path.join(info.dir, "lib", "SDL3", vendor_platdir(target)))
    target:add("links", "SDL3")

    if target:is_plat("linux") then
        target:add("syslinks", "pthread", "m", "dl")
    elseif target:is_plat("windows") then
        -- the engine target's windows syslinks (xmake.lua)
        target:add("syslinks", "user32", "gdi32", "winmm", "imm32", "ole32", "oleaut32",
            "version", "uuid", "advapi32", "setupapi", "shell32",
            "cfgmgr32", "kernel32", "dwmapi")
    end
end

function vendor_platdir(target)
    return target:is_plat("windows") and "windows" or "linux"
end
