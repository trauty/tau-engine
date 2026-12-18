local engine_dir = path.absolute(path.join(os.scriptdir(), "..", ".."))

local engine_version_checked = false

rule("tau.common")
add_deps("mode.debug", "mode.release", "mode.releasedbg")

on_load(function(target)
    local extra = target:extraconf("rules", "tau.common") or {}

    import("core.project.config")

    if not engine_version_checked then
        engine_version_checked = true

        import("tau_project")

        local version_file = path.join(engine_dir, "VERSION")

        -- the same rule the editor applies on open: a project builds only with the engine version it is made for
        local proj = tau_project.load(os.projectdir())
        if proj and proj.engine_version and os.isfile(version_file) then
            local engine_version = io.readfile(version_file):trim()
            local engine_mm = engine_version:match("^(%d+%.%d+)") or engine_version
            if engine_mm ~= proj.engine_version then
                raise("This project is made for tau " .. proj.engine_version .. ", but it is configured with tau " ..
                    engine_version .. " (" .. engine_dir .. ").\n" ..
                    "Open it in a tau " .. proj.engine_version .. " editor, or open it in this engine's editor to update it.")
            end
        end
    end

    target:set("languages", "cxx20")

    local user_toolchain = config.get("toolchain")

    -- a game builds with the toolchain its engine was built with (the engine's toolchain.txt)
    if not user_toolchain and os.projectdir() ~= engine_dir then
        import("tau_engine")
        local recorded = path.join(tau_engine.builddir(engine_dir), "toolchain.txt")
        if os.isfile(recorded) and io.readfile(recorded):trim() == "tau" then
            user_toolchain = "tau"
            target:set("toolchains", "tau")
        end
    end

    if target:is_plat("linux") then
        if not user_toolchain then target:set("toolchains", "clang") end
        target:add("cxflags", "-fno-rtti", { force = true })
    elseif target:is_plat("windows") then
        if not user_toolchain then target:set("toolchains", "clang-cl") end

        if (user_toolchain or "clang-cl") == "clang-cl" then
            target:set("toolset.ld", "lld-link")
            target:set("toolset.sh", "lld-link")
            target:set("toolset.ar", "llvm-ar")
        end

        target:add("cxflags", "/GR-", { force = true })
        -- no identical code folding: distinct functions keep distinct addresses (systems are told apart by theirs)
        target:add("ldflags", "/OPT:NOICF", { force = true })
        target:add("shflags", "/OPT:NOICF", { force = true })
        target:set("runtimes", "MD")
        -- msvc stl refuses aligned_storage over alignas(32) (mat4) in std::stable_sort
        target:add("defines", "_ENABLE_EXTENDED_ALIGNED_STORAGE")
    end

    if extra.march ~= false and is_arch("x86_64", "x64") then
        target:add("cxflags", "-march=x86-64-v3")
    end

    if is_mode("debug") then
        target:set("policy", "build.sanitizer.address", true)

        if target:is_plat("windows") then
            target:add("defines", "_DISABLE_STL_ANNOTATION", { public = true })
        end
    end

    if target:is_plat("linux") and target:kind() == "binary" then
        target:add("rpathdirs", "@loader_path")
    end
end)

after_build(function(target)
    import("lib.detect.find_tool")

    if not (target:is_plat("windows") and target:kind() == "binary" and is_mode("debug")) then
        return
    end

    local dll_name = "clang_rt.asan_dynamic-x86_64.dll"
    local clang = find_tool("clang-cl")
    if not (clang and clang.program) then
        return
    end

    local llvm_root = path.directory(path.directory(clang.program))
    local files = os.files(path.join(llvm_root, "lib", "clang", "*", "lib", "windows", dll_name))
    if files and #files > 0 then
        os.trycp(files[1], target:targetdir())
    else
        print("Could not find " .. dll_name)
    end
end)
rule_end()
