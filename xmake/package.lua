-- `tau package` in a game project: the standalone game (binary + cooked assets) into dist/<project>/
-- a script for `xmake lua`, not a task: xmake reads a project's tasks before it knows its tau_engine_dir
function main()
    import("core.project.config")
    local tau_project = import("tau_project", {rootdir = path.join(os.scriptdir(), "modules")})
    local tau_toolchain = import("tau_toolchain", {rootdir = path.join(os.scriptdir(), "modules")})
    local tau_licenses = import("tau_licenses", {rootdir = path.join(os.scriptdir(), "modules")})

    config.load()

    local plat = config.get("plat") or os.host()
    local arch = config.get("arch") or os.arch()
    local mode = config.get("mode") or "release"

    if not config.get("standalone") then
        raise("tau package needs a standalone build.\n" ..
            "run:  tau build -m " .. mode .. " --standalone=y")
    end

    local proj = tau_project.load(os.projectdir())
    -- tau.game names the binary after the project
    local name = (proj and proj.project_name) or "tau-game"

    local builddir = path.join(os.projectdir(), "build", plat, arch, mode)
    local exe = path.join(builddir, name)
    if plat == "windows" then exe = exe .. ".exe" end
    local assets = path.join(builddir, "assets")

    if not os.isfile(exe) then
        raise("standalone binary not found: " .. exe .. "\nbuild it first:  xmake")
    end
    if not os.isdir(assets) then
        raise("cooked assets not found: " .. assets .. "\nbuild it first:  xmake")
    end

    local outdir = path.join(os.projectdir(), "dist", name)
    os.tryrm(outdir)
    os.mkdir(outdir)
    os.cp(exe, path.join(outdir, path.filename(exe)))
    os.cp(assets, path.join(outdir, "assets"))
    local licenses = tau_licenses.write(path.directory(os.scriptdir()), os.projectdir(), path.join(outdir, "licenses.txt"))
    if plat == "windows" then
        if #tau_toolchain.runtime_dlls() == 0 then
            cprint("${yellow}no VC++ runtime DLLs in the engine's toolchain/windows/redist: the game needs the " ..
                   "redistributable installed (tau toolchain fetch --platform=windows)${clear}")
        end
        tau_toolchain.copy_runtime(outdir)
    end

    cprint("${bright green}Packaged ${clear}%s", name)
    cprint("  binary: %s", path.join(outdir, path.filename(exe)))
    cprint("  assets: %s/", path.join(outdir, "assets"))
    cprint("  licenses: %s (%d)", path.join(outdir, "licenses.txt"), licenses)
    cprint("  ${dim}ship the whole %s/ folder${clear}", path.relative(outdir, os.projectdir()))
end
