-- the engine's own task, games never include it
task("tau-release")
set_category("plugin")

on_run(function()
    import("core.project.config")
    import("utils.archive")

    config.load()

    local root = os.projectdir()
    local plat = config.get("plat") or os.host()
    local arch = config.get("arch") or os.arch()

    if config.get("mode") ~= "release" then
        raise("tau-release archives a release build.\n" ..
            "run:  xmake f -m release   &&   xmake tau-release")
    end
    -- the release builds games with the toolchain it was built with: tau's own needs nothing installed on the PC
    if config.get("toolchain") ~= "tau" then
        cprint("${yellow}built with the system toolchain: games rebuilt from this release need one installed too " ..
               "(xmake f --toolchain=tau for the engine folder's own)${clear}")
    end
    if not os.isdir(path.join(root, ".git")) then
        raise("tau-release takes the files git knows, " .. root .. " is no git checkout")
    end

    -- standalone games link the static engine, a plain build skips it
    os.vexecv(os.programfile(), {"build"})
    os.vexecv(os.programfile(), {"build", "tau-engine-static"})

    local changed = os.iorunv("git", {"-C", root, "status", "--porcelain"})
    if changed and changed:trim() ~= "" then
        cprint("${yellow}the working tree has changes: the archive takes the files as they are on disk${clear}")
    end

    local version = io.readfile(path.join(root, "VERSION")):trim()
    local name = "tau-" .. version
    local outdir = path.join(root, "dist")
    local stage = path.join(outdir, name)
    os.tryrm(stage)

    -- tracked and new files, not ignored ones; one per line (os.iorunv stops at a nul, so no -z), names unquoted
    local files = os.iorunv("git", {"-C", root, "-c", "core.quotepath=off", "ls-files", "--cached", "--others",
                                    "--exclude-standard"})
    for file in files:gmatch("[^\r\n]+") do
        local from = path.join(root, file)
        if os.isfile(from) then
            os.cp(from, path.join(stage, file))
        else
            cprint("${yellow}skipped %s: tracked, but not on disk${clear}", file)
        end
    end

    -- binaries, the shared and static engine, the cooked engine assets with their cache (its paths are relative to
    -- the checkout, so an engine asset edit in the unpacked release finds its dependents); not locks and logs
    local builddir = path.join("build", plat, arch, "release")
    for _, file in ipairs(os.files(path.join(root, builddir, "**"))) do
        local rel = path.relative(file, root)
        local filename = path.filename(rel)
        local in_logs = rel:find("[/\\]logs[/\\]") ~= nil
        if not in_logs and filename ~= "cook.lock" then
            os.cp(file, path.join(stage, rel))
        end
    end

    if plat == "windows" and not os.isfile(path.join(stage, builddir, "vcruntime140.dll")) then
        cprint("${yellow}no VC++ runtime DLLs beside the binaries: the release needs the redistributable installed " ..
               "(tau toolchain fetch --platform=windows, then build)${clear}")
    end

    local archivefile = path.join(outdir, name .. "-" .. plat .. "-" .. arch .. (plat == "windows" and ".zip" or ".tar.xz"))
    os.tryrm(archivefile)
    if not archive.archive(archivefile, name, {curdir = outdir}) then
        raise("could not write " .. archivefile)
    end
    os.rm(stage)

    cprint("${bright green}Released ${clear}%s", archivefile)
    cprint("  ${dim}unpacked anywhere it is a complete engine: scripts/tau build, scripts/tau open${clear}")
end)

set_menu {
    usage       = "xmake tau-release",
    description = "Archive the built engine (sources + the release build) into dist/tau-<version>-<plat>-<arch>.",
    options     = {},
}
task_end()
