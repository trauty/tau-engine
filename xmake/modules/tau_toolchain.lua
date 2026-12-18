-- reads xmake/toolchain.json and the stamps tau-toolchain leaves in toolchain/<platform>/.stamps
import("core.base.json")

local engine_dir = path.absolute(path.join(os.scriptdir(), "..", ".."))

function root(plat)
    return path.join(engine_dir, "toolchain", plat)
end

-- tau-toolchain's item_key
local function key(item)
    local k = item.sha256 or ""
    if item.tool and item.tool[os.host()] then
        k = k .. "+" .. (item.tool[os.host()].sha256 or "")
    end
    return k .. "#" .. string.format("%d", item.revision or 0)
end

local function fits(item, plat)
    if not item.hosts then
        return plat == os.host()
    end
    return table.contains(item.hosts, os.host())
end

-- every part this host fetches for plat is in place
function complete(plat)
    local file = path.join(engine_dir, "xmake", "toolchain.json")
    if not os.isfile(file) then
        return false
    end
    local items = (json.loadfile(file).platforms or {})[plat]
    if not items then
        return false
    end
    local any = false
    for _, item in ipairs(items) do
        if fits(item, plat) then
            local stamp = path.join(root(plat), ".stamps", item.name)
            if not os.isfile(stamp) or io.readfile(stamp) ~= key(item) then
                return false
            end
            any = true
        end
    end
    return any
end

-- the VC++ runtime DLLs every Windows binary imports, app-local beside them (toolchain/windows/redist)
function runtime_dlls()
    return os.files(path.join(root("windows"), "redist", "*.dll"))
end

-- copies changed ones only: a running binary keeps its copies mapped
function copy_runtime(todir)
    for _, from in ipairs(runtime_dlls()) do
        local to = path.join(todir, path.filename(from))
        if not os.isfile(to) or os.filesize(from) ~= os.filesize(to) or os.mtime(from) > os.mtime(to) then
            os.cp(from, to)
        end
    end
end

function load(toolchain)
    local plat = toolchain:plat()
    local dir = root(plat)

    -- cross builds (a Linux host for Windows) use the host's own clang-cl with the fetched SDK
    local bindir = path.join(dir, "llvm", "bin")
    if plat == os.host() and os.isdir(bindir) then
        toolchain:set("bindir", bindir)
    end

    if plat == "windows" then
        toolchain:set("toolset", "cc", "clang-cl")
        toolchain:set("toolset", "cxx", "clang-cl")
        toolchain:set("toolset", "ld", "lld-link")
        toolchain:set("toolset", "sh", "lld-link")
        toolchain:set("toolset", "ar", "llvm-ar")
        toolchain:set("toolset", "mrc", "llvm-rc")
        -- xwin's /winsysroot layout: clang-cl and lld-link find the newest C++ library and SDK in it
        local msvc = path.join(dir, "msvc")
        toolchain:add("cxflags", "/winsysroot" .. msvc)
        toolchain:add("ldflags", "/winsysroot:" .. msvc)
        toolchain:add("shflags", "/winsysroot:" .. msvc)
    else
        toolchain:set("toolset", "cc", "clang")
        toolchain:set("toolset", "cxx", "clang++")
        toolchain:set("toolset", "ld", "clang++")
        toolchain:set("toolset", "sh", "clang++")
        toolchain:set("toolset", "ar", "llvm-ar")
        toolchain:add("ldflags", "-fuse-ld=lld")
        toolchain:add("shflags", "-fuse-ld=lld")
    end
end
