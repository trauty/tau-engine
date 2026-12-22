-- identifies an engine build: version, engine headers and build mode
-- a game library built against another one disagrees with it on struct layouts
import("core.project.config")

function build_mode()
    return config.get("mode") or "release"
end

function read_version(version_file)
    return os.isfile(version_file) and io.readfile(version_file):trim() or "0.0.0"
end

-- byte order: Lua's < follows the locale's collation, and the stamp must agree between hosts
local function bytewise_less(a, b)
    local n = math.min(#a, #b)
    for i = 1, n do
        local x, y = a:byte(i), b:byte(i)
        if x ~= y then
            return x < y
        end
    end
    return #a < #b
end

local function digest(root, files)
    local entries = {}
    for _, file in ipairs(files) do
        local rel = path.relative(file, root):gsub("\\", "/")
        table.insert(entries, rel .. "=" .. hash.xxhash64(file))
    end
    table.sort(entries, bytewise_less)
    return hash.strhash64(table.concat(entries, "\n"))
end

function compute(header_root, version_file, mode)
    return read_version(version_file) .. "+" .. digest(header_root, os.files(path.join(header_root, "tau", "**.h"))) ..
               "-" .. mode
end

-- everything of the engine's own a static engine is compiled from
function sources(source_root)
    return digest(source_root, table.join(os.files(path.join(source_root, "tau", "**.h")),
                                          os.files(path.join(source_root, "tau", "**.cpp"))))
end

-- rewritten only when the stamp changes, so an unchanged engine compiles nothing
function write_source(file, content)
    if not os.isfile(file) or io.readfile(file) ~= content then
        io.writefile(file, content)
    end
end

function write_engine_source(file, header_root, version_file, mode)
    local stamp = compute(header_root, version_file, mode)
    write_source(file, '#include "tau/engine.h"\n\nconst char* tau::engine::build_stamp() { return "' .. stamp ..
                           '"; }\nconst char* tau::engine::version() { return "' .. read_version(version_file) .. '"; }\n')
end

function write_game_source(file, header_root, version_file, mode)
    local stamp = compute(header_root, version_file, mode)
    write_source(file, '#include "tau/defines.h"\n\n#include <volk.h>\n\n' ..
                           'extern "C" TAU_GAME_API const char* tau_game_engine_stamp() { return "' .. stamp .. '"; }\n\n' ..
                           'extern "C" TAU_GAME_API void tau_game_load_vulkan(VkInstance instance, VkDevice device)\n' ..
                           '{\n    volkInitialize();\n    volkLoadInstance(instance);\n    volkLoadDevice(device);\n}\n')
end
