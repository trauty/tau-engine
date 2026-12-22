-- what a packaged game holds of the engine: itself, the libraries linked into it, its shaders and fonts, each with
-- its license in the engine's folder (a new one goes in here too)
local PARTS = {
    {"tau-engine", "LICENSE"},
    {"AMD FidelityFX Super Resolution 3", "assets/shaders/fsr3/LICENSE.txt"},
    {"dr_libs", "lib/dr_libs/LICENSE"},
    {"EnTT", "include/entt/LICENSE"},
    {"{fmt}", "lib/fmt/LICENSE"},
    {"Inter", "assets/fonts/inter_license.txt"},
    {"Jolt Physics", "lib/JoltPhysics/LICENSE"},
    {"JSON for Modern C++", "include/json/LICENSE"},
    {"libktx", "lib/ktx/LICENSE"},
    {"SDL", "lib/SDL3/LICENSE"},
    {"SMAA", "assets/shaders/smaa/LICENSE.txt"},
    {"stb", "lib/stb/LICENSE"},
    {"tinybvh", "lib/tinybvh/LICENSE"},
    {"volk", "lib/volk/LICENSE"},
    {"Vulkan headers", "include/vulkan/LICENSE"},
    {"Vulkan Memory Allocator", "lib/vma/LICENSE"},
    {"xxHash", "include/xxhash.LICENSE"},
}

-- all of them into one file, then the game's own from its licenses/ folder; the number written
function write(engine_dir, project_dir, outfile)
    local rule = string.rep("-", 78)
    local out = {}
    local function add(name, file)
        if not os.isfile(file) then
            raise("no license for " .. name .. ": " .. file)
        end
        table.insert(out, rule .. "\n" .. name .. "\n" .. rule .. "\n\n" .. io.readfile(file):trim() .. "\n")
    end

    for _, part in ipairs(PARTS) do
        add(part[1], path.join(engine_dir, part[2]))
    end
    local own = os.files(path.join(project_dir, "licenses", "*"))
    table.sort(own)
    for _, file in ipairs(own) do
        add(path.basename(file), file)
    end
    io.writefile(outfile, table.concat(out, "\n"))
    return #out
end
