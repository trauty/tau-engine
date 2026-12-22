local TAU_ENGINE = path.absolute(path.join(os.scriptdir(), "..", ".."))

-- engine targets only, games stamp themselves in tau.game
rule("tau.engine_stamp")
on_load(function(target)
    import("tau_stamp")

    local file = path.join(target:autogendir(), "build_stamp.cpp")
    os.mkdir(path.directory(file))
    tau_stamp.write_engine_source(file, path.join(TAU_ENGINE, "src"), path.join(TAU_ENGINE, "VERSION"),
                                  tau_stamp.build_mode())
    target:add("files", file)
end)

-- what the static engine was built from, for the games that link it (tau.game)
before_build(function(target)
    if target:is_static() then
        import("tau_stamp")
        target:data_set("tau.sources", tau_stamp.sources(path.join(TAU_ENGINE, "src")))
    end
end)

after_build(function(target)
    if target:is_static() then
        import("tau_stamp")
        tau_stamp.write_source(target:targetfile() .. ".sources", target:data("tau.sources"))
    end
end)
rule_end()
