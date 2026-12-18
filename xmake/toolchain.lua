-- the engine folder's toolchain, toolchain/<platform>/ (scripts/tau toolchain fetch): xmake f --toolchain=tau
-- games build with the toolchain their engine was built with (tau.common)
toolchain("tau")
    set_kind("standalone")
    set_description("The engine folder's toolchain (toolchain/<platform>/, fetched from xmake/toolchain.json)")
    set_runtimes("MT", "MTd", "MD", "MDd")

    on_check(function (toolchain)
        import("tau_toolchain")
        return tau_toolchain.complete(toolchain:plat())
    end)

    -- toolsets here, not in the description: is_plat() there can answer the host's platform
    on_load(function (toolchain)
        import("tau_toolchain")
        tau_toolchain.load(toolchain)
    end)
toolchain_end()
