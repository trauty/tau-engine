#include "measure.h"

#include "tau/render/dir_light_shadows.h"
#include "tau/render/frame.h"
#include "tau/render/geometry_cull.h"
#include "tau/render/gi.h"
#include "tau/render/gi_screen.h"
#include "tau/render/history.h"
#include "tau/render/light_shadows.h"
#include "tau/render/path_trace.h"
#include "tau/render/reflection_probes.h"
#include "tau/render/volumetrics.h"
#include "tau/rhi/context.h"
#include "tau/rhi/pipelines.h"

#include <algorithm>

namespace tau::renderer::measure
{
    namespace { switches_t g_switches; } // namespace

    void set(const switches_t& switches)
    {
        g_switches = switches;
        g_switches.history_rate = std::max(switches.history_rate, 0.0f);
    }

    const switches_t& get() { return g_switches; }

    void start()
    {
        frame::restart_noise();
        path_trace::restart();
        history::cut_all();
        geometry_cull::restart();
        gi::restart();
        reflection_probes::restart();
        light_shadows::restart();
        dir_light_shadows::restart();
        volumetrics::restart();
    }

    u32_t frames_since_start() { return frame::noise_frame(); }

    f32 gi_history_frames() { return gi_screen::history_n_max(); }

    std::vector<shader_stats_t> shader_stats(std::string_view filter)
    {
        std::vector<shader_stats_t> out;
        if (!ctx.caps.shader_stats) { return out; }
        // NVIDIA (615.78) sets 0x10 in Local Memory Size's upper word, the bytes are the lower
        const bool nvidia = ctx.properties.vendorID == 0x10de;

        for (const pipelines::named_t& p : pipelines::list())
        {
            if (!filter.empty() && p.name.find(filter) == std::string::npos) { continue; }

            const VkPipelineInfoKHR info = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = p.pipeline};
            u32_t count = 0;
            if (vkGetPipelineExecutablePropertiesKHR(ctx.device, &info, &count, nullptr) != VK_SUCCESS) { continue; }
            std::vector<VkPipelineExecutablePropertiesKHR> executables(
                count, {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
            vkGetPipelineExecutablePropertiesKHR(ctx.device, &info, &count, executables.data());

            for (u32_t i = 0; i < count; i++)
            {
                const VkPipelineExecutableInfoKHR exec = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
                    .pipeline = p.pipeline,
                    .executableIndex = i,
                };
                u32_t stat_count = 0;
                vkGetPipelineExecutableStatisticsKHR(ctx.device, &exec, &stat_count, nullptr);
                std::vector<VkPipelineExecutableStatisticKHR> stats(
                    stat_count, {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
                vkGetPipelineExecutableStatisticsKHR(ctx.device, &exec, &stat_count, stats.data());

                shader_stats_t& row = out.emplace_back();
                row.kernel = p.name;
                row.executable = executables[i].name;
                for (const VkPipelineExecutableStatisticKHR& s : stats)
                {
                    f64 value = 0.0;
                    switch (s.format)
                    {
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: value = s.value.b32 ? 1.0 : 0.0; break;
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                        value = static_cast<f64>(s.value.i64);
                        break;
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                        value = static_cast<f64>(nvidia && std::string_view(s.name) == "Local Memory Size"
                                                     ? s.value.u64 & 0xffffffffu
                                                     : s.value.u64);
                        break;
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: value = s.value.f64; break;
                    default: break;
                    }
                    row.stats.push_back({s.name, value});
                }
            }
        }
        std::ranges::stable_sort(out, {}, &shader_stats_t::kernel);
        return out;
    }
} // namespace tau::renderer::measure
