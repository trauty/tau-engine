#include "device.h"

#include "tau/containers/name_table.h"
#include "tau/log.h"
#include "tau/rhi/context.h"

#include <SDL3/SDL_vulkan.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace tau::renderer::device
{
    namespace
    {
        constexpr const char* VALIDATION_LAYER = "VK_LAYER_KHRONOS_validation";
        // the minimum spec: ray queries, mesh shaders, conditional rendering (GPU-driven clears)
        constexpr const char* RT_EXTENSIONS[] = {
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, VK_KHR_RAY_QUERY_EXTENSION_NAME,
            VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME, VK_EXT_MESH_SHADER_EXTENSION_NAME,
            VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME};

        std::atomic<u32> error_count = 0;

        VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                      VkDebugUtilsMessageTypeFlagsEXT,
                                                      const VkDebugUtilsMessengerCallbackDataEXT* data, void*)
        {
            if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
            {
                error_count.fetch_add(1, std::memory_order_relaxed);
                TAU_LOG_ERROR("VULKAN", "{}", data->pMessage);
            }
            else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
            {
                TAU_LOG_WARN("VULKAN", "{}", data->pMessage);
            }
            else
            {
                TAU_LOG_INFO("VULKAN", "{}", data->pMessage);
            }
            return VK_FALSE;
        }

        bool has_instance_ext(const char* name)
        {
            u32 count = 0;
            vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
            std::vector<VkExtensionProperties> exts(count);
            vkEnumerateInstanceExtensionProperties(nullptr, &count, exts.data());
            return std::any_of(exts.begin(), exts.end(), [name](const VkExtensionProperties& e)
                               { return std::strcmp(e.extensionName, name) == 0; });
        }

        bool has_layer(const char* name)
        {
            u32 count = 0;
            vkEnumerateInstanceLayerProperties(&count, nullptr);
            std::vector<VkLayerProperties> layers(count);
            vkEnumerateInstanceLayerProperties(&count, layers.data());
            return std::any_of(layers.begin(), layers.end(),
                               [name](const VkLayerProperties& l) { return std::strcmp(l.layerName, name) == 0; });
        }

        bool has_extension(const std::vector<VkExtensionProperties>& exts, const char* name)
        {
            return std::any_of(exts.begin(), exts.end(), [name](const VkExtensionProperties& e)
                               { return std::strcmp(e.extensionName, name) == 0; });
        }

        // base + ray query features
        struct features_t
        {
            VkPhysicalDeviceFeatures2 f10 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
            VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
            VkPhysicalDeviceAccelerationStructureFeaturesKHR as = {
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
            VkPhysicalDeviceRayQueryFeaturesKHR rq = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
            VkPhysicalDeviceMeshShaderFeaturesEXT ms = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
            VkPhysicalDeviceConditionalRenderingFeaturesEXT cr = {
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT};
            VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pe = {
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};

            // chained in place: don't move
            void chain(bool rt, bool shader_stats)
            {
                f10.pNext = &f11;
                f11.pNext = &f12;
                f12.pNext = &f13;
                void** tail = &f13.pNext;
                *tail = nullptr;
                // only chained when the device has the extensions
                if (rt)
                {
                    *tail = &as;
                    as.pNext = &rq;
                    rq.pNext = &ms;
                    ms.pNext = &cr;
                    tail = &cr.pNext;
                    *tail = nullptr;
                }
                if (shader_stats)
                {
                    *tail = &pe;
                    pe.pNext = nullptr;
                }
            }
        };

#define TAU_FEATURES_10(X)                                                                                             \
    X(samplerAnisotropy)                                                                                               \
    X(multiDrawIndirect)                                                                                               \
    X(drawIndirectFirstInstance)                                                                                       \
    X(shaderInt64)                                                                                                     \
    X(shaderStorageImageReadWithoutFormat)                                                                             \
    X(shaderStorageImageWriteWithoutFormat)                                                                            \
    X(shaderStorageImageExtendedFormats)                                                                               \
    X(fragmentStoresAndAtomics)                                                                                        \
    X(depthClamp)                                                                                                      \
    X(dualSrcBlend)                                                                                                    \
    X(shaderClipDistance)                                                                                              \
    X(shaderInt16)
#define TAU_FEATURES_11(X) X(shaderDrawParameters) X(storageBuffer16BitAccess)
#define TAU_FEATURES_12(X)                                                                                             \
    X(drawIndirectCount)                                                                                               \
    X(storageBuffer8BitAccess)                                                                                         \
    X(shaderFloat16)                                                                                                   \
    X(shaderInt8)                                                                                                      \
    X(descriptorIndexing)                                                                                              \
    X(shaderSampledImageArrayNonUniformIndexing)                                                                       \
    X(shaderStorageBufferArrayNonUniformIndexing)                                                                      \
    X(shaderStorageImageArrayNonUniformIndexing)                                                                       \
    X(descriptorBindingSampledImageUpdateAfterBind)                                                                    \
    X(descriptorBindingStorageImageUpdateAfterBind)                                                                    \
    X(descriptorBindingStorageBufferUpdateAfterBind)                                                                   \
    X(descriptorBindingPartiallyBound)                                                                                 \
    X(descriptorBindingVariableDescriptorCount)                                                                        \
    X(runtimeDescriptorArray)                                                                                          \
    X(scalarBlockLayout)                                                                                               \
    X(timelineSemaphore)                                                                                               \
    X(bufferDeviceAddress)
// Slang lowers discard to demote
#define TAU_FEATURES_13(X) X(synchronization2) X(dynamicRendering) X(maintenance4) X(shaderDemoteToHelperInvocation)

        features_t wanted(bool shader_stats)
        {
            features_t f;
#define TAU_SET(field) f.f10.features.field = VK_TRUE;
            TAU_FEATURES_10(TAU_SET)
#undef TAU_SET
#define TAU_SET(field) f.f11.field = VK_TRUE;
            TAU_FEATURES_11(TAU_SET)
#undef TAU_SET
#define TAU_SET(field) f.f12.field = VK_TRUE;
            TAU_FEATURES_12(TAU_SET)
#undef TAU_SET
#define TAU_SET(field) f.f13.field = VK_TRUE;
            TAU_FEATURES_13(TAU_SET)
#undef TAU_SET
            f.as.accelerationStructure = VK_TRUE;
            f.rq.rayQuery = VK_TRUE;
            f.ms.meshShader = VK_TRUE;
            f.cr.conditionalRendering = VK_TRUE;
            f.pe.pipelineExecutableInfo = shader_stats ? VK_TRUE : VK_FALSE;
            f.chain(true, shader_stats);
            return f;
        }

        void missing_features(const features_t& have, std::vector<std::string>& out)
        {
#define TAU_CHECK(field)                                                                                               \
    if (!have.f10.features.field) { out.push_back(#field); }
            TAU_FEATURES_10(TAU_CHECK)
#undef TAU_CHECK
#define TAU_CHECK(field)                                                                                               \
    if (!have.f11.field) { out.push_back(#field); }
            TAU_FEATURES_11(TAU_CHECK)
#undef TAU_CHECK
#define TAU_CHECK(field)                                                                                               \
    if (!have.f12.field) { out.push_back(#field); }
            TAU_FEATURES_12(TAU_CHECK)
#undef TAU_CHECK
#define TAU_CHECK(field)                                                                                               \
    if (!have.f13.field) { out.push_back(#field); }
            TAU_FEATURES_13(TAU_CHECK)
#undef TAU_CHECK
            if (!have.as.accelerationStructure) { out.push_back("accelerationStructure"); }
            if (!have.rq.rayQuery) { out.push_back("rayQuery"); }
            if (!have.ms.meshShader) { out.push_back("meshShader"); }
            if (!have.cr.conditionalRendering) { out.push_back("conditionalRendering"); }
        }

        struct candidate_t
        {
            VkPhysicalDevice physical = VK_NULL_HANDLE;
            VkPhysicalDeviceProperties props = {};
            queue_family_indices_t families;
            bool shader_stats = false;
            // the driver's per-process budget (VMA reads it)
            bool memory_budget = false;
            std::vector<std::string> missing;
        };

        candidate_t inspect(VkPhysicalDevice physical, VkSurfaceKHR surface, const device_config_t& config)
        {
            candidate_t c;
            c.physical = physical;
            vkGetPhysicalDeviceProperties(physical, &c.props);

            u32 family_count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, nullptr);
            std::vector<VkQueueFamilyProperties> families(family_count);
            vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families.data());
            for (u32 i = 0; i < family_count; i++)
            {
                const VkQueueFlags flags = families[i].queueFlags;
                if ((flags & VK_QUEUE_GRAPHICS_BIT) && !c.families.graphics_family) { c.families.graphics_family = i; }
                if ((flags & VK_QUEUE_COMPUTE_BIT) && !(flags & VK_QUEUE_GRAPHICS_BIT) && !c.families.compute_family)
                {
                    c.families.compute_family = i;
                }
                if ((flags & VK_QUEUE_TRANSFER_BIT) && !(flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) &&
                    !c.families.transfer_family)
                {
                    c.families.transfer_family = i;
                }
            }
            if (!c.families.graphics_family)
            {
                c.missing.push_back("a graphics queue");
                return c;
            }
            const u32 graphics = c.families.graphics_family.value();
            if (surface != VK_NULL_HANDLE)
            {
                // swapchain images stay with the graphics family: no ownership transfer before present
                VkBool32 present = VK_FALSE;
                vkGetPhysicalDeviceSurfaceSupportKHR(physical, graphics, surface, &present);
                if (!present) { c.missing.push_back("presentation from the graphics queue"); }
            }
            // uploads never share the graphics queue: a transfer family, else compute, else a second graphics queue
            if (!c.families.transfer_family) { c.families.transfer_family = c.families.compute_family; }
            if (!c.families.transfer_family && families[graphics].queueCount > 1)
            {
                c.families.transfer_family = graphics;
                c.families.transfer_index = 1;
            }
            if (!c.families.transfer_family) { c.missing.push_back("a second queue for uploads"); }

            if (c.props.apiVersion < VK_API_VERSION_1_3) { c.missing.push_back("Vulkan 1.3"); }
            // the directional light's atlas at its largest setting (settings::sanitize)
            if (c.props.limits.maxImageDimension2D < 16384) { c.missing.push_back("16384 px images"); }

            u32 ext_count = 0;
            vkEnumerateDeviceExtensionProperties(physical, nullptr, &ext_count, nullptr);
            std::vector<VkExtensionProperties> exts(ext_count);
            vkEnumerateDeviceExtensionProperties(physical, nullptr, &ext_count, exts.data());

            if (surface != VK_NULL_HANDLE && !has_extension(exts, VK_KHR_SWAPCHAIN_EXTENSION_NAME))
            {
                c.missing.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
            }

            bool rt_exts = true;
            for (const char* ext : RT_EXTENSIONS)
            {
                if (!has_extension(exts, ext))
                {
                    c.missing.push_back(ext);
                    rt_exts = false;
                }
            }

            features_t have;
            const bool pe_ext = has_extension(exts, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
            have.chain(rt_exts, pe_ext);
            vkGetPhysicalDeviceFeatures2(physical, &have.f10);

            missing_features(have, c.missing);

            c.shader_stats = config.shader_stats && pe_ext && have.pe.pipelineExecutableInfo;
            c.memory_budget = has_extension(exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
            return c;
        }

        // discrete > integrated
        i32 score(const candidate_t& c)
        {
            if (!c.missing.empty()) { return -1; }
            i32 s = 0;
            if (c.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { s += 4; }
            else if (c.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) { s += 2; }
            return s;
        }

        bool create_instance(const device_config_t& config)
        {
            std::vector<const char*> exts = config.instance_exts;
            const bool validation = config.validation && has_layer(VALIDATION_LAYER);
            if (config.validation && !validation)
            {
                TAU_LOG_WARN("VULKAN", "Validation requested, but {} is not installed", VALIDATION_LAYER);
            }

            VkDebugUtilsMessengerCreateInfoEXT messenger_info = {
                VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            messenger_info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
                                             VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                             VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            messenger_info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                         VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                         VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            messenger_info.pfnUserCallback = debug_callback;

            const VkValidationFeatureEnableEXT enables[] = {
                VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT};
            VkValidationFeaturesEXT validation_features = {VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
            validation_features.enabledValidationFeatureCount = 1;
            validation_features.pEnabledValidationFeatures = enables;
            validation_features.pNext = &messenger_info;

            // names in RenderDoc / Nsight in every build
            const bool debug_utils = validation || has_instance_ext(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            if (debug_utils) { exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME); }
            if (validation) { exts.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME); }

            VkApplicationInfo app_info = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
            app_info.pApplicationName = config.app_name.c_str();
            app_info.apiVersion = VK_API_VERSION_1_3;

            VkInstanceCreateInfo instance_info = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
            instance_info.pApplicationInfo = &app_info;
            instance_info.enabledExtensionCount = static_cast<u32>(exts.size());
            instance_info.ppEnabledExtensionNames = exts.data();
            instance_info.enabledLayerCount = validation ? 1 : 0;
            instance_info.ppEnabledLayerNames = validation ? &VALIDATION_LAYER : nullptr;
            instance_info.pNext = validation ? &validation_features : nullptr;

            if (vkCreateInstance(&instance_info, nullptr, &ctx.instance) != VK_SUCCESS)
            {
                TAU_LOG_FATAL("VULKAN", "Could not create a Vulkan 1.3 instance");
                return false;
            }
            volkLoadInstance(ctx.instance);

            if (validation)
            {
                vkCreateDebugUtilsMessengerEXT(ctx.instance, &messenger_info, nullptr, &ctx.debug_messenger);
            }
            ctx.caps.validation = validation;
            ctx.caps.debug_utils = debug_utils;
            return true;
        }
    } // namespace

    bool create(const device_config_t& config, SDL_Window* window)
    {
        if (!create_instance(config)) { return false; }

        ctx.caps.headless = config.headless || window == nullptr;
        if (!ctx.caps.headless && !SDL_Vulkan_CreateSurface(window, ctx.instance, nullptr, &ctx.surface))
        {
            TAU_LOG_FATAL("VULKAN", "Failed to create SDL surface: {}", SDL_GetError());
            return false;
        }

        u32 count = 0;
        vkEnumeratePhysicalDevices(ctx.instance, &count, nullptr);
        std::vector<VkPhysicalDevice> physicals(count);
        vkEnumeratePhysicalDevices(ctx.instance, &count, physicals.data());

        std::vector<candidate_t> candidates;
        for (VkPhysicalDevice physical : physicals) { candidates.push_back(inspect(physical, ctx.surface, config)); }
        const auto best =
            std::max_element(candidates.begin(), candidates.end(),
                             [](const candidate_t& a, const candidate_t& b) { return score(a) < score(b); });
        if (best == candidates.end() || score(*best) < 0)
        {
            for (const candidate_t& c : candidates)
            {
                std::string missing;
                for (const std::string& m : c.missing) { missing += (missing.empty() ? "" : ", ") + m; }
                TAU_LOG_ERROR("VULKAN", "{} is missing: {}", c.props.deviceName, missing);
            }
            TAU_LOG_FATAL("VULKAN", "No GPU has what tau needs (Vulkan 1.3 with ray queries)");
            return false;
        }
        const candidate_t& chosen = *best;

        ctx.physical_device = chosen.physical;
        ctx.properties = chosen.props;
        ctx.queue_fam_indices = chosen.families;
        ctx.caps.shader_stats = chosen.shader_stats;
        ctx.caps.memory_budget = chosen.memory_budget;
        const u32 graphics = chosen.families.graphics_family.value();
        const u32 transfer = chosen.families.transfer_family.value();
        const u32 transfer_index = chosen.families.transfer_index;
        const f32 priorities[2] = {1.0f, 1.0f};
        std::vector<VkDeviceQueueCreateInfo> queue_infos;
        queue_infos.push_back({.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                               .queueFamilyIndex = graphics,
                               .queueCount = transfer == graphics ? 2u : 1u,
                               .pQueuePriorities = priorities});
        if (transfer != graphics)
        {
            queue_infos.push_back({.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                   .queueFamilyIndex = transfer,
                                   .queueCount = 1,
                                   .pQueuePriorities = priorities});
        }

        std::vector<const char*> exts;
        if (!ctx.caps.headless) { exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME); }
        exts.insert(exts.end(), std::begin(RT_EXTENSIONS), std::end(RT_EXTENSIONS));
        if (chosen.shader_stats) { exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME); }
        if (chosen.memory_budget) { exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME); }

        features_t features = wanted(chosen.shader_stats);

        VkDeviceCreateInfo device_info = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        device_info.pNext = &features.f10;
        device_info.queueCreateInfoCount = static_cast<u32>(queue_infos.size());
        device_info.pQueueCreateInfos = queue_infos.data();
        device_info.enabledExtensionCount = static_cast<u32>(exts.size());
        device_info.ppEnabledExtensionNames = exts.data();

        if (vkCreateDevice(ctx.physical_device, &device_info, nullptr, &ctx.device) != VK_SUCCESS)
        {
            TAU_LOG_FATAL("VULKAN", "Could not create the device on {}", ctx.properties.deviceName);
            return false;
        }
        volkLoadDevice(ctx.device);

        vkGetDeviceQueue(ctx.device, graphics, 0, &ctx.graphics_queue);
        vkGetDeviceQueue(ctx.device, transfer, transfer_index, &ctx.transfer_queue);
        name(ctx.graphics_queue, VK_OBJECT_TYPE_QUEUE, "Graphics");
        name(ctx.transfer_queue, VK_OBJECT_TYPE_QUEUE, "Transfer");

        VmaAllocatorCreateInfo allocator_info = {};
        allocator_info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT |
                               (chosen.memory_budget ? VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT : 0u);
        allocator_info.vulkanApiVersion = VK_API_VERSION_1_3;
        allocator_info.physicalDevice = ctx.physical_device;
        allocator_info.device = ctx.device;
        allocator_info.instance = ctx.instance;
        VmaVulkanFunctions functions = {};
        vmaImportVulkanFunctionsFromVolk(&allocator_info, &functions);
        allocator_info.pVulkanFunctions = &functions;
        if (vmaCreateAllocator(&allocator_info, &ctx.allocator) != VK_SUCCESS)
        {
            TAU_LOG_FATAL("VULKAN", "Could not create the memory allocator");
            return false;
        }

        const char* uploads = transfer == graphics                                       ? "second graphics queue"
                              : transfer == chosen.families.compute_family.value_or(~0u) ? "compute family"
                                                                                         : "transfer family";
        TAU_LOG_INFO("VULKAN", "GPU: {} (ray query{}{}{}, uploads on the {})", ctx.properties.deviceName,
                     chosen.shader_stats ? ", shader statistics" : "", ctx.caps.headless ? ", headless" : "",
                     ctx.caps.validation ? ", validation + sync" : "", uploads);
        return true;
    }

    void destroy()
    {
        if (ctx.allocator != VK_NULL_HANDLE) { vmaDestroyAllocator(ctx.allocator); }
        if (ctx.device != VK_NULL_HANDLE) { vkDestroyDevice(ctx.device, nullptr); }
        if (ctx.surface != VK_NULL_HANDLE) { vkDestroySurfaceKHR(ctx.instance, ctx.surface, nullptr); }
        if (ctx.debug_messenger != VK_NULL_HANDLE)
        {
            vkDestroyDebugUtilsMessengerEXT(ctx.instance, ctx.debug_messenger, nullptr);
        }
        if (ctx.instance != VK_NULL_HANDLE) { vkDestroyInstance(ctx.instance, nullptr); }
        ctx.allocator = VK_NULL_HANDLE;
        ctx.device = VK_NULL_HANDLE;
        ctx.surface = VK_NULL_HANDLE;
        ctx.debug_messenger = VK_NULL_HANDLE;
        ctx.instance = VK_NULL_HANDLE;
    }

    void set_name(VkObjectType type, u64 handle, const char* name)
    {
        if (!ctx.caps.debug_utils || handle == 0 || name == nullptr) { return; }
        const VkDebugUtilsObjectNameInfoEXT info = {
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
            .objectType = type,
            .objectHandle = handle,
            .pObjectName = name,
        };
        vkSetDebugUtilsObjectNameEXT(ctx.device, &info);
    }

    void begin_label(VkCommandBuffer cmd, const char* name)
    {
        if (!ctx.caps.debug_utils || name == nullptr) { return; }
        const VkDebugUtilsLabelEXT label = {.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT, .pLabelName = name};
        vkCmdBeginDebugUtilsLabelEXT(cmd, &label);
    }

    void end_label(VkCommandBuffer cmd)
    {
        if (ctx.caps.debug_utils) { vkCmdEndDebugUtilsLabelEXT(cmd); }
    }

    u32 validation_errors() { return error_count.load(std::memory_order_relaxed); }

    namespace
    {
        enum class kind_e : u8
        {
            BUFFER,
            IMAGE,
            MEMORY,
        };
        constexpr const char* KIND_NAMES[] = {"buffer", "image", "memory"};

        struct counter_t
        {
            u32 category = 0;
            u32 group = 0;
            kind_e kind = kind_e::MEMORY;
            bool device_local = true;
            u32 count = 0;
            u64 bytes = 0;
        };

        // the counters by (category, group, kind, heap); the row's index + 1 in each allocation's user data
        struct counters_t
        {
            std::mutex mutex;
            name_table_t names;
            std::vector<counter_t> rows;
            // a triple's hash -> row; a hash another triple holds: the next key
            flat_map_t<u32> lookup;
            u64 bytes = 0;
            u32 count = 0;
            u64 device_local_bytes = 0;
        };
        counters_t g_counters;
        // creates between VMA's call and their count, destroys between their count and VMA's call: the check waits
        std::atomic<u32> g_pending = 0;
        bool g_mismatch_logged = false;
        u64 g_checks = 0;

        // under the mutex
        u32 row_of(const memory_tag_t& tag, kind_e kind, bool device_local)
        {
            const u32 category = g_counters.names.intern(tag.category && *tag.category ? tag.category : "Other");
            const u32 group = g_counters.names.intern(tag.group ? tag.group : "");
            const u32 hash = (category * 0x9E3779B1u) ^ (group * 0x85EBCA77u) ^ static_cast<u32>(kind) ^
                             (device_local ? 0x10000u : 0u);
            for (u32 key = hash;; key++)
            {
                const u32* row = g_counters.lookup.find(key);
                if (!row)
                {
                    const u32 added = static_cast<u32>(g_counters.rows.size());
                    g_counters.rows.push_back(
                        {.category = category, .group = group, .kind = kind, .device_local = device_local});
                    g_counters.lookup[key] = added;
                    return added;
                }
                const counter_t& c = g_counters.rows[*row];
                if (c.category == category && c.group == group && c.kind == kind && c.device_local == device_local)
                {
                    return *row;
                }
            }
        }

        void count_created(VmaAllocation allocation, const memory_tag_t& tag, kind_e kind,
                           const VmaAllocationInfo& info)
        {
            // VMA copies the name: its stats string and leak reports show the group
            vmaSetAllocationName(ctx.allocator, allocation, tag.group);
            VkMemoryPropertyFlags flags = 0;
            vmaGetMemoryTypeProperties(ctx.allocator, info.memoryType, &flags);
            const bool device_local = (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            std::scoped_lock lock(g_counters.mutex);
            const u32 row = row_of(tag, kind, device_local);
            vmaSetAllocationUserData(ctx.allocator, allocation,
                                     reinterpret_cast<void*>(static_cast<uintptr_t>(row) + 1));
            counter_t& c = g_counters.rows[row];
            c.count++;
            c.bytes += info.size;
            g_counters.count++;
            g_counters.bytes += info.size;
            if (device_local) { g_counters.device_local_bytes += info.size; }
        }

        void count_destroyed(VmaAllocation allocation)
        {
            VmaAllocationInfo info = {};
            vmaGetAllocationInfo(ctx.allocator, allocation, &info);
            const uintptr_t tagged = reinterpret_cast<uintptr_t>(info.pUserData);
            std::scoped_lock lock(g_counters.mutex);
            // not counted (made around the calls): the check logs it
            if (tagged == 0 || tagged > g_counters.rows.size()) { return; }
            counter_t& c = g_counters.rows[tagged - 1];
            c.count--;
            c.bytes -= info.size;
            g_counters.count--;
            g_counters.bytes -= info.size;
            if (c.device_local) { g_counters.device_local_bytes -= info.size; }
        }

        // a create's VMA call and its count as one change for check_memory_counters
        template <typename Fn>
        VkResult counted_create(VmaAllocation& allocation, const memory_tag_t& tag, kind_e kind, VmaAllocationInfo* out,
                                Fn&& create)
        {
            g_pending.fetch_add(1);
            VmaAllocationInfo info = {};
            const VkResult result = create(info);
            if (result == VK_SUCCESS) { count_created(allocation, tag, kind, info); }
            g_pending.fetch_sub(1);
            if (out) { *out = info; }
            return result;
        }

        template <typename Fn>
        void counted_destroy(VmaAllocation allocation, Fn&& destroy)
        {
            g_pending.fetch_add(1);
            if (allocation != VK_NULL_HANDLE) { count_destroyed(allocation); }
            destroy();
            g_pending.fetch_sub(1);
        }
    } // namespace

    VkResult create_buffer(const VkBufferCreateInfo& info, const VmaAllocationCreateInfo& alloc,
                           const memory_tag_t& tag, VkBuffer& buffer, VmaAllocation& allocation, VmaAllocationInfo* out)
    {
        return counted_create(allocation, tag, kind_e::BUFFER, out, [&](VmaAllocationInfo& made)
                              { return vmaCreateBuffer(ctx.allocator, &info, &alloc, &buffer, &allocation, &made); });
    }

    VkResult create_image(const VkImageCreateInfo& info, const VmaAllocationCreateInfo& alloc, const memory_tag_t& tag,
                          VkImage& image, VmaAllocation& allocation, VmaAllocationInfo* out)
    {
        return counted_create(allocation, tag, kind_e::IMAGE, out, [&](VmaAllocationInfo& made)
                              { return vmaCreateImage(ctx.allocator, &info, &alloc, &image, &allocation, &made); });
    }

    VkResult allocate_memory(const VkMemoryRequirements& requirements, const VmaAllocationCreateInfo& alloc,
                             const memory_tag_t& tag, VmaAllocation& allocation)
    {
        return counted_create(allocation, tag, kind_e::MEMORY, nullptr, [&](VmaAllocationInfo& made)
                              { return vmaAllocateMemory(ctx.allocator, &requirements, &alloc, &allocation, &made); });
    }

    void destroy_buffer(VkBuffer buffer, VmaAllocation allocation)
    {
        counted_destroy(allocation, [&] { vmaDestroyBuffer(ctx.allocator, buffer, allocation); });
    }

    void destroy_image(VkImage image, VmaAllocation allocation)
    {
        counted_destroy(allocation, [&] { vmaDestroyImage(ctx.allocator, image, allocation); });
    }

    void free_memory(VmaAllocation allocation)
    {
        if (allocation == VK_NULL_HANDLE) { return; }
        counted_destroy(allocation, [&] { vmaFreeMemory(ctx.allocator, allocation); });
    }

    void memory_rows(std::vector<memory_row_t>& out)
    {
        out.clear();
        {
            std::scoped_lock lock(g_counters.mutex);
            for (const counter_t& c : g_counters.rows)
            {
                if (c.count == 0) { continue; }
                out.push_back({
                    .category = g_counters.names.get(c.category),
                    .group = g_counters.names.get(c.group),
                    .kind = KIND_NAMES[static_cast<u32>(c.kind)],
                    .device_local = c.device_local,
                    .count = c.count,
                    .bytes = c.bytes,
                });
            }
        }
        std::sort(out.begin(), out.end(),
                  [](const memory_row_t& a, const memory_row_t& b)
                  {
                      if (a.bytes != b.bytes) { return a.bytes > b.bytes; }
                      if (const i32 c = std::strcmp(a.category, b.category); c != 0) { return c < 0; }
                      if (const i32 g = std::strcmp(a.group, b.group); g != 0) { return g < 0; }
                      if (const i32 k = std::strcmp(a.kind, b.kind); k != 0) { return k < 0; }
                      return a.device_local > b.device_local;
                  });
    }

    memory_totals_t memory_totals()
    {
        VmaBudget budgets[VK_MAX_MEMORY_HEAPS] = {};
        vmaGetHeapBudgets(ctx.allocator, budgets);
        const VkPhysicalDeviceMemoryProperties* props = nullptr;
        vmaGetMemoryProperties(ctx.allocator, &props);

        memory_totals_t t;
        for (u32 h = 0; h < props->memoryHeapCount; h++)
        {
            t.held += budgets[h].statistics.blockBytes;
            if ((props->memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0) { continue; }
            t.device_local_held += budgets[h].statistics.blockBytes;
            t.device_usage += budgets[h].usage;
            t.device_budget += budgets[h].budget;
        }
        t.driver_budget = ctx.caps.memory_budget;
        std::scoped_lock lock(g_counters.mutex);
        t.bytes = g_counters.bytes;
        t.count = g_counters.count;
        t.device_local_bytes = g_counters.device_local_bytes;
        return t;
    }

    u64 memory_usage()
    {
        std::scoped_lock lock(g_counters.mutex);
        return g_counters.bytes;
    }

    void check_memory_counters()
    {
        constexpr u64 EVERY = 60;
        if (g_mismatch_logged || g_checks++ % EVERY != 0) { return; }
        VmaBudget budgets[VK_MAX_MEMORY_HEAPS] = {};
        const VkPhysicalDeviceMemoryProperties* props = nullptr;
        vmaGetMemoryProperties(ctx.allocator, &props);
        std::scoped_lock lock(g_counters.mutex);
        // VMA's numbers first: a change they show is pending until counted, which needs this lock
        vmaGetHeapBudgets(ctx.allocator, budgets);
        if (g_pending.load() != 0) { return; }
        u64 bytes = 0;
        u64 count = 0;
        for (u32 h = 0; h < props->memoryHeapCount; h++)
        {
            bytes += budgets[h].statistics.allocationBytes;
            count += budgets[h].statistics.allocationCount;
        }
        if (bytes == g_counters.bytes && count == g_counters.count) { return; }
        g_mismatch_logged = true;
        TAU_LOG_ERROR("VULKAN",
                      "Memory counters at {} allocations, {} bytes; VMA at {}, {}: an allocation made around "
                      "device::create_* / allocate_memory or freed around destroy_*",
                      g_counters.count, g_counters.bytes, count, bytes);
    }
} // namespace tau::renderer::device
