#include "tau/physics/layers.h"

namespace tau::physics
{
    namespace { layers_t g_layers; } // namespace

    layers_t::layers_t()
    {
        names[0] = "Default";
        collides.fill(ALL_LAYERS);
    }

    u32 layers_t::find(std::string_view name) const
    {
        for (u32 slot = 0; slot < MAX_LAYERS; slot++)
        {
            if (!name.empty() && names[slot] == name) { return slot; }
        }
        return MAX_LAYERS;
    }

    void layers_t::set_collide(u32 a, u32 b, bool collide)
    {
        collides[a] = collide ? collides[a] | (1u << b) : collides[a] & ~(1u << b);
        collides[b] = collide ? collides[b] | (1u << a) : collides[b] & ~(1u << a);
    }

    const layers_t& project_layers() { return g_layers; }

    void set_project_layers(const layers_t& layers)
    {
        g_layers = layers;
        if (g_layers.names[0].empty()) { g_layers.names[0] = "Default"; }
    }

    u32 find_layer(std::string_view name) { return g_layers.find(name); }

    const char* layer_name(u32 slot) { return slot < MAX_LAYERS ? g_layers.names[slot].c_str() : ""; }
} // namespace tau::physics
