#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/rhi/vulkan.h"

#include <array>
#include <span>
#include <vector>

// software ray structures for devices without ray queries: compressed 8-wide nodes (Ylitie et al. 2017, "Efficient
// Incoherent Ray Traversal on GPUs Through Compressed Wide BVHs"), the trees built by tinybvh on the CPU
// a blob: its nodes (the root first, breadth-first: a depth is one range), then its leaf elements
// - node, 5 x 16 bytes: float3 origin, u8 x3 exponent + 127, u8 internal-slot mask | u32 first child node, u32 first
//   element's 16-byte block from the blob's start, u8 x8 meta | u8 x8 each: lo x, lo y, lo z, hi x, hi y, hi z per
//   slot, the box origin + q * 2^exponent (an empty slot lo 255, hi 0)
// - meta: empty 0; internal (1 << 5) | (24 + slot), the node first child + its rank among the internal slots; leaf
//   (unary element count << 5) | its first element's offset from the node's first
// - slots ordered per ray octant by the paper's greedy assignment (tinybvh's convention)
namespace tau::renderer::bvh
{
    constexpr u32 NODE_BYTES = 80;
    // a part's triangle: three float4, xyz its part-space vertices, the first w its primitive index (as uint)
    constexpr u32 TRIANGLE_BYTES = 48;
    // an instance: world to object rows (float4 x3), its part's blob (u64), instance slot, mask | flags << 8
    constexpr u32 INSTANCE_BYTES = 64;
    // elements per leaf slot
    constexpr u32 LEAF_MAX = 3;

    struct box_t
    {
        vec3 lo;
        vec3 hi;
    };

    struct part_t
    {
        std::vector<u8> blob;
        u32 nodes = 0;
        u32 triangles = 0;
        // per depth: its first node, then the node count
        std::vector<u32> depths;
    };
    // indices: three part-local vertices per level-0 triangle, in primitive order
    void build_part(std::span<const vec3> positions, std::span<const u32> indices, part_t& out);

    // a built part's blob in a GPU buffer (its mesh's, or a deformed copy's own)
    struct part_ref_t
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceAddress address = 0;
        u32 bytes = 0;
        u32 nodes = 0;
        u32 triangles = 0;
        std::vector<u32> depths;
    };

    struct instance_t
    {
        // object to world, rows
        vec4 world[3];
        // its part's blob
        u64 blob = 0;
        u32 slot = 0;
        u8 mask = 0;
        // VkGeometryInstanceFlagsKHR
        u8 flags = 0;
        // its world box
        vec3 lo;
        vec3 hi;
    };

    // a collapsed tree: children after their parents
    struct tree_t
    {
        struct node_t
        {
            vec3 lo;
            vec3 hi;
            u32 child[8] = {};
            u32 children = 0;
            // a leaf: its elements in prims
            u32 first = 0;
            u32 count = 0;
        };
        std::vector<node_t> nodes;
        std::vector<u32> prims;
    };

    // a tree's blob order: its nodes breadth-first (the tree node of each) with their slots' children, first child
    // node and first element; the prims in element order
    struct layout_t
    {
        std::vector<u32> order;
        std::vector<std::array<u32, 8>> slots;
        std::vector<u32> child_base;
        std::vector<u32> first_element;
        std::vector<u32> elements;
        std::vector<u32> depths;
    };

    // the top level between frames: a refit keeps the instances, their order and the layout
    struct top_t
    {
        tree_t tree;
        layout_t layout;
        u32 instances = 0;
        u32 nodes = 0;
        // the tree's box areas over the root's at the build: refits that loosen it past a share of this rebuild
        f32 built_cost = 0.0f;
    };
    void build_top(top_t& top, std::span<const instance_t> instances, std::vector<u8>& blob);
    // false (blob untouched): not the instances the tree was built for, or moved so far the tree is worth building
    // again
    bool refit_top(top_t& top, std::span<const instance_t> instances, std::vector<u8>& blob);
} // namespace tau::renderer::bvh
