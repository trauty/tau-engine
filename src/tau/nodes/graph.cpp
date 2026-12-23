#include "tau/nodes/graph.h"

#include "tau/assets/texture.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_nodes(types_t& types)
    {
        structure<nodes::value_t>(types, label("Value"))
            .partial<&nodes::value_t::set>()
            .field<&nodes::value_t::input>()
            .field<&nodes::value_t::number>()
            .field<&nodes::value_t::texture>();
        structure<nodes::node_t>(types, label("Node"))
            .field<&nodes::node_t::id>(read_only)
            .field<&nodes::node_t::type>()
            .field<&nodes::node_t::at>(hidden)
            .field<&nodes::node_t::values>();
        structure<nodes::link_t>(types, label("Link"))
            .field<&nodes::link_t::from>()
            .field<&nodes::link_t::output>()
            .field<&nodes::link_t::to>()
            .field<&nodes::link_t::input>();
    }
} // namespace tau::reflection
