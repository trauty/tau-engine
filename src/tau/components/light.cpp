#include "tau/components/light.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool has_range(const light_t& l) { return l.type != light_type_e::DIRECTIONAL; }
        bool is_dir_light(const light_t& l) { return l.type == light_type_e::DIRECTIONAL; }
        bool is_spot(const light_t& l) { return l.type == light_type_e::SPOT; }
        bool is_area(const light_t& l) { return l.type == light_type_e::RECT || l.type == light_type_e::TUBE; }
        bool is_sphere(const light_t& l) { return l.type == light_type_e::POINT || l.type == light_type_e::SPOT; }
        unit_t intensity_unit(const light_t& l) { return is_dir_light(l) ? units::LUX : units::LUMENS; }

        const char* light_icon(const light_t& l)
        {
            switch (l.type)
            {
            case light_type_e::DIRECTIONAL: return "light.directional";
            case light_type_e::POINT: return "light.point";
            case light_type_e::SPOT: return "light.spot";
            case light_type_e::RECT:
            case light_type_e::TUBE: return "light.area";
            }
            return nullptr;
        }
    } // namespace

    void reflect_light(types_t& types)
    {
        enumeration<light_type_e>(types);
        enumeration<light_shadows_e>(types);
        enumeration<light_volumetric_e>(types, tooltip("Where a local light's scattering in fog is evaluated"))
            .value<light_volumetric_e::GRID>(
                tooltip("The froxel grid: cheap, cells of 12-16 px far off (soft cone tips)"))
            .value<light_volumetric_e::PER_PIXEL>(
                tooltip("Along each pixel's ray through its cone or sphere, shadowed: sharp at any distance, costs per "
                        "covered pixel"));

        component<light_t>(
            types, icon<&light_icon>("light"),
            tooltip("Faces its -Z. The directional light in lux, every other light in lumens (a spot's cone only "
                    "masks: I = lumens / 4 pi)"))
            .field<&light_t::type>()
            .field<&light_t::color>(color, tooltip("Multiplies the intensity, not normalised"))
            .field<&light_t::intensity>(min(0.0), logarithmic, unit_of<&intensity_unit>)
            .field<&light_t::range>(min(0.0), units::METRES, visible_if<&has_range>)
            .field<&light_t::inner_angle>(range(0.0, 90.0), units::DEGREES, visible_if<&is_spot>)
            .field<&light_t::outer_angle>(range(0.0, 90.0), units::DEGREES, visible_if<&is_spot>)
            .field<&light_t::size>(min(0.0), units::METRES, tooltip("Rect: width, height. Tube: length, radius"),
                                   visible_if<&is_area>)
            .field<&light_t::radius>(min(0.0), step(0.001), units::METRES,
                                     tooltip("The emitting sphere (shadow penumbrae)"), visible_if<&is_sphere>)
            .field<&light_t::angular_diameter>(range(0.0, 10.0), units::DEGREES,
                                               tooltip("The directional light's disc (penumbrae)"),
                                               visible_if<&is_dir_light>)
            .field<&light_t::shadows>()
            .field<&light_t::volumetric>(min(0.0), tooltip("Scales its scattering in fog"))
            .field<&light_t::volumetric_mode>(visible_if<&has_range>);
    }
} // namespace tau::reflection
