#pragma once

#include "tau/assets/data.h"
#include "tau/defines.h"
#include "tau/math.h"

namespace tau
{
    struct ui_document_t;

    // shows a document over the view in Play; ui::instance_of(entity) is what code changes it by
    struct TAU_ENGINE_API ui_screen_t
    {
        data_ref_t<ui_document_t> document;
        // higher ones lie over lower ones
        i32 layer = 0;
        // off: hidden, what code set stays
        bool visible = true;
    };

    // shows a document at its entity's place in the view, as large as what is in it, its root's anchor there;
    // ui::marker_of(entity) is what code changes it by
    struct TAU_ENGINE_API ui_marker_t
    {
        data_ref_t<ui_document_t> document;
        // of markers in one layer the nearer ones lie over the farther ones
        i32 layer = -1;
        bool visible = true;
        // in the entity's space
        vec3 offset;
        // metres from the camera; 0: any
        f32 range = 0.0f;
        // out of the view: held at its edge, margin inside (pixels of the document's reference size)
        bool keep_in_view = false;
        f32 margin = 40.0f;
    };
} // namespace tau
