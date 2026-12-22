#pragma once

#include "tau/assets/data.h"
#include "tau/defines.h"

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
} // namespace tau
