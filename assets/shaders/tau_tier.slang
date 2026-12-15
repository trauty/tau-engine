// the fallbacks a kernel is cooked for: the cooker links a twin's values, every other kernel keeps these
module tau_tier;

// no ray queries: tau_trace walks the software top level
public extern static const bool TAU_SOFTWARE_RAYS = false;
// no mesh shaders: a [VertexFallback] entry draws in the mesh entry's place
public extern static const bool TAU_VERTEX_RASTER = false;
