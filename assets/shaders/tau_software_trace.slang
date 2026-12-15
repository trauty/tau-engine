// tau_trace's functions on devices without ray queries: misses until the software walk exists
module tau_software_trace;

import tau_hit_record;

public bool software_trace_closest(float3 origin, float3 dir, float tmax, uint mask, float tmin, inout TraceHit hit)
{ return false; }

public bool software_trace_visible(float3 origin, float3 dir, float tmax, uint mask) { return true; }

public bool software_trace_occluder(float3 origin, float3 dir, float tmax, uint mask, inout float t) { return false; }
