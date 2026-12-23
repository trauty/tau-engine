// the engine's nodes of the particle graphs; a project's own are functions like these in any of its .slang files
module particle_nodes;

__exported import tau_particle;

public namespace tau_nodes
{
    // Spawn: in the source's frame, +y its up

    [ParticleNode("Spawn/In a Ball")]
    [Tooltip("Born anywhere within a ball around the source")]
    public void in_ball(inout Particle p, inout ParticleRandom random, [Tooltip("Metres")] float radius = 0.1f)
    { p.position += random.ball() * radius; }

    [ParticleNode("Spawn/On a Sphere")]
    [Tooltip("Born on the surface of a sphere around the source")]
    public void on_sphere(inout Particle p, inout ParticleRandom random, [Tooltip("Metres")] float radius = 0.5f)
    { p.position += random.direction() * radius; }

    [ParticleNode("Spawn/In a Box")]
    [Tooltip("Born anywhere within a box around the source")]
    public void in_box(inout Particle p, inout ParticleRandom random,
                       [Tooltip("Metres from side to side")] float3 size = float3(1.0f, 1.0f, 1.0f))
    {
        const float x = random.next();
        const float y = random.next();
        const float z = random.next();
        p.position += (float3(x, y, z) - 0.5f) * size;
    }

    [ParticleNode("Spawn/On a Ring")]
    [Tooltip("Born on a ring around the source's up")]
    public void on_ring(inout Particle p, inout ParticleRandom random, [Tooltip("Metres")] float radius = 0.5f,
                        [Tooltip("Metres from its inner to its outer edge")] float width = 0.0f)
    {
        const float a = random.next() * 6.2831853f;
        const float r = radius + (random.next() - 0.5f) * width;
        p.position += r * float3(cos(a), 0.0f, sin(a));
    }

    [ParticleNode("Spawn/Speed in a Cone")]
    [Tooltip("Leaves within a cone around the source's up, its speed drawn between the two")]
    public void in_cone(inout Particle p, inout ParticleRandom random,
                        [Range(0.0, 180.0)][Tooltip("Degrees from up; 180: every direction")] float spread = 20.0f,
                        [Tooltip("Metres per second")] float speed_min = 1.0f,
                        [Tooltip("Metres per second")] float speed_max = 1.0f)
    { p.velocity += random.cone(radians(spread)) * random.range(speed_min, speed_max); }

    [ParticleNode("Spawn/Speed Outward")]
    [Tooltip("Leaves away from the source's middle, from where it was born")]
    public void outward(inout Particle p, inout ParticleRandom random,
                        [Tooltip("Metres per second")] float speed_min = 1.0f,
                        [Tooltip("Metres per second")] float speed_max = 1.0f)
    {
        const float d = length(p.position);
        const float3 away = d > 1e-6f ? p.position / d : float3(0.0f, 1.0f, 0.0f);
        p.velocity += away * random.range(speed_min, speed_max);
    }

    [ParticleNode("Spawn/Turned at Random")]
    [Tooltip("Turned by any angle at its birth")]
    public void turned(inout Particle p, inout ParticleRandom random) { p.rotation = random.next() * 6.2831853f; }

    [ParticleNode("Spawn/Size at Random")]
    [Tooltip("Smaller by up to this share of its size")]
    public void sized(inout Particle p, inout ParticleRandom random, [Range(0.0, 1.0)] float amount = 0.5f)
    { p.scale *= 1.0f - amount * random.next(); }

    // Spawn or Update

    [ParticleNode("Particle/Move")]
    [Tooltip("Adds to where it is")]
    public void move(inout Particle p, [Tooltip("Metres")] float3 by) { p.position += by; }

    [ParticleNode("Particle/Set Speed")]
    [Tooltip("Its way per second from now on")]
    public void set_velocity(inout Particle p, [Tooltip("Metres per second")] float3 velocity)
    { p.velocity = velocity; }

    [ParticleNode("Particle/Set Number")]
    [Tooltip("A number it keeps, read by the value Number")]
    public void set_number(inout Particle p, float number) { p.custom = number; }

    // Update

    [ParticleNode("Forces/Gravity")]
    [Tooltip("Falls; below 0 it rises")]
    public void gravity(inout Particle p, ParticleFrame f,
                        [Tooltip("Metres per second squared")] float strength = 9.81f)
    { p.velocity += f.down * (strength * f.dt); }

    [ParticleNode("Forces/Push")]
    [Tooltip("A steady force, as wind")]
    public void push(inout Particle p, ParticleFrame f, [Tooltip("Metres per second squared")] float3 force)
    { p.velocity += force * f.dt; }

    [ParticleNode("Forces/Turbulence")]
    [Tooltip("Drifts about, particles near each other alike")]
    public void turbulence(inout Particle p, ParticleFrame f,
                           [Tooltip("Metres per second squared")] float strength = 1.0f,
                           [Tooltip("Metres across a swirl")] float size = 1.0f)
    {
        // crossed waves: smooth, about unit length
        const float3 q = p.position * (6.2831853f / max(size, 1e-3f)) + f.time * float3(0.7f, 0.9f, 0.8f);
        p.velocity += 0.7f * (sin(q.yzx) + cos(1.7f * q.zxy + 1.3f)) * (strength * f.dt);
    }

    [ParticleNode("Forces/Drag")]
    [Tooltip("Slowed as by air")]
    public void drag(inout Particle p, ParticleFrame f,
                     [Tooltip("The share of its speed it loses a second")] float amount = 0.5f)
    { p.velocity *= exp(-amount * f.dt); }

    [ParticleNode("Forces/Limit Speed")]
    public void limit_speed(inout Particle p, ParticleFrame f, [Tooltip("Metres per second")] float most = 5.0f)
    {
        const float v = length(p.velocity);
        if (v > most) { p.velocity *= max(most, 0.0f) / v; }
    }

    [ParticleNode("Particle/Spin")]
    [Tooltip("Turns either way, each at its own pace")]
    public void spin(inout Particle p, ParticleFrame f, [Salt] uint salt,
                     [Tooltip("Degrees a second at most")] float speed = 45.0f)
    { p.rotation += radians(speed) * (particle_random(p, salt) * 2.0f - 1.0f) * f.dt; }

    // Look

    [ParticleNode("Look/Size")]
    public void set_size(inout ParticleLook o, [Tooltip("Metres across")] float size = 0.1f) { o.size = size; }

    [ParticleNode("Look/Colour")]
    [Tooltip("Of the light it scatters; alpha is how much it covers")]
    public void set_color(inout ParticleLook o, [Color] float4 color = float4(1.0f, 1.0f, 1.0f, 1.0f))
    {
        o.color = color.rgb;
        o.opacity = color.a;
    }

    [ParticleNode("Look/Emission")]
    [Tooltip("The light it gives off itself")]
    public void set_emission(inout ParticleLook o, [Color] float3 color = float3(1.0f, 1.0f, 1.0f),
                             [Tooltip("Nits")] float nits = 1000.0f)
    { o.emission = color * nits; }

    [ParticleNode("Look/Fade In")]
    [Tooltip("Covers more and more over the first share of its life")]
    public void fade_in(Particle p, inout ParticleLook o, [Range(0.0, 1.0)] float share = 0.1f)
    { o.opacity *= share > 0.0f ? saturate(particle_age(p) / share) : 1.0f; }

    [ParticleNode("Look/Fade Out")]
    [Tooltip("Covers less and less over the last share of its life")]
    public void fade_out(Particle p, inout ParticleLook o, [Range(0.0, 1.0)] float share = 0.5f)
    { o.opacity *= share > 0.0f ? saturate((1.0f - particle_age(p)) / share) : 1.0f; }

    [ParticleNode("Look/Texture")]
    public void set_texture(inout ParticleLook o, [Texture] uint texture = PARTICLE_NO_TEXTURE) { o.texture = texture; }

    [ParticleNode("Look/Flipbook")]
    [Tooltip("A texture's frames, row by row, played once over its life")]
    public void flipbook(Particle p, inout ParticleLook o, [Texture] uint texture = PARTICLE_NO_TEXTURE,
                         uint columns = 1u, uint rows = 1u)
    {
        o.texture = texture;
        o.cells = max(uint2(columns, rows), 1u);
        o.frame = particle_age(p) * float(o.cells.x * o.cells.y - 1u);
    }

    [ParticleNode("Look/Stretch")]
    [Tooltip("Drawn along its way")]
    public void stretch(Particle p, inout ParticleLook o,
                        [Tooltip("Seconds of its way it is long, on top of its size")] float seconds = 0.02f)
    {
        o.facing = PARTICLE_STRETCHED;
        o.axis = p.velocity;
        o.size.y += length(p.velocity) * seconds;
    }

    [ParticleNode("Look/Lie Flat")]
    [Tooltip("Faces this way instead of the camera")]
    public void lie_flat(inout ParticleLook o, float3 normal = float3(0.0f, 1.0f, 0.0f))
    {
        o.facing = PARTICLE_ORIENTED;
        o.axis = normal;
    }

    [ParticleNode("Look/Soft Edges")]
    [Tooltip("Fades in front of surfaces")]
    public void soft_edges(inout ParticleLook o, [Tooltip("Metres in front of one")] float distance = 0.1f)
    { o.softness = distance; }

    // values

    [ParticleNode("Values/Over Life")]
    [Tooltip("From one number at its birth to the other at its death")]
    public float over_life(Particle p, float birth, float death = 1.0f) { return lerp(birth, death, particle_age(p)); }

    [ParticleNode("Values/Colour over Life")]
    [Tooltip("From one colour at its birth to the other at its death")]
    public float4 color_over_life(Particle p, [Color] float4 birth = float4(1.0f, 1.0f, 1.0f, 1.0f),
                                  [Color] float4 death = float4(1.0f, 1.0f, 1.0f, 0.0f))
    { return lerp(birth, death, particle_age(p)); }

    [ParticleNode("Values/Curve over Life")]
    [Tooltip("The curve's value, from its birth at 0 to its death at 1")]
    public float curve_over_life(Particle p, Curve curve) { return curve.at(particle_age(p)); }

    [ParticleNode("Values/Gradient over Life")]
    [Tooltip("The gradient's colour, from its birth at 0 to its death at 1")]
    public float4 gradient_over_life(Particle p, Gradient gradient) { return gradient.at(particle_age(p)); }

    [ParticleNode("Values/Random")]
    [Tooltip("A number between the two, each particle its own for life")]
    public float random_number(Particle p, [Salt] uint salt, float least, float most = 1.0f)
    { return lerp(least, most, particle_random(p, salt)); }

    [ParticleNode("Values/Random Colour")]
    [Tooltip("A colour between the two, each particle its own for life")]
    public float4 random_color(Particle p, [Salt] uint salt, [Color] float4 a = float4(1.0f, 1.0f, 1.0f, 1.0f),
                               [Color] float4 b = float4(0.5f, 0.5f, 0.5f, 1.0f))
    { return lerp(a, b, particle_random(p, salt)); }

    [ParticleNode("Values/Age")]
    [Tooltip("Of its life, 0 at its birth, 1 at its death; and in seconds")]
    public void age(Particle p, out float share, out float seconds)
    {
        share = particle_age(p);
        seconds = p.age;
    }

    [ParticleNode("Values/Motion")]
    [Tooltip("Where it is, its way per second, its speed")]
    public void motion(Particle p, out float3 position, out float3 velocity, out float speed)
    {
        position = p.position;
        velocity = p.velocity;
        speed = length(p.velocity);
    }

    [ParticleNode("Values/Number")]
    [Tooltip("What Set Number gave it")]
    public float number(Particle p) { return p.custom; }

    [ParticleNode("Values/Time")]
    [Tooltip("Seconds the world's particles have played")]
    public float seconds(ParticleFrame f) { return f.time; }
}
