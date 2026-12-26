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
    [Tooltip("Leaves away from the source's middle, from the middle itself in every direction")]
    public void outward(inout Particle p, inout ParticleRandom random,
                        [Tooltip("Metres per second")] float speed_min = 1.0f,
                        [Tooltip("Metres per second")] float speed_max = 1.0f)
    {
        const float d = length(p.position);
        float3 away = p.position / max(d, 1e-6f);
        if (d <= 1e-6f) { away = random.direction(); }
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

    [ParticleNode("Particle/Stay around the Camera")]
    [Tooltip("What leaves a box around the camera comes back in at its other side: rain, snow, dust in the air. For many "
             "particles in few cubic metres, wherever the camera goes")]
    public void around_camera(inout Particle p, ParticleFrame f,
                              [Tooltip("Metres from side to side")] float3 size = float3(10.0f, 10.0f, 10.0f))
    {
        const float3 s = max(size, 1e-3f);
        p.position -= s * round((p.position - f.camera) / s);
    }

    [ParticleNode("Forces/Force Fields")]
    [Tooltip("Carried along by the scene's force fields: wind, whirls, what moves through")]
    public void force_fields(inout Particle p, ParticleFrame f,
                             [Tooltip("How fast it takes on the air's speed: 1 a leaf, 10 smoke")] float follow = 3.0f)
    {
        float share;
        const float3 air = particle_air(p, f, share);
        p.velocity += (air - p.velocity) * (1.0f - exp(-max(follow, 0.0f) * share * f.dt));
    }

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

    // Update: what the scene's surfaces do, wherever in the list; the last of them counts

    [ParticleNode("Surfaces/Bounce")]
    [Tooltip("Bounces off the scene's surfaces until it rests on one or slides along it")]
    public void bounce(inout ParticleSurfaces s,
                       [Range(0.0, 1.0)][Tooltip("The share of its speed it leaves the surface with; 0: it only slides")]
                       float bounce = 0.4f,
                       [Range(0.0, 1.0)][Tooltip("How much a surface holds it back: 0 ice, 1 rubber")] float friction = 0.3f,
                       [Range(0.0, 1.0)][Tooltip("The share of its life a hit costs")] float life_lost = 0.0f,
                       [Tooltip("Metres its middle keeps from a surface")] float radius = 0.02f)
    {
        s.on_hit = PARTICLE_BOUNCE;
        s.radius = radius;
        s.bounce = bounce;
        s.friction = friction;
        s.life_lost = life_lost;
    }

    [ParticleNode("Surfaces/Stick")]
    [Tooltip("Stays where it hits a surface, moves along with it and falls once it is gone")]
    public void stick(inout ParticleSurfaces s, [Tooltip("Metres its middle keeps from a surface")] float radius = 0.02f)
    {
        s.on_hit = PARTICLE_STICK;
        s.radius = radius;
    }

    [ParticleNode("Surfaces/Die")]
    [Tooltip("Ends at the first surface it hits: rain, sparks")]
    public void die(inout ParticleSurfaces s, [Tooltip("Metres its middle keeps from a surface")] float radius = 0.02f)
    {
        s.on_hit = PARTICLE_DIE;
        s.radius = radius;
    }

    [ParticleNode("Particle/Spin")]
    [Tooltip("Turns either way, each at its own pace")]
    public void spin(inout Particle p, ParticleFrame f, [Salt] uint salt,
                     [Tooltip("Degrees a second at most")] float speed = 45.0f)
    { p.rotation += radians(speed) * (particle_random(p, salt) * 2.0f - 1.0f) * f.dt; }

    // Start Others: what the emitters linked to it bear, their steps of Spawn as if the particle were their source

    [ParticleNode("Start/On Hit")]
    [Tooltip("Each time it hits a surface: their Burst, up away from the surface. Update needs Bounce, Stick or Die")]
    public void start_on_hit(ParticleHit hit, inout ParticleStart o,
                             [Range(0.0, 1.0)][Tooltip("The share of their Burst")] float amount = 1.0f,
                             [Tooltip("Metres per second into the surface: slower hits start fewer; 0: all alike")]
                             float full_speed = 0.0f,
                             [Range(0.0, 1.0)][Tooltip("The share of its speed they start with")]
                             float keep_speed = 0.0f,
                             [Tooltip("Their up is the way it goes on instead")] bool along_motion = false)
    {
        o.amount = amount * (full_speed > 0.0f ? saturate(hit.speed / full_speed) : 1.0f);
        o.speed = keep_speed;
        o.along_motion = along_motion;
    }

    [ParticleNode("Start/On Death")]
    [Tooltip("As its life ends, by its age or a surface: their Burst")]
    public void start_on_death(ParticleEnd end, inout ParticleStart o,
                               [Range(0.0, 1.0)][Tooltip("The share of their Burst")] float amount = 1.0f,
                               [Range(0.0, 1.0)][Tooltip("The share of its speed they start with")]
                               float keep_speed = 0.0f,
                               [Tooltip("Their up is the way it went; off: away from the surface it is on, else the "
                                        "world's up")] bool along_motion = false)
    {
        o.amount = amount;
        o.speed = keep_speed;
        o.along_motion = along_motion;
    }

    [ParticleNode("Start/While Alive")]
    [Tooltip("As long as it lives, along its way: their Rate for each particle. Smoke behind a spark")]
    public void start_alive(inout ParticleStart o,
                            [Range(0.0, 1.0)][Tooltip("The share of their Rate")] float amount = 1.0f,
                            [Range(0.0, 1.0)][Tooltip("The share of its speed they start with")] float keep_speed = 0.0f,
                            [Tooltip("Their up is the way it goes; off: away from the surface it is on, else the "
                                     "world's up")] bool along_motion = false)
    {
        o.amount = amount;
        o.speed = keep_speed;
        o.along_motion = along_motion;
    }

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

    [ParticleNode("Look/Fade with Distance")]
    [Tooltip("Covers and glows less the farther it is from the camera; the other way round when it ends before it begins")]
    public void fade_with_distance(Particle p, inout ParticleLook o, ParticleFrame f,
                                   [Tooltip("Metres from the camera")] float begin = 4.0f,
                                   [Tooltip("Metres from the camera: gone")] float end = 5.0f)
    {
        const float over = end - begin;
        const float left = saturate((end - distance(p.position, f.camera)) / (abs(over) < 1e-4f ? 1e-4f : over));
        o.opacity *= left;
        o.emission *= left;
    }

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

    // Pixel: the sprite's texture is there already, or the soft dot

    void set_shape(ParticlePixelInput s, inout ParticlePixel o, float inside)
    {
        o.color = s.color;
        o.opacity = s.opacity * inside;
        o.emission = s.emission * inside;
        o.shape = inside;
    }

    [ParticleNode("Pixel/Square")]
    [Tooltip("The whole sprite in place of the texture")]
    public void square(ParticlePixelInput s, inout ParticlePixel o) { set_shape(s, o, 1.0f); }

    [ParticleNode("Pixel/Disc")]
    [Tooltip("A disc in place of the texture, sharp at any size")]
    public void disc(ParticlePixelInput s, inout ParticlePixel o,
                     [Range(0.0, 1.0)][Tooltip("The share of it its edge fades over")] float softness = 0.0f)
    {
        const float r = length(s.uv * 2.0f - 1.0f);
        set_shape(s, o, saturate((1.0f - r) / max(max(fwidth(r), softness), 1e-5f)));
    }

    [ParticleNode("Pixel/Ring")]
    [Tooltip("A ring in place of the texture, sharp at any size")]
    public void ring(ParticlePixelInput s, inout ParticlePixel o,
                     [Range(0.0, 1.0)][Tooltip("The share of it that is the hole")] float hole = 0.8f,
                     [Range(0.0, 1.0)][Tooltip("The share of it its edges fade over")] float softness = 0.0f)
    {
        const float r = length(s.uv * 2.0f - 1.0f);
        const float w = max(max(fwidth(r), softness), 1e-5f);
        set_shape(s, o, saturate((1.0f - r) / w) * (hole > 0.0f ? saturate((r - hole) / w + 0.5f) : 1.0f));
    }

    [ParticleNode("Pixel/Texture Layer")]
    [Tooltip("Times another texture, repeated and moving: fire, energy, wisps")]
    public void texture_layer(ParticlePixelInput s, inout ParticlePixel o, ParticleFrame f,
                              [Texture] uint texture = PARTICLE_NO_TEXTURE,
                              [Tooltip("Times across the sprite")] float2 tiles = float2(1.0f, 1.0f),
                              [Tooltip("Of itself a second, y down")] float2 scroll = float2(0.0f, 0.0f),
                              [Range(0.0, 1.0)] float strength = 1.0f,
                              [Tooltip("Another part of it for each particle")] bool vary = true)
    {
        if (texture == PARTICLE_NO_TEXTURE) { return; }
        const float2 from = vary ? float2(s.random, frac(s.random * 61.0f)) : float2(0.0f, 0.0f);
        const float4 t = getTexture(texture).Sample(getSampler(SAMPLER_LINEAR_REPEAT),
                                                    s.uv * tiles + from - scroll * f.time);
        const float4 c = 1.0f + (t - 1.0f) * strength;
        o.color *= c.rgb;
        o.opacity *= c.a;
        o.emission *= c.rgb * c.a;
        o.shape *= c.a;
    }

    [ParticleNode("Pixel/Dissolve")]
    [Tooltip("Eaten away in patches, their edges may glow")]
    public void dissolve(ParticlePixelInput s, inout ParticlePixel o,
                         [Range(0.0, 1.0)][Tooltip("0: whole, 1: gone; link Age to it for over its life")]
                         float amount = 0.5f,
                         [Tooltip("The share of the sprite a patch is wide")] float size = 0.25f,
                         [Range(0.0, 1.0)][Tooltip("How wide a patch's edge is")] float edge = 0.1f,
                         [Color] float3 edge_color = float3(1.0f, 0.4f, 0.1f), [Tooltip("Nits")] float edge_nits = 0.0f)
    {
        const float n = particle_noise(float3(s.uv / max(size, 1e-3f), s.random * 251.0f), 3u);
        const float w = max(edge, 1e-3f);
        const float left = n - amount * (1.0f + w) + w;
        const float whole = saturate(left / w);
        o.emission = o.emission * whole + edge_color * (edge_nits * o.shape * 4.0f * whole * (1.0f - whole));
        o.opacity *= whole;
        o.shape *= whole;
    }

    [ParticleNode("Pixel/Normal Map")]
    [Tooltip("What the light sees in place of a ball; a flipbook's frames go with the texture's")]
    public void normal_map(ParticlePixelInput s, inout ParticlePixel o, [Texture] uint texture = PARTICLE_NO_TEXTURE,
                           float strength = 1.0f)
    {
        if (texture == PARTICLE_NO_TEXTURE) { return; }
        const float3 n = decode_normal_map(particle_sample(s, texture));
        o.normal = normalize(float3(n.xy * strength, max(n.z, 1e-3f)));
    }

    [ParticleNode("Pixel/Set Colour")]
    [Tooltip("Of the light it scatters, within the shape; alpha is how much it covers")]
    public void set_pixel(inout ParticlePixel o, [Color] float4 color = float4(1.0f, 1.0f, 1.0f, 1.0f))
    {
        o.color = color.rgb;
        o.opacity = color.a * o.shape;
    }

    [ParticleNode("Pixel/Fade")]
    [Tooltip("Times this, its cover, its light and its shape: noise or a curve cuts it out")]
    public void fade_pixel(inout ParticlePixel o, [Range(0.0, 1.0)] float by = 0.5f)
    {
        o.opacity *= by;
        o.emission *= by;
        o.shape *= by;
    }

    [ParticleNode("Pixel/Glow")]
    [Tooltip("Adds light of its own, within the shape")]
    public void glow_pixel(inout ParticlePixel o, [Color] float3 color = float3(1.0f, 1.0f, 1.0f),
                           [Tooltip("Nits")] float nits = 1000.0f)
    { o.emission += color * (nits * o.shape); }

    // values in Pixel only

    [ParticleNode("Sprite/Position")]
    [Tooltip("Where on the sprite: from its left top corner to the right bottom one; 0 in the middle to 1 at the edge; "
             "around the middle, 0 to 1 from the top clockwise")]
    public void sprite_position(ParticlePixelInput s, out float2 uv, out float from_middle, out float around)
    {
        const float2 q = s.uv * 2.0f - 1.0f;
        uv = s.uv;
        from_middle = length(q);
        around = frac(atan2(q.x, -q.y) / 6.2831853f + 1.0f);
    }

    [ParticleNode("Sprite/Texture")]
    [Tooltip("A texture's colour at this pixel")]
    public void sprite_texture(ParticlePixelInput s, out float4 color, out float alpha,
                               [Texture] uint texture = PARTICLE_NO_TEXTURE,
                               [Tooltip("Times across the sprite")] float2 tiles = float2(1.0f, 1.0f),
                               [Tooltip("Of itself, y down")] float2 offset = float2(0.0f, 0.0f))
    {
        color = 1.0f;
        if (texture != PARTICLE_NO_TEXTURE)
        {
            color = getTexture(texture).Sample(getSampler(SAMPLER_LINEAR_REPEAT), s.uv * tiles + offset);
        }
        alpha = color.a;
    }

    [ParticleNode("Sprite/Noise")]
    [Tooltip("Smooth hills and valleys from 0 to 1, each particle its own")]
    public float sprite_noise(ParticlePixelInput s, ParticleFrame f,
                              [Tooltip("The share of the sprite one is wide")] float size = 0.25f,
                              [Tooltip("How often a second they change")] float speed = 0.0f,
                              [Range(1.0, 4.0)][Tooltip("Finer ones on top")] uint detail = 2u)
    { return particle_noise(float3(s.uv / max(size, 1e-3f), s.random * 251.0f + speed * f.time), detail); }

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

    [ParticleNode("Values/Air")]
    [Tooltip("The air's speed where it is, by the scene's force fields, and how much of it there is: 0 outside of them, 1 "
             "well inside")]
    public void air(Particle p, ParticleFrame f, out float3 velocity, out float share)
    { velocity = particle_air(p, f, share); }

    [ParticleNode("Values/Surface")]
    [Tooltip("How often it hit one, whether it rests, slides or sticks on one now, and which way the last one faces: up "
             "before the first. Needs a step of Surfaces in Update")]
    public void surface(Particle p, ParticleFrame f, out uint hits, out bool on_one, out float3 normal)
    {
        hits = particle_hits(p);
        on_one = particle_on_surface(p);
        normal = particle_surface_normal(p, f);
    }

    [ParticleNode("Values/Hit Speed")]
    [Tooltip("Metres per second into the surface it just hit, 0: it hit none. For Start Others")]
    public float hit_speed(ParticleHit hit) { return hit.speed; }

    [ParticleNode("Values/Distance to the Camera")]
    [Tooltip("Metres")]
    public float camera_distance(Particle p, ParticleFrame f) { return distance(p.position, f.camera); }

    [ParticleNode("Values/Number")]
    [Tooltip("What Set Number gave it")]
    public float number(Particle p) { return p.custom; }

    [ParticleNode("Values/Time")]
    [Tooltip("Seconds the world's particles have played")]
    public float seconds(ParticleFrame f) { return f.time; }
}