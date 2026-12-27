# tau-engine

## Libs

* tinygltf v2.9.7
* VMA v3.4.0
* ImGui v1.92.8
* meshoptimizer v1.2
* JoltPhysics v5.6.0
* fmt v12.2.0
* stb_image v2.30
* stb_image_resize2 v2.18
* stb_image_write v1.16
* stb_vorbis v1.25
* stb_truetype v1.28
* msdfgen v1.13.1 (core)
* dr_mp3 v0.7.5
* dr_wav v0.14.7
* nlohmann::json v3.12.0
* entt v3.16.0
* volk 1.4.335
* vulkan-headers 1.4.335
* libktx v4.4.2
* SDL 3.4.22 (patched, lib/SDL3/patches)
* slang v2026.19
* tracy v0.13.1
* renderdoc_app.h (RenderDoc in-application API 1.7)

## Building

This project uses [xmake](https://xmake.io).

Build modes (`-m`): `debug` (default), `release`, `releasedbg`.

**Toolchain** (`--toolchain`): Linux defaults to `clang` (also `gcc`). Windows
defaults to `clang-cl` (also `msvc`). Pick one with `xmake f --toolchain=gcc`
/ `xmake f --toolchain=msvc`.

`--toolchain=tau` is the engine folder's own: `toolchain/<platform>/` (git-ignored),
filled once from the pinned manifest `xmake/toolchain.json` (URLs, versions, SHA-256):

```bash
scripts/tau toolchain fetch --accept-license    # Windows: xmake, LLVM, Microsoft's C++ library + SDK, the VC++ runtime
scripts/tau toolchain status
scripts/tau toolchain fetch --platform=windows --accept-license   # on Linux: the SDK + runtime for cross builds
```

On Windows nothing has to be installed (no Visual Studio, LLVM or xmake; Microsoft's
part comes through [xwin](https://github.com/Jake-Shadle/xwin), `--accept-license`
accepts its license). On Linux it fetches xmake and LLVM; the system headers and
libstdc++ are the distribution's. A manifest change fetches the changed parts again. Games build
with the toolchain their engine was built with (`toolchain.txt` beside the engine's
binaries); the editor and `scripts/tau` use the engine folder's xmake when there is one.
When the editor builds a game and that toolchain is missing or out of date, it offers the
download (on Windows its button accepts Microsoft's license) and builds after it.

### Engine

```bash
xmake f -m debug          # configure
xmake                     # engine + cooker + editor + runtime; engine assets cook automatically
xmake run tau-editor      # launch the editor
```

The static engine is only needed for standalone game builds, so it is skipped by
a normal build:

```bash
xmake build tau-engine-static
```

Tracy profiling is off by default:

```bash
xmake f -m releasedbg --profiling=y
xmake
```

The main loop's stages show as zones named like the runner's `--timings` CPU rows. Use a
Tracy 0.13.1 viewer or `tracy-capture -o run.tracy` (the client's protocol version).

Cooked shaders carry no debug info in Release builds (it is most of their bytes; the code is
the same either way). For shader source in RenderDoc, Nsight or GPU-assisted validation, keep it:

```bash
xmake f -m release --shader_debug_info=y
xmake
```

A Debug build always keeps it. Switching recooks every shader once.

The area lights' LTC table and the environment BRDF (`src/tau/render/ltc_data.h`) are fitted to
`tau_brdf.slang`'s GGX. Only after changing that BRDF, refit them (about a minute):

```bash
xmake build tau-ltc-fit && xmake run tau-ltc-fit
```

### Game project

A project builds with the engine that configured it. Opening it in the editor
configures it with that editor's engine. From a terminal, use the `tau` script of
the engine you want (`scripts/tau`, `scripts\tau.cmd` on Windows):

**Bash:**
```bash
/path/to/tau-engine/scripts/tau configure   # once, records the engine in .xmake
xmake                                       # -> bin/<game>.so; game assets cook to .tau/game
```

**Windows:**
```bat
C:\path\to\tau-engine\scripts\tau configure
xmake                     # -> bin\<game>.dll
```

`tau build` configures and builds, `tau open` opens the project in that engine's
editor, anything else goes to xmake. Options after `configure` or `build` go to
`xmake f` (`tau build -m release --standalone=y`); the mode defaults to the
editor's.

The game library, the standalone binary and `tau package` are all named after the
`.tauproject`'s `project_name`, whatever the xmake target is called.

The `.tauproject` names the engine version the project is made for
(`"engine": { "version": "0.1" }`), never a path. The editor opens projects of its
own version and offers to update older ones; builds check the same.

To build with an engine that ships with the project, such as a submodule, change
the engine line in the project's `xmake.lua` to
`get_config("tau_engine_dir") or path.join(os.scriptdir(), "tau-engine")`.

Open the project in the editor to run it. The editor loads the game library at
runtime and hot-reloads it whenever you rebuild, so `xmake` in the game project
is the whole edit loop.

The editor reloads the library in Edit mode. A build that finishes during Play
waits until you press Stop, or, with *Replay on reload* checked, stops Play,
reloads and starts Play again. A reload rebuilds the world from the scene, so it
keeps exactly what saving the scene keeps:

* **Reflect what should survive** with `TAU_REFLECT`. Data without it is lost
  on a reload, the same as on save and load.
* **Declare what points at your code.** Systems (`TAU_SYSTEM`), input actions
  (`TAU_ACTION`), render features (`TAU_RENDER_FEATURE`) and asset roots
  (`TAU_ASSET_ROOTS`) belong to the library: a reload removes the old code's
  and brings the new code's, with no registration call. `TAU_ON_PLAY()` and
  `TAU_ON_STOP()` run when Play starts and stops; set up game state and
  per-world settings there.

A game is its reflected types, its systems, its actions and these hooks,
nothing else. Per
frame logic goes in systems, declared with `TAU_SYSTEM` after the function;
they belong to the library, so a reload brings the new code's without any
registration call. Systems run only during Play, in one of three stages:

* `FIXED`: every fixed step, before the physics step, at the project's rate
  (**Project Settings > Runtime**, 60 Hz by default; a change applies at the next
  Play): `world.fixed_dt()` seconds each.
* `UPDATE`: every frame, before animation and the transform update; coroutines
  (below) go on right after its systems.
* `LATE`: every frame, after the transform update (camera rigs, attachments);
  what it moves is shown the same frame.

Within a stage they run in declaration order unless `.after` / `.before` say
otherwise. The `tick_t` carries game time: `dt` is the frame's delta, clamped
to 0.25 s and scaled by `world.set_time_scale()` (0 pauses), `real_dt` the
wall clock's (in `FIXED` the step's share of it).

```cpp
#include "tau/game.h"

static void update_player(tau::world_t& world, const tau::tick_t& tick) { /* move by speed * tick.dt */ }
TAU_SYSTEM(update_player, UPDATE);

static void follow_camera(tau::world_t& world, const tau::tick_t& tick) { /* ... */ }
TAU_SYSTEM(follow_camera, LATE);

TAU_ON_PLAY() { score = 0; }
```

### Input

Actions are declared once, with their default bindings, and polled in
systems. Bindings are physical keys (W stays in place on any keyboard layout),
mouse buttons, mouse motion and scroll, and a gamepad's buttons, sticks and
triggers (by position: `SOUTH` is A or Cross); each adds its scale to the
action's value, so WASD is four bindings of one `AXIS_2D` action.

```cpp
#include "tau/input.h"

using namespace tau::input;
TAU_ACTION(jump, BUTTON, .bindings = {key_e::SPACE, pad_button_e::SOUTH});
TAU_ACTION(move, AXIS_2D, .bindings = {{key_e::W, {0, 1}}, {key_e::S, {0, -1}}, {key_e::A, {-1, 0}}, {key_e::D, {1, 0}}, stick_e::LEFT});
TAU_ACTION(look, MOTION_2D, .bindings = {binding_t::mouse({0.1f, 0.1f}), {stick_e::RIGHT, {200, 120}}}); // degrees

static void move_player(tau::world_t& world, const tau::tick_t& tick)
{
    const tau::vec2 m = value_2d(world, move); // length at most 1
    if (pressed(world, jump)) { /* ... */ }
}
TAU_SYSTEM(move_player, FIXED);
```

The kind says what the value means:

* `BUTTON`: `pressed` / `held` / `released`. A trigger or a stick's way works
  too (`{pad_axis_e::LEFT_Y, {-1, 0}}`: the left stick down).
* `AXIS` / `AXIS_2D`: how far keys, sticks and triggers are pushed, at most 1.
* `MOTION` / `MOTION_2D`: how far to move since the last poll. The mouse adds
  the pixels it moved, a stick or key its scale per second, so a camera turns
  the same at any frame rate and with either device. Every source is + right
  and + up.

Polls answer only while the world simulates, never in Edit mode. In `FIXED`
a press reaches exactly one fixed step, whether the frame ran none or two;
the other stages see the frame's. A press and release within one frame count
as both. While the time scale is 0 no step runs, and what is pressed in that
time never reaches `FIXED`.

Actions that go together share a set, switched on and off as one:

```cpp
inline constexpr action_set_t GAMEPLAY{"gameplay"}, MENU{"menu"};
TAU_ACTION(open_menu, BUTTON, .set = GAMEPLAY, .bindings = {key_e::ESCAPE, pad_button_e::START});
TAU_ACTION(close_menu, BUTTON, .set = MENU, .bindings = {key_e::ESCAPE, pad_button_e::START});

set_enabled(GAMEPLAY, false);
set_enabled(MENU, true); // sees only what happens from now on: the same Escape does not close it again
```

All pads drive the same actions. `input::settings()` holds the player's
sensitivities and each stick's dead zone and curve, `last_device()` says which
prompts to show, `rumble(world, low, high, seconds)` shakes the pad used last,
and `pad_count()` tells when one was unplugged.

Rebinding is yours to build; the engine gives the parts:
`input::actions()` lists every action with its bindings and defaults,
`first_pressed(world)` captures the next key, button, stick or scroll notch,
`set_bindings` / `reset_bindings` change them, and `display_name(binding)`
labels a key in the player's keyboard layout and a pad button as the player's
pad does. `options::save()` keeps the changes ("Options" below).

Mouse look holds the pointer: `input::set_cursor(cursor_e::LOCKED)` (or
`HIDDEN`, `NORMAL`) states what the game wants, and the host applies it while
the game has the input (`input::has_focus()`): in a build while its window is
focused, in the editor while its game tab is. Play focuses the tab; Escape
(the game still sees it) or a click outside gives the input back to the editor,
a click in the tab takes it again. An Escape that opens a modal document, a pause
menu, leaves the input with the game. Every Play starts `NORMAL`.

### Coroutines

What takes several frames, such as a door that stays open for a while, reads top
to bottom as a coroutine, with a `co_await` where it waits:

```cpp
#include "tau/coroutine.h"

static tau::co::task_t open_for(tau::entity_ref_t door, f32 time)
{
    using namespace tau;
    co_await tween::to<&transform_t::local_position>(*door.world, door.id, {3, 0, 0}, 0.3f);
    co_await co::seconds(time);
    co_await co::until([=] { return !blocked(door); });
    co_await tween::to<&transform_t::local_position>(*door.world, door.id, {0, 0, 0}, 0.3f);
}

// in a system, a hook or another coroutine, during Play
tau::co::handle_t opened = tau::co::start(door, open_for(door, 4.0f));
```

It first runs after this frame's `UPDATE` systems, never inside `start`, and
goes on there in the frame its wait ends.

* **Waits**: `next_frame()` and `next_step()` (inside the next fixed step,
  before physics) return the `tick_t`. `seconds(t)` is game time,
  `real_seconds(t)` goes on while the game is paused. `until(condition)` checks
  once a frame, `until(condition, t)` is false when the time ran out first.
  `loaded(asset)` and `loaded(scene)` are false when it failed, and `job(fn)`
  runs `fn` on a worker thread and returns its result. A tween, another
  coroutine and the handle of a started one are awaited as they are.
* **No drift**: a timed wait starts where the last one was due, so a loop of
  `seconds(0.1f)` runs ten times a second at any frame rate, several times in a
  long frame (at most one second is caught up). A wait under 0.1 ms takes a
  frame.
* **Owners**: `start(entity, ...)` ends it with the entity and pauses it while
  the entity is off, a timed wait keeping what was left (`{.run_while_off =
  true}` lets it go on). `start(world, ...)` goes on across scene changes. Stop
  ends them all, `cancel(world, handle)` one of them: its locals are destroyed,
  so what has to be undone belongs in a destructor.
* **Keep values and `entity_ref_t` across a wait**, and get a component again
  after it: a reference to one may be gone. A coroutine is therefore a free
  function whose parameters are values; references and lambdas don't compile.
* What a `job` captures is copied and must not point into the world: a cancelled
  coroutine's job still runs to its end. An asset only a coroutine holds needs an
  `assets::pin` to stay loaded across a scene change.

### Save data

A save is a struct of your own. Register it with a version, then store and load
it under a slot name:

```cpp
#include "tau/save.h"

struct progress_t { std::string level; float best = 0.0f; std::vector<std::string> items; };

TAU_REFLECT()
{
    save_type<progress_t>(types, version(1))
        .field<&progress_t::level>().field<&progress_t::best>().field<&progress_t::items>();
}

tau::save::store("slot-1", progress);                // returns at once, a worker writes the file
if (ok(tau::save::load("slot-1", progress))) { /* ... */ }
for (const tau::save::slot_t& slot : tau::save::slots()) { /* name, time, size: a load menu */ }
```

* **A crash or power cut never costs a save**: the new file is on the disk before
  it replaces the old one, which stays beside it as `.bak`. `load` falls back to
  that and says `BACKUP`; its other answers are `LOADED`, `MISSING`, `DAMAGED` and
  `NEWER` (a later version of the game wrote it). Unless it loaded, your value is
  untouched.
* **Changing the struct**: a new field gets its default from an old save, a dropped
  one is ignored, a renamed one keeps loading with `id("old_name")`. For anything
  else raise the version and add `migration<&fn>`: `void fn(nlohmann::json&
  fields, u32 from)` changes the saved fields before they are read.
* **Knowing when it is written**: `store` returns a `write_t`, and `state(write)`
  is `PENDING`, `DONE` or `FAILED` (a full disk). `busy()` drives a "saving" icon.
  A load right after a store already sees it.
* No entity fields: a save lives in no world. Keep an entity's guid instead.
* **Your own format**: `write_file("user://my.dat", bytes)`, `read_file` and
  `read_backup` give any bytes the same safety; `encode` / `decode` turn a
  `save_type` into text and back.

`user://` is the game's own folder: in the player's home for a shipped game, in the
project's `.tau/user` when it runs from the project (the editor, `tau-runtime`), so
testing never touches your own saves of the shipped game. A `tau-runner` run
starts with an empty one; `--user-dir=PATH` names a folder to keep.

### Options

What the player sets goes into one file, `user://options.json`: the graphics
settings, the changed bindings, the input settings, the volumes and structs of your
own.

```cpp
#include "tau/options.h"

struct view_options_t { float fov = 65.0f; bool head_bob = true; };

TAU_REFLECT()
{
    options_type<view_options_t>(types)
        .field<&view_options_t::fov>(range(40.0, 110.0)).field<&view_options_t::head_bob>();
}

camera.fov_deg = tau::options::get<view_options_t>().fov;   // a few ns, read it where you need it

view_options_t o = tau::options::get<view_options_t>();     // your menu
o.fov = 90.0f;
tau::options::set(o);                                       // at once, held to the field's range
tau::options::save();                                       // when the menu closes: writes only a change
```

The file is loaded before the first frame. It holds only what differs from the
defaults, so a default you change later reaches every player who never touched
it. Defaults of your own for the engine's input settings go in through
`input::set_default_settings` in `TAU_ON_PLAY`.

In the editor every Play starts from the file, as the game does: what was not
saved is gone. The graphics stay the editor's own there.

### Sound

A `.wav`, `.mp3` or `.ogg` (Vorbis) in `assets/` is a sound asset, with one or two
channels at any rate:

```cpp
#include "tau/assets/sound.h"
#include "tau/audio/audio.h"
namespace audio = tau::audio;

audio::play(jump);                                                  // an asset_t<sound_t>, once
audio::play(jump, {.volume = 0.6f, .pitch = 1.1f});
music = audio::play(calm, {.bus = "Music", .loop = true, .fade_in = 2.0f});
music = audio::crossfade(music, chase, 1.5f, {.bus = "Music", .loop = true});
audio::stop(music, 0.5f);                                           // fades out
audio::play(hit, {.at = contact.point, .range = 30.0f});            // in the world
audio::play(engine, {.loop = true, .at = car});                     // follows an entity, ends with it

co_await tau::co::until([&] { return !audio::is_playing(line); });  // a coroutine waits for a line's end
```

* **A thread of its own mixes**, so a long frame or a loading level never cuts a
  sound. What one frame starts is heard together. Every call is for the game's
  thread.
* **Handles go stale by themselves**: once a sound ended, calls on its `voice_t` do
  nothing. A sound still loading starts when it is there, and one that plays keeps
  its samples through an unload or a reload. Sounds go on across scene loads, until
  they end or Play stops.
* **Buses** are named in the project's **audio mixer**, a data asset (New > Data > Audio
  Mixer, then "Use in This Project" in its inspector or `audio_mixer` in Project
  Settings). A bus goes into another one or into `audio::MASTER`, and the volume, pitch
  and pause of those above it count for it too. "Stops With the Game" holds it at a time
  scale of 0, "Gives Way" lets its quietest sounds go when there are too many. Edits are
  heard at once, in Play too. A new mixer, like a project without one, has only the
  master, which never stops with the game. A sound without a bus, or with one the mixer
  does not have (a warning), plays on its "Default Bus", a control of a UI on its
  "UI Sounds"; both are the master until you pick another.
* **Volumes** multiply: the mixer's, the game's (`set_volume("Music", 0.3f, 0.5f)` under
  a voice, with `set_pitch` and `set_paused` as new at every Play) and the player's, the
  options struct `audio_settings_t`: a slider from 0 to 1 per bus, squared, as sliders
  should feel (`settings.set_volume("Music", 0.5f)`).
* **Places**: a sound with `at` is heard from the active camera: at full volume up to
  `radius`, half as much (6 dB) at each doubling from there, silent from `range`. It
  moves between the ears without ever leaving one of them, and inside its radius it is
  all around. `audio_listener_t` on an entity hears from there instead (the player
  under a camera high above); left and right stay the camera's.
* **View links**: a sound also reaches the listener through every `view_link_t`, up to
  two in a row: from where it would be seen, as loud as that way is long. Beside the
  opening it bends around the edge and gets quieter by the detour (6 dB for a metre).
  Stepping through changes nothing: what came through the link is then heard directly.
  What lies behind a link's surface is heard around it. Walls do not muffle anything yet.
  `sounds` off makes a link a screen, only to be seen through.
* **1024 sounds, 128 of them mixed**: one out of range costs next to nothing and is
  where it would have been when it comes back (a long mp3 or ogg loop where it was).
  Past 128 the quietest on buses that give way do the same. Too many loud ones
  are held under the limit instead of clipping.
* **Import settings** (the `.meta`): `storage` keeps an mp3 or ogg as it is or
  decodes it at the cook. The default decodes up to 10 seconds (no work to play,
  96 KB per second and channel) and keeps longer ones compressed in memory, decoded
  while they play. A wav is always decoded, so ship music as ogg or mp3. `mono` makes one channel
  of two, `gain` levels a file in dB.
* **In the background** sounds go on; `audio_settings_t::in_background` off silences
  the game while another window has the focus.
* **Without a device** (headless, `tau-runner`) the engine mixes by the frame clock
  and nothing is heard. `tau-runner --audio=out.wav` writes what a run would have
  played, the same on every run.

A sound that belongs to a thing in the scene is an `audio_source_t`
(`tau/components/audio.h`): a humming lamp, a radio. It plays while `playing` is set,
from the start of Play when it was saved so, and its fields may change while it plays.
One without `loop` clears `playing` at its end. `audio::voice_of(entity)` is its voice.

```cpp
radio.get<tau::audio_source_t>().playing = !radio.get<tau::audio_source_t>().playing;
```

In the editor a double click on a sound plays it, and its inspector plays it over its
waveform. Dropped into the view or onto an entity it becomes a source. **Listen** on a
source plays it in Edit from the scene view's camera, with its fields as you change
them; **Sounds** in the Gizmos menu shows how far each one is heard, and the button
beside Play mutes the editor.

### Particles

Smoke, dust and sparks are sprites that live on the GPU: what bears them is on the CPU, nothing
comes back, so they raise no events. Two things make them:

* **An effect**, a data asset (**New > Data > Particle Effect**: empty, or a copy of the engine's
  smoke, sparks or dust), lists emitters that play together. Each says how many are born a second or
  at once, how long they live, when it starts and ends, and in steps what its particles do. It may
  hold other effects too.
* **A Particle Source** (`particle_source_t`) plays an effect from its entity in Play, +Y its up.

In Edit the selected sources play, and those below a selected entity, and every source of an effect
that is selected in Assets or open as a graph: whatever their `playing`, as their fields and the
effect are edited, one that ends over and over. The Inspector has **Restart** and pause; nothing of
it is saved.

A source's fields may change while it plays: `playing` starts and stops it (what lives plays
out), `amount` scales its rates and bursts. One that comes to its end sets `playing` to false.
What only happens once needs no entity:

```cpp
#include "tau/particles/particles.h"

particles::burst(world, splinters, {.at = hit.point, .up = hit.normal}); // a data_ref_t<particle_effect_t>
```

A burst's `.velocity` is what its particles start with on top of the graph's own (a runner's landing: the
dust goes along with them); `.amount` scales how many there are.

An effect's **exposed values** are what a source, a burst or an effect around it may change, by name:

```cpp
particles::set(source, "heat", 0.7f);                                     // the particle_source_t, from the next frame on
particles::set(source, "tint", vec4{1.0f, 0.4f, 0.1f, 1.0f});
particles::burst(world, splinters, {.at = hit.point, .values = {{"heat", 0.7f}}});
```

The Inspector lists them on the source, each with a button back to the effect's own. When a source
stops, the particles still alive keep the values they had.

* **Light**: each particle is lit once a frame at its centre, by every light, their shadows and
  the GI, and fogged there. `Round` keeps the light's direction, so smoke is brighter towards it;
  `Flat` is for dust and splashes, `None` for what only glows. They cast no shadows.
* **Colour and emission** are apart: opacity 0 with emission only adds light (sparks), opacity
  with a colour covers (smoke). Everything is drawn far to near.
* **Large smoke**: `Round` particles from 16 pixels across draw at half resolution, over three times
  as fast where they fill the view, and small ones inside are dimmed by the smoke in front of them.
  With glass in view the four deepest gaps between panes do, the rest stays at full resolution. An
  emitter's **Full Resolution** keeps an explosion's detail, `particles.half_resolution` is the
  graphics setting.
* **Glass**: each particle is drawn before or after a pane as its centre lies behind or in front of
  it. Past 31 pieces of glass in view the ones closest behind each other count as one.
* **View links** show the particles at their far side; a particle itself does not go through one.
* **Anti-aliasing**: where particles cover the image its history weighs less, so fast sparks stay
  bright and smoke does not smear.
* **Soft edges**: a sprite fades within `softness` metres of a surface.
* **Local** emitters' particles move along with their source; the others stay in the world where
  they were born. After `entity::teleport` none are born along the jump.
* **At most 1,048,576** in a world, in blocks of 64 for each emitter. The bytes and counts are in the
  viewport's statistics.

#### Wind and force fields

A **Force Field** (`force_field_t`) is air in motion, in a box or ellipsoid of the entity's scale or
everywhere, with an edge it fades in over. What it does adds up, and so do fields that overlap:

* **Wind** along the entity's own axes.
* **Whirl** around its up axis and **Pull** towards its middle, below 0 away from it. With some wind
  upwards the three are a tornado.
* **Carry**, the share of the field's own motion the air goes along with: a field on a runner drags
  the smoke it runs through. After `entity::teleport` nothing is carried along the jump.
* **Gusts**, the share of its speed that comes and goes, in a pattern of **Gust Size** metres that travels with
  the wind. A breeze for the whole scene is one field with the shape Everywhere, some wind and gusts of 0.5.
* **Solid**, for plants alone: they are pressed out of its shape ("Plants in the wind").

One that does none of this holds the air still. All speeds are in metres per second.

Of the particles only those with a **Force Fields** step take part, as the engine's smoke, sparks and dust do. They
take on the air's speed, never more than that, at the same rate at any frame rate: with a **Follow** of
1 like a leaf, of 10 like thin smoke. Without a field around them the step changes nothing. The value
**Air** gives a graph the air's velocity and how much of it there is, for anything else.

Each particle looks at every field: 64 of them cost 0.03 ms with 10,000 particles on an RTX 4070, eight
less than 0.01 ms. The Gizmos menu shows them all, a selected one with arrows of how the air moves in it. The
game can ask too:

```cpp
#include "tau/systems/force_field.h"

f32 share; // how much air there is, 0 outside of all fields
const vec3 air = force_field_system::air_velocity(force_field_system::fields(world.registry), at, share);
```

#### Hitting surfaces

By itself a particle passes through everything. A step of **Surfaces** in Update changes that, for
the emitters that have one:

* **Bounce** leaves a surface with a share of its speed and loses some along it to **Friction**, until
  it rests. With a bounce of 0 it slides. **Life Lost** is the share of its life each hit costs.
* **Stick** stays where it hits.
* **Die** ends there: rain, or sparks that should not lie about.

**Radius** is how far a particle's middle keeps from a surface, times its scale. The value **Surface**
says how often one hit, whether it is on a surface now and which way that faces: linked to Look's **Lie
Flat**, leaves settle flat on whatever they land on.

Particles hit what is drawn, glass too, not the colliders of the physics. Fast ones do not pass thin
walls. On a surface that moves they ride along, and when it goes away they fall. The back of a
single-sided surface lets them through, and so does a view link.

One that died early keeps its place until its lifetime is over, and is counted as alive in the editor:
give what dies on a surface no longer a lifetime than its way there needs.

It takes a ray or two for each particle in a frame: for 10,000 in Sponza 0.03 ms on an RTX 4070, on
cards without ray queries several times that. Emitters without such a step cost nothing more.

#### Particles that start others

Splashes under rain, smoke behind a spark, a firework: a step of **Start Others** makes an emitter's
particles start those of another one, whose **Started By** it is linked to in the graph:

* **On Hit**, where one hits a surface: the other emitter's **Burst** each time, up away from the surface.
  With a **Full Speed** slower hits start fewer. It needs a step of Surfaces. **Hits** says how many hits
  of a particle count, 3 at first.
* **On Death**, where its life ends, by its age or a surface: the Burst once.
* **While Alive**, all along its way: the **Rate** for each particle.

They are born the moment and at the place it happens, not once a frame, and their steps of Spawn run
as if that particle were their source: **Speed Outward** without a shape goes every way, a cone opens
around the surface's normal. **Keep Speed** gives them a share of its speed, **Along Motion** turns
their up the way it goes; its scale and its **Number** go to them too. The value **Hit Speed** says how
hard a hit was.

A step may start several emitters, an emitter has one that starts it, and those that were started may
start others. Not in a circle, and at most four such steps in an emitter.

How many are started only the GPU knows, so room is kept for the most there can be: rate, burst, lifetime
and hits of all emitters on the way multiply. The statistics show it. An emitter has room for 262,144
that others start: past that the log warns, and what finds no place is not born. Hits that no longer
matter and lifetimes longer than what is seen are the first to cut.

10,000 sparks with a trail of 60 a second each cost 0.05 ms on an RTX 4070, 0.01 ms more than if the CPU bore
as many. 5,000 started by one particle in one frame take 0.02 ms.

#### Snow, rain and dust around the camera

**Stay around the Camera**, a step of Update, keeps an emitter's particles in a box around the camera:
one that leaves it on one side comes in on the other, so a few thousand are enough for a whole level.
Spawn them **In a Box** of the same size. **Fade with Distance** in Look, ending at half the box, hides
the change of sides. The box is around the main view's camera: the far side of a view link has none of
its own.

#### Steps and values

An emitter has five lists of steps, each run from top to bottom:

* **Spawn**, once at a particle's birth: where it is, which way it leaves, how large it is.
* **Update**, every frame: gravity, drag, turbulence, what changes its speed, what surfaces do to it. The
  engine then moves it.
* **Start Others**, every frame: when it starts particles of other emitters; most have none.
* **Look**, every frame: size, colour, emission, texture, how it is stretched. Nothing it sets is kept.
* **Pixel**, for every pixel of its sprites, where a texture is not enough; most emitters have none.

A step is a node, and each of its inputs a number of its own or a link from a **value**: a node
that gives something instead of doing it, such as a random number per particle, its age, a fade
over its life, or maths on other values. All emitters of an effect are one graph and share its
values.

A changed number is seen the next frame. A changed step or link needs shaders: they are built in the
background as soon as the graph rests, saved or not, in under a second; until they are there the
effect goes on as it was. Emitters whose graphs differ in numbers only share their shaders.

What is wrong with a graph stands on its node in the graph window and in the Inspector, and in the
log by emitter, list and node (`Smoke > Pixel > Dissolve`): a missing node or a link in a circle at
once, what Slang says about a node's code after the build. While the project is open an emitter with
such a mistake plays as it last worked; the others are not held up by it.

#### The graph window

A double click on an effect in Assets opens it as a graph, beside the scene at first. An emitter is
one node with its settings and five lists of steps; values, exposed values and effects inside it are
nodes around it, and every number is edited where it stands.

* **Add**: Space or the right click menu, then type. The **+** of a list adds a step to it.
* **Link**: drag from one pin to another. Let go over nothing, it offers what fits. Dragged off an
  input, a link moves or comes off. What can't be linked says why at the mouse.
* **Start**: a step of Start Others has a pin of its own, for the **Started By** of other emitters. Let go
  over nothing, it adds one. Settings that then count for nothing are hidden.
* **Steps** are dragged within their list, into another one or to another emitter.
* **Expose** in an input's menu makes it an exposed value, linked, with the number it had. **Reset**
  brings back its default.
* The wheel zooms, the middle or right button pans, **F** shows what is selected or all of it.
  Ctrl adds to the selection, a drag over nothing selects a box, F2 renames, Alt leaves the grid.
* **Arrange** puts everything in columns, from what is made to what uses it, a group as one block.
* **Groups**: Ctrl+G frames the selected nodes, with a name, a comment and a colour. The frame's title
  drags all of them, a node let go over a frame joins it, Ctrl+Shift+G takes them out or the frame
  away. A group changes nothing in how the effect plays.

The **preview** in the corner plays the open effect alone, over a floor of 1 m squares, in Play too.
A drag orbits, the wheel zooms, the middle or right button pans, a double click is back at the start;
each effect keeps its camera while the project is open. Its own corner makes it larger, P hides it.
The buttons restart and pause the effect, move its source in a circle, lift it 1 m off the floor, let
a wind of 3 m/s blow (for its Force Fields steps) and change the light: emission is in nits, so sparks that glow indoors (500 lux) are pale in daylight
(100,000 lux). It has no GI and no fog, and uses the effect's own exposed values.

The Inspector shows the selected node with all its values: curves and gradients with their keys, a
button back to each default, and for a linked input a button to the node it comes from. With nothing
selected it has the effect's exposed values, in the order sources list them, and the settings of its
emitters. An exposed value may be renamed at any time: it keeps its **Earlier Names**, and what
sources, effects and the game set by those still reaches it.

The open graph's effect plays on its sources in the scene while it is edited.

Copies go from one effect to another. The keys are in the settings under **Node graphs**.

#### Pixels

A step of Pixel gets the sprite's texture (or the soft dot) and changes its colour, opacity, emission
and shape before it is lit and fogged:

* **Disc**, **Ring** and **Square** put a shape in the texture's place, sharp at any size.
* **Texture Layer** multiplies by another texture, repeated and scrolling. **Dissolve** eats the sprite
  away in patches whose edges may glow.
* **Normal Map** gives `Round` light something else than a ball to fall on.
* **Set Colour**, **Fade** and **Glow** take values, such as a **Sprite Position**, **Sprite Texture**
  or **Sprite Noise**, a curve over any of these, or anything that is the particle's own.

What is put on later keeps to the shape before it: a Glow after a Ring glows in the ring only.

All sprites are drawn in one go, far to near, so one shader has the pixel steps of all the project's
effects. While an emitter with such steps plays, that shader draws every particle: 10,000 small ones
take 0.03 to 0.06 ms instead of 0.014 on an RTX 4070. A changed step builds it anew, 0.8 s with one
such emitter in the project and 1.6 s with 32 different ones.

#### Values that are the same for all particles

An exposed value (in the effect's **Exposed Values**: a name, a type, what it is until it is set)
links like a node. So do **Effect Time**, **Source Motion** (its velocity and speed), **Random per
Effect** (another number each time it starts), and maths on any of these. They are worked out once a
frame on the CPU:

* An emitter's rate, burst, lifetime, delay, duration and interval can be linked to them too, the
  last three as they are when the emitter starts. What differs from particle to particle can't.
* Exposing a value, linking it in place of a number, setting it: none needs new shaders.
* Sources that set none share the effect's values, one that does costs about 0.1 us more a frame.

#### Curves and gradients

A `curve_t` is a value along something by a few keys, a `gradient_t` a colour with its opacity: inputs
of nodes (**Curve over Life**, **Gradient over Life**), exposed values, and fields of any component or
data asset, read with `at(x)`. In the editor drag a key, double-click to add one, right-click for its
shape or to remove it. A key is smooth (never past its neighbours' values), linear, a step, or free
with slopes of its own. Shaders read the same keys, nothing is baked:

```slang
[ParticleNode("Forces/Lift")]
public void lift(inout Particle p, ParticleFrame f, Curve over_life)
{ p.velocity.y += over_life.at(particle_age(p)) * f.dt; }
```

#### Effects inside effects

An effect's **Effects** play along with it, each with an offset, rotation, scale, amount and delay, and
its exposed values set there or linked to the outer one's. An explosion can be made of the smoke and
the sparks there are. One that would hold itself is left out and logged; 64 at most in one play.

#### Nodes of one's own

A node is a Slang function in any `.slang` file in `assets/`, here `forces.slang`:

```slang
import tau_particle;

[ParticleNode("Forces/Attract")]
[Tooltip("Pulled towards a point")]
public void attract(inout Particle p, ParticleFrame f, [Tooltip("Metres")] float3 to,
                    [Range(0.0, 50.0)] float strength = 5.0f)
{ p.velocity += normalize(to - p.position + 1e-6f) * (strength * f.dt); }

[ParticleNode("Values/Blink")]
public float blink(ParticleFrame f, float per_second = 2.0f)
{ return frac(f.time * per_second) < 0.5f ? 1.0f : 0.0f; }
```

What it takes says where it belongs: `inout Particle` makes a step of Update, or of Spawn with an
`inout ParticleRandom`; `inout ParticleSurfaces` a step of Update too, `inout ParticleLook` one of
Look, `inout ParticlePixel` one of Pixel, `inout ParticleStart` one of Start Others: with a
`ParticleHit` at each hit, with a `ParticleEnd` at its death, else as long as it lives. One that
changes none of them and returns something, or has `out` parameters, is a value. A value that takes
the `ParticlePixelInput`, where on the sprite the pixel is, only links to steps of Pixel. All other
parameters are its inputs, with their defaults, `[Range]`, `[Color]`, `[Texture]`, `[Enum]` and
`[Tooltip]` in the editor; a `Curve` or a `Gradient` may be one. Its name in a graph is the file's
and the function's (`forces.attract`), so renaming either loses it there.
`tau_particle.slang` has the whole contract, `particle_nodes.slang` the engine's nodes.

### Fog volumes

A **Fog Volume** (`fog_volume_t`) fills the entity's box with fog of its own, on top of the environment's. **Mode** says how:

* **Analytic**: a soft, even haze, the cheapest.
* **Dense**: billows drifting with **Wind**, drawn per pixel.
* **Simulated**: heavy fog that moves. It starts empty, **Fog Sources** in the box fill it; it sinks, runs down walls and stairs,
  around whatever stands in its way, and pools on the floor.

For a room of heavy fog: an entity with a Fog Volume scaled to the room, its sides reaching into the walls and the floor, **Mode**
Simulated, then **Heavy Fog Values** below its fields. An entity inside with a **Fog Source** (`fog_source_t`), scaled to the vent or
the crack it comes from. The fog moves in Edit too; **Restart** starts it over, as do Play and loading the scene.

* **Amount** (source) is how many cubic metres of full fog it gives a second, from a wide vent as from a thin crack. 0 turns it off,
  below 0 it takes fog away. A source may move, and its fields may change at any time.
* **Weight** is how hard the fog is pulled down; below 0 it rises like smoke.
* **Fade Time** is how long until a third is left. With 0 only what flows out of the box is lost: towards a side without a wall the
  fog thins out over the last 75 cm.
* **Prewarm** is how many seconds of fog have gathered already when the scene starts.
* **Cell Size** is how finely it moves, 25 cm for a room. Half of it costs eight times as much. **Voxel Size** is how finely it is
  drawn: about half the cell size.

Everything drawn stops it, doors that move and thin walls too, but plants (`sway_t`) let it through. The noise takes the edges of thick
fog first; fog that has spread thin keeps a share, so it fades slowly instead of vanishing at once. Force fields stir it: give a
runner a child with a Force Field and some **Carry**, and the fog parts and swirls behind them; a fan is a field with a wind. **Drag**
is how strongly: 0.01 to 0.1 where a breeze for the plants blows through the room, or it carries the fog off. Fog does not go through view
links, nor from one volume into another.

```cpp
source.get<tau::fog_source_t>().amount = 0.0f; // the vent closes
```

A 16 x 4 x 16 m room costs about 1 ms on an RTX 4070 at 1440p, Sponza's court with all its lights 1.2 ms, scenes without fog nothing.
The graphics settings scale it (`volumetrics.sim_*`): the steps a second, the size of its cells and voxels, how far from the camera
it still moves.

### Plants in the wind

A **Sway** (`sway_t`) on a plant's root entity bends its meshes, and those of everything under it, in the
wind of the scene's force fields. The entity's origin is where the stem starts, the meshes' top is its tip; one that
hangs down from its origin hangs from there. Nothing sways by itself: without a field with some wind the plant stands
as it was made.

* **Bend** is how far the tip turns over in a wind of 5 m/s, in degrees. A stronger wind bends it further, but never
  to the ground.
* **Frequency** is how often a second it swings back and forth once the wind changed. 0 takes it from the height: a
  flower about twice, a tree every three seconds.
* **Flutter** is how far its leaves tremble in that wind, in metres.

A runner with a force field of its own (some **Carry**) drags the plants it passes along, and they swing back behind it.
Banners, lamps on a cable and reeds work the same way.

A force field that is **Solid** is a body: plants are pressed out of its shape, however fast or slowly it comes, and
swing back once it has left. Give a runner, a rolling ball or a lorry a child entity with a Force Field of the body's size,
Solid on and no wind. Soft plants fold over, those with little **Bend** only give way a bit.

The shadows follow near the camera (**Sway Distance** in the shadow settings, 20 m on High) and hold still further away.
Reflections and global illumination show the plants lean at any distance, a little simpler than the view does: as a whole,
without the trembling. On graphics cards without ray queries they show them at rest; the light on the plants is right
there too. Physics sees them at rest. Transparent and skinned meshes do not sway.

### Flickering lamps

A **Flicker** (`flicker_t`) on a lamp's root entity dims its lights and the glow of its meshes together, and those of
everything under it. It only takes light away: the light's intensity and the material's emission are the lamp at its brightest.

* **Pattern**: an old fluorescent **Tube** that fails to start again, a **Contact** that is loose, a **Fire**, a slow
  **Pulse**, or a **Curve** of your own (how bright it is over one round).
* **Speed** is times the pattern's own pace; for a curve, rounds a second; 0 holds it still. Set it once per lamp: changing it
  jumps to another place in the pattern. For a lamp that gets worse, change **Depth**.
* **Depth** is how much of the light goes at the darkest.
* **Seed**: lamps with the same one flicker in step. 0 gives each lamp its own rhythm, copies of a prefab too.

It goes by the game's time: a paused game holds it, and it runs in the editor as well. A hum or a crackle can follow the lamp:

```cpp
#include "tau/systems/flicker.h"

const f32 bright = tau::flicker_system::level(world, lamp); // 0-1
```

What the lamp lights directly, its fog and its reflections follow at once. Bounced light follows only slow lamps (bright or dark
for more than about five seconds); of a quick one it shows the average, which keeps it free of noise. A mesh that only
glows lights its room with bounced light alone, so give a quickly flickering lamp a light. Directional lights and decals do
not flicker.

`lighting.flicker` in the graphics settings turns all of it down, what `level` says too, to 0 for players who must avoid
flashing lights: every lamp then burns at its average.

### Text and 2D drawing

A `.ttf` or `.otf` in `assets/` is a font asset. The cook makes distance fields of its
glyphs, so one atlas is sharp at every size, turned or scaled. The engine brings Inter
along: `DEFAULT_FONT_PATH` and `DEFAULT_BOLD_FONT_PATH`.

Text and boxes go into a draw list, in the output's pixels from its left top corner,
and are drawn over the view after post-processing:

```cpp
#include "tau/assets/font.h"
#include "tau/ui/draw_list.h"
#include "tau/ui/text.h"
namespace ui = tau::ui;

const tau::font_t* font = tau::assets::get(hud_font);                // an asset_t<font_t>; null while it loads
if (!font) { return; }

ui::layout_text(*font, "Gold 120", {.size = 24}, layout);            // a text_layout_t, kept
list.clear();                                                        // a draw_list_t, kept
list.box({.rect = {{20, 20}, {220, 64}}, .color = ui::color_t::hex(0x1e1e2e, 0.8f), .radii = {8, 8, 8, 8}});
list.text(*font, layout, {32, 28}, {.color = ui::color_t::hex(0xf9e2af)});

ui::draw(list);                                                      // every frame it should be seen
```

* **Layout**: UTF-8 with kerning, wrapped at `width` and aligned in it, `max_lines` with
  an ellipsis, `fixed_digits` for numbers that count without shaking. Left to right only.
* **Boxes** have a radius per corner, a border, a texture, and with `blur` they are a
  shadow. Text has an outline and a shadow, which reach as far as `font.reach(size)`.
* **Colours** are sRGB and blend as such, like in every design tool.
* **States** move, turn, clip and fade the quads added after them. Changing one in
  `list.states` animates everything under it without making the list again.
* **Keep a list** while nothing in it changes and draw it again. A reloaded font or
  texture needs it made anew (`assets::reloaded_this_frame()`).
* **Order**: `ui::draw(list, layer)`, higher layers over lower ones.
* **Import settings** (the `.meta`): `latin`, `greek` and `cyrillic` pick the characters,
  `extra` adds single ones, `all` takes everything (an icon font). `glyph_size` is the
  atlas's sharpness, worth raising for text over 100 pixels only; `range` is how far
  outlines and shadows can reach.

### UI documents

What is on the screen as data: a **UI Document** (New > Data in the asset browser) is a
tree of elements, laid out and drawn by the engine. Show one with a `ui_screen_t` on an
entity, or from code with `ui::open(path)`; a `ui_marker_t` shows one at a place in the
world. Documents run in Play.

An element is a box that can hold a text, an image, a value (a progress bar) and other
elements. Its style has the groups `layout`, `box`, `text` and `effect`, and `motion` and
`sound` for how it answers. Only what is set counts, marked in the inspector with a button
to take it back, and everything else comes from below: the parent (text only), the style's
base, the style, the element's own values.

* **Sizes**: `AUTO` (as large as the content), `PIXELS`, `PERCENT` of the parent and
  `GROW` (a share of what is left). Pixels are those of the document's `reference` size,
  1920 x 1080 unless set; a larger or smaller output scales the whole document.
  `ui::set_scale` is the player's own size on top.
* **Stacks**: `COLUMN`, `ROW`, and `OVERLAY`, where each child sits at its `anchor`: {0, 0}
  is the left top corner, {0.5, 0.5} the middle, {1, 1} the right bottom corner.
* **Styles** are assets several elements share (**UI Style**), with a `base` each.
* **Documents within documents**: an element's `document` puts another one in its place, a
  button in a menu. `overrides` change elements in it by name, `"row/label"` two levels down.

Code changes elements by their name, and the changes stay when the document is edited:

```cpp
#include "tau/ui/document.h"
namespace ui = tau::ui;

const ui::instance_t hud = ui::instance_of(player);                  // its ui_screen_t's; or ui::open("game://...")

ui::set_text(hud, "speed", "{:.1f} m/s", speed);
ui::set_value(hud, "health", health / max_health);
ui::set_visible(hud, "hint", near_door);
ui::set_style(hud, "timer", finished_style);                         // a data_ref_t<ui_style_t>
ui::set<&ui::effect_style_t::opacity>(hud, "timer", fade);           // one value of its style
ui::reset(hud, "timer");                                             // the document's again
```

* **Cheap every frame**: a call with the value it already has does nothing. An effect
  (opacity, offset, scale, rotation) only moves what is drawn, so animate those; a text
  or a size lays the document out again, about 10 us for 100 elements.
* `ui::rect_of(hud, "timer")` is where it was last drawn, in the output's pixels.

#### Animation

A style's **Motion** `time` is how long its values take to a state's and back: a button
fades to its `focused` colours in 0.1 s with nothing else to do. The state's own `motion`
counts on the way into it, the style's on the way back. Numbers, colours and lengths of one
unit move, everything else changes at once.

**Hidden** is one more state: what an element is like while it is gone. With an opacity of 0,
an offset and a time there, it slides in when it is shown and out when it is hidden:

* **Shown** is `ui::open`, `ui::set_visible`, a choice's list that opens, a screen component
  switched on. Everything in it with hidden values comes in too, each after its `delay`.
* **On its way out** it takes no input and keeps its room, until the longest motion in it is
  over. `ui::close` is the same: from then on calls on the document do nothing, and a modal
  one gives the input back.

From code, over any time:

```cpp
ui::animate<&ui::effect_style_t::opacity>(hud, "hint", 0.0f, {.time = 0.5f, .delay = 2.0f});  // there, and it stays
ui::pulse<&ui::effect_style_t::scale>(hud, "score", 1.3f, {.time = 0.25f});                    // there and back
ui::pulse<&ui::text_style_t::color>(hud, "health", red, {.time = 0.8f}, 0);                     // until it is set
if (!ui::moving(hud, "hint")) { ... }
```

All of it runs on real time: a pause menu moves while the world stands still. An effect costs
least; a layout value lays the document out again each frame.

#### Markers

A `ui_marker_t` shows a document at its entity's place in the view: a name over a head, a
goal's distance. The document is as large as what is in it, and its root's `anchor` lies on the
point ({0.5, 1}: it stands on it; not set: its middle).

* `offset` is from the entity in its space, `range` how near the camera has to be. Out of range
  it goes out by its hidden values.
* `keep_in_view` holds it at the view's edge, `margin` inside, while its point is outside or
  behind the camera.
* Nearer markers lie over farther ones, all of them under the screens (layer -1). Walls do not
  hide them: a ray and `visible` do.

```cpp
ui::set_text(ui::marker_of(goal), "distance", "{:.0f} m", distance);

const ui::instance_t hit = ui::open_at("game://assets/ui/damage.data", {.point = contact});   // no entity
ui::set_text(hit, "amount", "{}", damage);
ui::move_to(hit, point);
```

#### The UI Document window

A double click on a document (or **Open Document** in the Inspector) opens it: its elements
as a tree, and the document as the engine draws it, for the output size picked in the bar.

* **In the picture**: click to select, drag to move an element in an `OVERLAY` (it snaps to
  its anchor, the yellow ring; Ctrl: no snapping, Shift: along one axis) or to reorder it in
  a stack, drag the handles to resize. The wheel zooms, the middle or right button pans, F
  shows the selected element.
* **New elements**: the Add menu, or an asset dragged into the picture or onto a row of the
  tree: a texture, another document, a style, a font. New ones go into the selected element.
* **In the Inspector** a value that is not set shows what the element gets from below;
  changing it sets it.
* **A document inside** shows its elements in blue: what is changed on them is an override,
  for that place only.
* **Controls** are shown On, Focused, Pressed or Disabled with the buttons in the bar, a
  choice also with its list open. That is not saved. The play button shows the document go out
  and come in again by its hidden values.

#### Menus

An element's **Control** says what the player can do with it, by mouse, keyboard and pad:

| Control | |
|---|---|
| `BUTTON` | `ui::clicked` |
| `TOGGLE` | a click takes its value to the other end of its `range` |
| `SLIDER` | dragged, or moved by left and right; a child with the control `HANDLE` lies at the value |
| `CHOICE` | one of its `items`. A child with the control `LIST` opens over everything, its first child once for each item; without one a click takes the next |

A document that is **Modal** has the input to itself while it is shown: the pointer is
free, the keys and the pad move its focus, and the game's actions see nothing, so a pause
menu needs no code for that. Others (a HUD) are for a free pointer only; a click on one of
their boxes does not reach the game.

```cpp
// in UPDATE or LATE: a paused world has no FIXED steps
if (ui::clicked(menu, "play") || ui::back(menu)) { ui::close(menu); }  // back: Escape, B

changed |= ui::edit(menu, "fov", options.fov);                         // shows the value, takes the player's
changed |= ui::edit(menu, "invert_y", options.invert_y);
changed |= ui::edit(menu, "quality", options.quality);                 // an enum or an index: a CHOICE

ui::set_items(menu, "levels", names);                                  // the first child once for each
for (u32 i = 0; i < names.size(); i++) { ui::set_text(menu, ui::item("levels", i, "time"), "{:.2f}", best[i]); }
if (const auto level = ui::clicked_item(menu, "levels")) { load(*level); }

if (ui::clicked(menu, "quit")) { tau::game::quit(); }                  // a build ends, the editor stops Play
```

* **States**: a style has values for a control that is `on`, `focused`, `pressed` or
  `disabled`, over its others. Elements in a control take its states too: the mark in a
  toggle, the text of a button.
* **One focus** for all devices: the control under the pointer, or the one the keys or the
  pad are on. They go to the nearest one that way, in a scrolling list to its end first,
  and around at the end.
* **Scrolling**: `layout.scroll` in a column or row, by the wheel, its bar (`bar_color`)
  and the focus. A list of 1000 rows costs what is seen of it.
* **Its actions** are `ui_confirm`, `ui_back`, `ui_left`, `ui_right`, `ui_up` and `ui_down`
  in the set `input::UI_ACTIONS`, rebound like any other. A game's own menu actions belong
  in that set too; switch it off while a menu waits for a key to bind.
* **Sounds**: a control's style has them in `sound`: `focus`, `click`, and a slider's `change`.
  They play on the audio mixer's "UI Sounds" bus; a menu that opens under a resting
  pointer is silent.
* An element with `pointer` off lets the pointer through: a frame or a vignette over a menu.

### Cameras

The main view shows the camera with the highest `priority` (a tie warns and
takes the lowest guid): a cutscene camera above the player's takes over while
it exists. `camera_system::active(world)` names it, and
`camera_system::screen_ray(world, input::mouse_position())` turns the mouse
into a ray through the frame on screen, in the editor's Play viewport too:

```cpp
if (auto ray = tau::camera_system::screen_ray(world, tau::input::mouse_position()))
{
    if (auto hit = tau::physics::raycast(world, *ray, 100.0f)) { /* hit->collider is under the mouse */ }
}
```

`tau::entity_ref_t` (`tau/entity.h`) is the handle game code works with:
components, the hierarchy, poses and destroy.

* `world_position()`, `world_rotation()` and their setters are the true pose,
  composed from the locals when read, so a system sees what earlier systems
  moved this frame. `shown_world_position()` is what the frame draws (a body
  interpolated between two steps), for visuals such as a camera rig in `LATE`.
* `destroy()` takes the entity and everything below it at the end of the
  running stage, and it stays valid until then. `destroy({.keep_children =
  true})` moves the children up in its place instead; `destroy_now()` destroys
  at once (not while a view holding it is iterated).
* `set_enabled(false)` turns the entity off with everything below it, and
  `set_enabled<T>(false)` turns off one component. A component that is off is
  out of every view: systems skip it, a light or renderer leaves the frame, a
  rigidbody loses its body, a camera drops out of the main view's choice, and
  a collider that is off leaves its body colliding with nothing. Turning an
  entity back on returns each component and each entity below it to its own
  setting. Both take effect at the end of the running stage, like `destroy`;
  the `_now` versions take effect at once. `enabled()`, `enabled_in_hierarchy()`
  and `enabled<T>()` report the applied state.
* `has / get / try_get / add / remove` also reach components that are off, and
  values written to them are kept for when they come back on. Views and the
  registry's own calls only see components that run. Code that turns things
  back on finds the rest with `tau::entity::view_disabled<T>(world)` (turned
  off themselves) and `view_inactive<T>(world)` (on, below an entity that is
  off); the entities that are off themselves carry `tau::disabled_t`. Only
  reflected components switch: a component without
  `TAU_REFLECT` stays on, and its systems keep running for an entity that is
  off. Tag and transform are always on. Scenes, prefab overrides, undo and Play
  / Stop keep both settings.
* To hide a renderer, turn it off: `set_enabled<tau::mesh_renderer_t>(false)`.

Reflected fields can be numbers, bools, strings, `vec3` / `vec4`, enums, asset
handles, data asset references, entity references, structs registered with
`structure`, and `std::vector`s of any of these; an enum registers itself where a
field first names it. Scenes store entity references by entity GUID, so they
survive save and load. Labels come from the names (`waypoint_t::wait_time` shows
as "Wait Time"). A field or a type takes its hints for the inspector as
arguments: `tooltip("...")`, `range(lo, hi)` (a slider) or `min(lo)` (a drag
with a floor; edits clamp, loads keep what they read), `step(s)`,
`logarithmic`, `color`, a unit (`units::SECONDS`), `unit_of<&fn>`,
`visible_if<&fn>`, `hidden`, `not_saved` (nothing saves it), `read_only`
(shown, not editable: runtime state with `not_saved`), `label("...")`,
`id("saved_name")`, `point(point_space_e::LOCAL)` (a `vec3` the editor drags
in the scene view as a point of its entity; also `LOCAL_UNSCALED` and
`WORLD`; not inside lists). A hint the field's type has no use for (a range
on a string) does not compile.
Write `TAU_REFLECT` outside any namespace: its body sees the reflection names
without a prefix.

```cpp
struct waypoint_t { tau::vec3 pos; f32 wait_time = 0.0f; };
struct patrol_t { std::vector<waypoint_t> points; tau::ecs::entity_t target = tau::ecs::NULL_ENTITY; };

TAU_REFLECT()
{
    structure<waypoint_t>(types)
        .field<&waypoint_t::pos>()
        .field<&waypoint_t::wait_time>(min(0.0), units::SECONDS);
    component<patrol_t>(types, tooltip("Walks its points in a loop"))
        .field<&patrol_t::points>()
        .field<&patrol_t::target>();
}
```

A component's saved key is its type's name: after renaming the type, add
`.renamed_from("old_name_t")` so saved scenes still find it, `id("old_name")` on
a renamed field, and `.migrate<fn>()` to fix up fields of an older shape as
scenes and prefabs are read. `.on_changed<fn>()` (`void fn(tau::world_t&,
tau::ecs::entity_t)`) runs after a load, an undo or an inspector edit set a
component's fields. Code that knows a type only by its reflection reads
`tau::reflection::type_of<T>()` or `find(hash)`: its fields (`attr<range_t>(field)`
for a hint), its enumerators, `type->component` for its calls, and values as a
type and a pointer (`ref_of(value)`).

**Data assets** hold values shared by many entities (a weapon's tuning, an
enemy's stats). Register the struct with `data_type<T>(types)`, make
the asset in the editor, and point at it from a component with a
`tau::data_ref_t<T>` field. `tau::data::get_or_default(ref)` reads it without a
lock, the struct's defaults while it is unset or loading.

In the editor the **Scene Viewport** looks through the editor's camera, the **Game Viewport** beside it through
the scene's active one, with the game's UI. Play brings the game's to the front and Stop goes back (Settings,
Editing); in Play the scene's flies through the running game and selects by clicks, the input stays off the game.
Only the tab in front is rendered.

### Bloom

A camera's profile, and the profiles that volumes blend in, have `bloom`: light that spreads around what is bright.
`strength` is the share of every pixel's light that spreads (0, the default: off; 0.05 looks like a lens, 0.2 is
clearly soft), `radius` how far it goes (0 close around the light, 0.5 as in an eye, 1 a haze over the view). There is
no threshold: a light glows as much as it is bright, so an emissive material glows more with a higher emission, and the
image as a whole keeps its brightness. The glow covers the same share of the view at any resolution, and the game's UI
stays sharp. The graphics setting `post.bloom` is the player's switch for it; presets leave it alone. It takes 0.07 ms
at 2560x1440 on an RTX 4070.

### Prefabs and scenes

`tau::prefab::spawn` (`tau/prefab.h`) makes an instance at once, also inside a
system, and returns its root:

```cpp
tau::entity_ref_t enemy = tau::prefab::spawn(world, enemy_prefab, {.position = spawn_point});
```

A position and rotation are in world space unless `.space = tau::space_e::LOCAL`
and `.parent` say otherwise; the prefab's own root pose is kept relative to
them. `.enabled = false` spawns it turned off. The first spawn of a prefab
decodes it; `prefab::prepare` does that ahead of time (behind a load screen).

`tau::scene::load(world, "game://scenes/level2.scene")` (`tau/scene.h`) switches
levels: the new scene is read on a job and comes in once its assets have
loaded, while the old scenes keep running, then every other scene goes but the
persistent one. `{.additive = true}` adds a scene beside the others, and
`scene::unload` takes it out again; `scene::progress` drives a loading bar.
Entities moved to `tau::scene_id_t::PERSISTENT` (`set_scene`) stay across
loads: the player, game state, a load screen. `TAU_ON_SCENE_LOADED()` and
`TAU_ON_SCENE_UNLOADING()` run per scene during Play.

#### Placing things

In the editor's Scene Viewport:

* **Drag an asset** from the asset browser into the view: a prefab, a model, a mesh or a sound lands on the surface under
  the cursor with its origin.
* **Drag a decal's material** onto a wall or a floor: it becomes a decal there, a metre wide, flat on the surface and
  upright. Scale its entity to the size it needs; its Z is how deep it reaches.
* **Ctrl+Shift+click** stamps a copy of the selection onto the surface; hold the button and drag to paint them, one next
  to the other. The orange ring shows the place and the size. Every copy is up to 20 % larger or smaller, and turned at
  random on floors; with Alt it keeps its size and its turn. Decals always lie flat on what they land on. With several
  entities selected it takes one of them each time: select three ferns and a bush, and paint a bed. The originals stay
  selected, a stroke is one step to undo, Escape takes a stroke back.

### Physics

An entity with a `rigidbody_t` gets a Jolt body when Play starts, shaped by its
`collider_t` (a box, sphere, capsule or mesh) and the colliders below it down to
the next rigidbody or character: one compound body. A rigidbody without any
collider is a unit box; a collider with neither at or above it is a static body
of its own. Changing a rigidbody's settings while playing changes the live body
(it keeps its contacts); only static <-> moving rebuilds it. Dynamic bodies move their transform. Writing a transform yourself, a
body's or one above it, teleports the body and wakes what rested on it; a
parent that physics moves leaves another dynamic body where it is. A kinematic
body moves there over the step, pushing what it hits, so make moving platforms
kinematic. Jolt itself stays inside the engine.
`tau/physics/physics.h` is the game's side of it:

```cpp
static void shoot(tau::world_t& world, const tau::tick_t&)
{
    if (auto hit = tau::physics::raycast(world, {eye, forward}, 100.0f, {.ignore = player}))
    {
        tau::physics::add_force(hit->body, forward * 5.0f, tau::physics::force_e::IMPULSE);
    }

    for (const tau::physics::contact_t& contact : tau::physics::contacts(world))
    {
        if (contact.phase == tau::physics::contact_phase_e::BEGIN) { /* contact.a hit contact.b */ }
    }
}
TAU_SYSTEM(shoot, UPDATE);
```

* **Velocities and forces** apply to dynamic bodies, and those given before the
  body exists, such as right after spawning, wait for it. `add_force` and
  `add_torque` take a mode: `FORCE` and `ACCELERATION` (whatever the mass) over
  the next step, `IMPULSE` and `VELOCITY_CHANGE` (whatever the mass) at once.
  `lock_position` / `lock_rotation` keep a dynamic body from moving along or
  turning around world axes (an upright player capsule: lock its rotation).
* **Contacts** are seen once by every system: a fixed update system gets the
  previous step's, an update system those of all steps this frame. Two
  bodies get one BEGIN when they start touching and one END when they stop,
  however many of their colliders touch; it names the colliders that touched
  first. A body falling asleep ends nothing. `speed` is how fast they met, in m/s
  (an impact's loudness).
* **Layers** are the project's (**Project Settings > Physics Layers**): 32
  slots with names and which pairs collide. A collider picks one; a body has
  one layer, its own collider's, else its first part's. Each Play starts from
  the project's; `set_layers_collide` changes a world's until Stop, and
  `find_layer("Debris")` gives a slot for code and query filters.
* **Mesh colliders** come from a model's **Collision** import setting: per
  mesh a `.collision`, and its prefab's mesh entities get the collider, static
  bodies on their own or the parts of a rigidbody above them. Triangles suit
  static and kinematic bodies (a dynamic body with triangles collides as
  nothing and logs an error); Convex is the hull, at most 256 points, for any
  body. Triangles collide from their front (counter-clockwise) side only, so a
  small fast body can pass a floor within one step: make it `continuous`.
* **Queries** name the body and the collider hit: `raycast` / `raycast_all`
  along a ray, `cast` / `cast_all` sweep a sphere, box or capsule
  (`query_shape_t::capsule(center, radius, height)`), and `overlap` lists the
  colliders a shape touches. They skip sensors unless the filter asks for them,
  hit triangles from the front unless it sets `back_faces`, and see bodies
  only, so nothing before Play. A ray or a cast starting inside hits at 0. The
  list queries refill a vector you keep; `cast_all` and `overlap` name each
  collider once.
* **Characters**: an entity with a `character_t` is moved by the game, once per
  fixed step, with `move_character(character, velocity)`. Its shape is its
  colliders, as a rigidbody's (none: a 1.8 m capsule standing on its origin),
  its up is its own Y axis, and the game owns its velocity and gravity:

  ```cpp
  static void walk(tau::world_t& world, const tau::tick_t& tick)
  {
      // standing: the keys set it; in the air it keeps what it had
      vec3 velocity = player.velocity;
      if (tau::physics::character_ground(me).state == tau::physics::ground_e::WALKABLE)
      {
          velocity = {keys.x * speed, jump ? jump_speed : 0.0f, -keys.y * speed};
      }
      velocity += tau::physics::gravity(world) * tick.dt;
      player.velocity = tau::physics::move_character(me, velocity).velocity;
  }
  TAU_SYSTEM(walk, FIXED);
  ```

  The move slides along what it hits, climbs steps up to `step_height`, walks
  slopes up to `max_slope` (steeper ones it slides down), follows the floor
  down by `floor_snap`, pushes dynamic bodies (`mass`, `strength`) and rides
  what it stands on. It returns the velocity after collisions (a wall takes
  what goes into it, the ground the fall, a ceiling the rise), the ground:
  walkable, steep or none, with its body, its velocity, the `surface_normal` of
  the face it stands on and the `contact_normal` of the touch (over an edge it
  leans), and what the move left it touching (walls, the ground, a ceiling, each
  with its normal and velocity; valid until its next move). Its transform
  changes at once, its rotation stays the game's, and a write on it or above
  it teleports it. Queries hit it, sensors see it, and its contacts come with
  the bodies'. tau-game's `walk_players` is a whole one.
* **Colliders** in the scene view's **Gizmos** menu outlines every collider. The menu also sets how much shows at
  all, apart for the scene and the game tab: nothing, the selected entities', or those and every one of the kinds
  switched on. The game tab starts with nothing.

### Graphics settings

`tau::renderer::settings` (`tau/render/settings.h`) resolves the graphics settings in layers, a later one winning:
the struct defaults, the preset's chain of partial `graphics_settings_t` data assets, the user layer, then the
command line's `--set`. The engine's preset table (`engine://assets/settings/graphics_presets.data`) has
`low` / `medium` / `high` and `compat` (the default on a device without ray queries or mesh shaders); a project
names its own in Project Settings (`graphics_presets`, shipped in the cooked `project.json`), whose rows may chain the
engine's layers with its own (`[engine high, game tweak]`).

```cpp
namespace settings = tau::renderer::settings;
settings::select_preset("medium");             // drops the user's values of fields any preset sets, preferences aside
auto value = settings::get();
value.renderer.vsync = false;
settings::set(value);                           // the user layer: the minimal difference from the preset
tau::options::save();                           // keeps them ("Options" above)
```

`settings::save_user()` / `load_user(text)` give the same layer as text, for a game with a file of its own.

A switch at runtime compiles nothing (every kernel is built before the first frame); what the old settings
needed is freed 8 frames after the settings stop changing, so memory matches a start with the new ones.
`--preset=NAME` and `--set PATH=VALUE` (`shadows.first_cascade=2.5`, `debug.gi.freeze=true`) work in the runtime,
the runner and the editor; a `--set` field stays at its value (`pinned()`, `debug_pinned()`) and out of the saved
layers. The runner's `--switch-preset=FRAME,NAME` switches during a run. The debug switches (`render_debug_t`) have
their own user layer: `set_debug()`, `save_debug()` / `load_debug()`.

The editor keeps its graphics per project in `user/editor_settings.json` (Graphics Settings: overrides marked with a
reset, `--set` fields disabled); edits made in Play are the game's and revert at Stop. The debug switches, the
scene view's debug view, Post, Stats and gizmos are saved there too; "Debug: N" over the scene view counts the
switches off their defaults.

### Standalone (no editor)

Links the static engine, your game code and the runtime entry point into one
binary. A release has the static engine built; in a checkout, build it once and
again after every change to the engine (a game's build stops when it is out of
date), then build the game with `--standalone=y`:

```bash
# in the engine folder
xmake f -m release && xmake build tau-engine-static

# in the game project
tau build -m release --standalone=y   # -> build/<plat>/<arch>/<mode>/{<game>, assets/}
```

`--standalone` is a game-side option, declared in the game's `xmake.lua` (xmake
checks `xmake f` options before it knows the engine folder): it selects which
engine to link, and is not accepted in the engine repo.

### Cooking assets

Assets cook as part of a normal build.

The engine cooks its own assets into `build/<plat>/<arch>/<mode>/assets/engine`, a
game project its own into `<project>/.tau/game`. Each tree is flat: every cooked file
is named by its asset's guid (`<guid>.<ext>`), and the tree's `guid_map.json` maps
source paths to guids, so renaming or moving a source only changes the map. The
editor, the runtime and the runner read the engine's tree beside their binary and
the project's tree from the project; a standalone build copies both beside its
binary. A game's cook also writes what the game runs with (its name, the startup
scene, the fixed update rate, the physics layers) into its tree as `project.json`:
a standalone build has no project file and reads that.

The two stay in separate vfs namespaces, `engine://assets/...` and
`game://assets/...`, so the engine can address its own assets by absolute path
from inside a library shared by every game, and generic names like
`shaders/util.slang` cannot collide.

To force just the engine cook step:

```bash
xmake build tau-assets    # engine repo
```

### Sample project

`samples/sandbox/` is a complete game project inside the engine repo: a lit sphere on a
ground plane, and one game component (`bob_t`) that moves it in Play mode. Open it with:

```bash
tau-editor samples/sandbox/sandbox.tauproject
```

The editor builds it on first open. To build it by hand, run from `samples/sandbox/` and pass
`-P .`, otherwise xmake walks up and configures the engine instead:

```bash
xmake f -P . -m debug
xmake build -P .
```

## Packaging & Distribution (experimental)

### Standalone

Bundle the self-contained standalone binary with its cooked assets into
`dist/<project>/`, ready to hand to a player. Run from the game project:

```bash
tau build -m release --standalone=y   # static build + cook
tau package                           # -> dist/<project>/{<game>, assets/, licenses.txt}
```

`licenses.txt` holds the licenses of the engine, the libraries in it and its font: they ask
to be shipped with the game. Those of your own fonts, sounds and libraries go into a
`licenses/` folder in the project, a file each, and are added to it.

### Release the engine

An engine is always this folder, built: a release is the checkout with its release
build, archived. Unpacked anywhere, it is a complete engine (editor, cooker,
runtime, the shared and static engine, the cooked engine assets and the sources),
used like a checkout: `scripts/tau build`, `scripts/tau open`. Its editor keeps
its state (recent projects, layout, pipeline cache) in `user/` inside the folder.

```bash
xmake f -m release
xmake tau-release         # -> dist/tau-<version>-<plat>-<arch>.tar.xz (.zip on Windows)
```

It takes the files git does not ignore plus `build/<plat>/<arch>/release`, without
this machine's caches and logs.

Build a release with `--toolchain=tau` so the PC it is unpacked on rebuilds games
with nothing installed: there, the editor offers the toolchain's download once, at the
first game build (or `scripts/tau toolchain fetch --accept-license`; the release carries
no toolchain: Microsoft's part is not redistributable). On Windows the
VC++ runtime DLLs from `toolchain/windows/redist` sit beside the binaries, and `tau
package` copies them beside a standalone game, so neither needs the redistributable.
