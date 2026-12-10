#include "tau/game.h"
#include "tau/log.h"

// TAU_REFLECT: components, TAU_SYSTEM: systems, TAU_ACTION: input, TAU_ON_PLAY / STOP: game state,
// TAU_ON_SCENE_LOADED / UNLOADING: per scene (scene::load switches levels)
TAU_ON_PLAY() { TAU_LOG_INFO("GAME", "Hello from ${NAME}"); }
