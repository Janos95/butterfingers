// Tiny host-only source/light stamp unit so changing unrelated files never recompiles api.cu.
#ifndef SOURCE
#define SOURCE ""
#endif
#ifndef LIGHT_SOURCE
#define LIGHT_SOURCE ""
#endif
extern "C" {
const char *mesh_light_source() { return LIGHT_SOURCE; }
const char *mesh_source() { return SOURCE; }
}
