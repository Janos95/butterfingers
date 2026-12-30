#pragma once
#include "scene.h"
#include <memory>
#include <vector>
#define CHECK(call) do { int rc_ = (call); if (rc_) return rc_; } while (0)

struct Skin { float s[3]; float2 o[3]; V n[3]; };       // corner: place along the cable, offset and normal around it
struct Texture;
struct Physics; struct Body; struct Params; struct Target; struct Cord; struct CableEnv; struct Soft; struct Loose; struct Liquid;
struct LooseView; struct LiquidView;
struct RenderExtra {
    int kind;                                            // 0: plain, 1: loose grains, 2: liquid
    Bodies shapes;
    const Pose *grain; int grain_n;
    const LooseView *loose;
    const LiquidView *liquid;
};
struct Followers { int joint; V origin, step; Q rest; };
struct Sim {
    Followers followers{};
    World w{};
    int batch = 1;
    Bodies moving{};                  // bodies that are not in the static bake
    std::vector<int> owner;           // triangle of each irradiance cell
    std::vector<std::shared_ptr<Texture>> textures;   // the same picture is on the card once, for all sims of the process
    Pose *poses = nullptr;            // batch x bodies, mesh frame to world
    Physics *phys = nullptr;
    Cord *cord = nullptr; CableEnv *cables = nullptr;    // on the device, owned by the physics
    Skin *skin = nullptr; int *order = nullptr;          // cable triangles, and their boxes from the leaves up
    std::vector<int> levels;
    bool fingers = false;
    bool mounted = false;                                // moving roots in the soft solve
    Soft *soft = nullptr;
    int cable_faces = 0;                                 // cable prefix before sheets when both are present
    Loose *loose = nullptr;                              // on the device: grains (loose.h)
    Liquid *liquid = nullptr;                            // on the device: a liquid (liquid.h)
};
struct Work { Work(); ~Work(); };                       // held by every call from outside that uses the GPU: the process is not ended meanwhile (api.cu)
int fail(int rc);                                        // keeps the text of an error for mesh_error, and gives it back
bool stopping();                                         // somebody asked this process to end
int bake(Sim &, const Pose *poses, int rays, int bounces);
int render(Sim &, const Pose *poses, const Camera *, int n, int width, int height, int ss, int gather, uint8_t *out);     // out: main memory
void free_films();
int ids(Sim &, const Pose *poses, const Camera *, int n, int width, int height, float2 *out);      // body and distance per pixel
int arrange_loose(Sim &, RenderExtra &);
void loose_unseen(const Sim &);
int arrange_liquid(Sim &, RenderExtra &, World &w);
void liquid_unseen(const Sim &);
int bend_cables(Sim &);                                  // brings the cable triangles of every environment up to date
int physics_create(Sim &, const Body *, const Params &, const Cord *);
int physics_nodes(Sim &, float *nodes, bool set);
int physics_params(Sim &, const Params &);
int physics_set(Sim &, const float *state);
int physics_get(Sim &, float *state, float *diag);
int physics_contacts(Sim &, int env, float *out, int *count);
int physics_crowd(Sim &, int env, float *out, float *at, int *count, int *places);
int physics_step(Sim &, const Target *goals, int ticks, float *states = nullptr, float *diags = nullptr, float *nodes = nullptr);
void physics_destroy(Sim &);
int soft_keep(Sim &, int from, int copies, bool back);   // how what bends was before the ticks under way
int bend_soft(Sim &);                                    // the same for sheets
int soft_count(const Sim &);                            // nodes of a copy
int soft_nodes(const Sim &, float *x, int from, int to); // place and speed of each, 6 floats, of these copies
void soft_destroy(Sim &);
bool physics_vast(const Sim &);                           // more bodies or pairs than the ordinary tick has room for
void loose_destroy(Sim &);
void liquid_destroy(Sim &);

#ifdef __CUDACC__
__device__ bool trace_loose(const World &w, const LooseView &g, int env, V o, V d, float tmin, float &tmax, Hit &h, V *left, bool any, int see);
__device__ bool trace_liquid(const World &w, const LiquidView &g, int env, V o, V d, float tmin, float &tmax, Hit &h, V *left, const Bodies &skip, bool any, int see);
#endif
