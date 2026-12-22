// Light is photometric: lux, candela and cd/m², per linear sRGB channel. Times are in seconds
// relative to the moment the last row is read.

struct Params { pictures: u32, texels: u32, rays: u32, tiles: u32 }
struct Picture {
  size: vec4u,        // width, height, samples, seed
  scene: vec4u,       // first body, end of bodies, light cache, first word of output
  lamps: vec4u,       // windows from, fixed lamps from, moving lamps from, end
  mount_pos: vec4f,   // in the mount's body; w: index of that body (a float holds it exactly)
  mount_rot: vec4f,
  lens: vec4f,        // polynomial from mm on the sensor to the angle
  optics: vec4f,      // half width and height (mm), aperture radius, focus distance (m)
  time: vec4f,        // start of the motion keys, readout time, exposure, mean flicker's weight
  sky: vec4f,         // cd/m²; w: 1 when windows let the daylight in
  ground: vec4f,      // cd/m²; w: glare
  response: mat3x3f,  // linear sRGB to sensor levels, exposure and gain included
  noise: vec4f,       // variance per level, constant variance, sensor pixels per pixel, full level
  balance: vec4f,     // white balance gains; w: part of the shading that is corrected
  correction: mat3x3f,
  grid_low: vec4f,    // light stored in the air: lowest point
  grid: vec4u,        // points along x, y, z (0: none), first texel
  grid_step: vec4f,   // w: share of light that dust takes per metre
  dirt: vec4f,        // dust on the lens: middle x, y and radius (shares of the width), cover
}
struct Curves { shading: array<vec4f, 4>, tone: array<vec4f, 16> }
struct Job { picture: Picture, curves: Curves }
// low, high: corners of a box around it, wherever it is during the picture. Of a fixed prim and of
// a moving body, in the world.
struct Body { prims: vec4u, low: vec4f, high: vec4f, poses: array<vec4f, 16> }  // prims.z: it moves
struct Prim { pos: vec4f, rot: vec4f, half: vec4f, albedo: vec4f, cache: vec4u, tiles: vec4u, low: vec4f, high: vec4f }
struct Node { low: vec3f, first: u32, high: vec3f, count: u32 }
// a.w, b.w: texture position of a. c.w: how much of the texture fits in a meter.
struct Triangle { a: vec4f, b: vec4f, c: vec4f, uv: vec4f, normals: vec3u, look: u32 }
struct Look { color: vec4f, texture: vec4u }  // color.w: roughness; texture: layer + 1, has holes
struct Lamp {
  pos: vec4f,    // w: radius
  dir: vec4f,    // w: 0 lamp, 1 sun, 2 window
  flux: vec4f,   // peak intensity (cd) or illuminance (lux); w: beam exponent
  right: vec4f,  // window half width; w: body it moves with, or -1
  up: vec4f,     // window half height
  flicker: vec4f, // frequency (rad/s), depth, phase at time 0
}
struct Texel { picture: u32, prim: u32, face: u32, index: u32 }

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> jobs: array<Job>;
@group(0) @binding(2) var<storage, read> bodies: array<Body>;
@group(0) @binding(3) var<storage, read> prims: array<Prim>;
@group(0) @binding(4) var<storage, read> lamps: array<Lamp>;
@group(0) @binding(5) var<storage, read_write> cache: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> light: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> output: array<u32>;
@group(0) @binding(8) var<storage, read> texels: array<Texel>;
@group(0) @binding(9) var<storage, read> nodes: array<Node>;
@group(0) @binding(10) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(11) var<storage, read> looks: array<Look>;
@group(0) @binding(12) var textures: texture_2d_array<f32>;
@group(0) @binding(13) var repeating: sampler;
// Garments of the pictures of this batch, where they are now: kind 4 of prim.
@group(0) @binding(14) var<storage, read> cloth_nodes: array<Node>;
@group(0) @binding(15) var<storage, read> cloth_triangles: array<Triangle>;

// Whether rays first look at the box around a thing. Good for pictures, but slows the bake down.
override BOXES: bool = true;
// Apart, so that pictures through clean air don't pay for it or change.
override DUSTY: bool = false;
const PI = 3.14159265;
// Of the light that dust on a lens stops, the share that it absorbs; it scatters the rest. An estimate (ADR 0038).
const DUST_ABSORBS = 0.5;
const FAR = 1000.0;
const KEYS = 8u;
const ZX = 32u;
const ZY = 18u;
const PROBE = 0xffffffffu;
const GRID = 0xfffffffeu;
const LUMINANCE = vec3f(0.2126, 0.7152, 0.0722);

var<private> rng: u32;
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rnd() -> f32 { rng = pcg(rng); return f32(rng >> 8u) / 16777216.0; }
fn gauss() -> f32 { return sqrt(-2.0 * log(max(rnd(), 1e-7))) * cos(2.0 * PI * rnd()); }

fn rot(q: vec4f, v: vec3f) -> vec3f { let t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn inv(q: vec4f) -> vec4f { return vec4f(-q.xyz, q.w); }
fn basis(n: vec3f) -> mat3x3f {
  let s = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (s + n.z);
  let b = n.x * n.y * a;
  return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n);
}
fn cosine(n: vec3f, u: vec2f) -> vec3f {
  let r = sqrt(u.x);
  let a = 2.0 * PI * u.y;
  return basis(n) * vec3f(r * cos(a), r * sin(a), sqrt(1.0 - r * r));
}

struct Pose { pos: vec3f, rot: vec4f }
fn pose_of(b: u32, start: f32, time: f32) -> Pose {
  let k = clamp((1.0 - time / start) * f32(KEYS - 1u), 0.0, f32(KEYS - 1u));
  let i = min(u32(k), KEYS - 2u);
  let f = k - f32(i);
  let p = mix(bodies[b].poses[2u * i].xyz, bodies[b].poses[2u * i + 2u].xyz, f);
  return Pose(p, normalize(mix(bodies[b].poses[2u * i + 1u], bodies[b].poses[2u * i + 3u], f)));
}

// n: for shading, smoothed over a mesh. flat: of the surface itself. back: hit from behind, so from
// inside of something. part, uv: triangle of a mesh and place on it.
struct Hit {
  t: f32, prim: i32, n: vec3f, local: vec3f, moves: bool,
  flat_n: vec3f, back: bool, part: u32, uv: vec2f,
}

fn unpack_normal(code: u32) -> vec3f {
  let e = unpack2x16snorm(code);
  var v = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) { v = vec3f((1.0 - abs(v.yx)) * select(vec2f(-1.0), vec2f(1.0), v.xy >= vec2f(0.0)), v.z); }
  return normalize(v);
}
fn enters(low: vec3f, high: vec3f, o: vec3f, iv: vec3f, tmax: f32) -> f32 {
  let a = (low - o) * iv;
  let b = (high - o) * iv;
  let lo = min(a, b);
  let hi = max(a, b);
  let near = max(max(lo.x, lo.y), max(lo.z, 0.0));
  return select(FAR * 2.0, near, near <= min(min(hi.x, hi.y), min(hi.z, tmax)));
}
fn texture_at(t: Triangle, uv: vec2f) -> vec2f {
  return (1.0 - uv.x - uv.y) * vec2f(t.a.w, t.b.w) + uv.x * t.uv.xy + uv.y * t.uv.zw;
}
// Not inside `hit_mesh`, which would clear it for every ray and mesh.
var<private> stack: array<u32, 32>;
fn hit_mesh(root: u32, o: vec3f, d: vec3f, h: ptr<function, Hit>, any: bool) -> bool {
  let iv = 1.0 / select(d, vec3f(1e-12), abs(d) < vec3f(1e-12));
  if (enters(nodes[root].low, nodes[root].high, o, iv, (*h).t) > FAR) { return false; }
  var depth = 0u;
  var at = root;
  var found = false;
  loop {
    let node = nodes[at];
    if (node.count > 0u) {
      for (var i = node.first; i < node.first + node.count; i++) {
        let a = triangles[i].a.xyz;
        let e1 = triangles[i].b.xyz - a;
        let e2 = triangles[i].c.xyz - a;
        let p = cross(d, e2);
        let det = dot(e1, p);
        if (abs(det) < 1e-14) { continue; }
        let s = (o - a) / det;
        let u = dot(s, p);
        if (u < 0.0 || u > 1.0) { continue; }
        let q = cross(s, e1);
        let v = dot(d, q);
        if (v < 0.0 || u + v > 1.0) { continue; }
        let t = dot(e2, q);
        if (t <= 1e-4 || t >= (*h).t) { continue; }
        let look = looks[triangles[i].look].texture;
        if (look.y == 1u) {
          let place = texture_at(triangles[i], vec2f(u, v));
          if (textureSampleLevel(textures, repeating, place, look.x - 1u, 1.0).w < 0.5) { continue; }
        }
        (*h).t = t;
        (*h).part = i;
        (*h).uv = vec2f(u, v);
        (*h).back = det < 0.0;
        found = true;
        if (any) { return true; }
      }
    } else {
      let l = enters(nodes[node.first].low, nodes[node.first].high, o, iv, (*h).t);
      let r = enters(nodes[node.first + 1u].low, nodes[node.first + 1u].high, o, iv, (*h).t);
      let near = node.first + u32(r < l);
      if (min(l, r) < FAR) {
        if (max(l, r) < FAR) { stack[depth] = node.first + u32(r >= l); depth++; }
        at = near;
        continue;
      }
    }
    if (depth == 0u) { break; }
    depth--;
    at = stack[depth];
  }
  return found;
}
// Like `hit_mesh`, for garments.
fn hit_cloth(root: u32, o: vec3f, d: vec3f, h: ptr<function, Hit>, any: bool) -> bool {
  let iv = 1.0 / select(d, vec3f(1e-12), abs(d) < vec3f(1e-12));
  if (enters(cloth_nodes[root].low, cloth_nodes[root].high, o, iv, (*h).t) > FAR) { return false; }
  var depth = 0u;
  var at = root;
  var found = false;
  loop {
    let node = cloth_nodes[at];
    if (node.count > 0u) {
      for (var i = node.first; i < node.first + node.count; i++) {
        let a = cloth_triangles[i].a.xyz;
        let e1 = cloth_triangles[i].b.xyz - a;
        let e2 = cloth_triangles[i].c.xyz - a;
        let p = cross(d, e2);
        let det = dot(e1, p);
        if (abs(det) < 1e-14) { continue; }
        let s = (o - a) / det;
        let u = dot(s, p);
        if (u < 0.0 || u > 1.0) { continue; }
        let q = cross(s, e1);
        let v = dot(d, q);
        if (v < 0.0 || u + v > 1.0) { continue; }
        let t = dot(e2, q);
        if (t <= 1e-4 || t >= (*h).t) { continue; }
        (*h).t = t;
        (*h).part = i;
        (*h).uv = vec2f(u, v);
        (*h).back = det < 0.0;
        found = true;
        if (any) { return true; }
      }
    } else {
      let l = enters(cloth_nodes[node.first].low, cloth_nodes[node.first].high, o, iv, (*h).t);
      let r = enters(cloth_nodes[node.first + 1u].low, cloth_nodes[node.first + 1u].high, o, iv, (*h).t);
      let near = node.first + u32(r < l);
      if (min(l, r) < FAR) {
        if (max(l, r) < FAR) { stack[depth] = node.first + u32(r >= l); depth++; }
        at = near;
        continue;
      }
    }
    if (depth == 0u) { break; }
    depth--;
    at = stack[depth];
  }
  return found;
}
struct Placed { pos: vec4f, rot: vec4f, half: vec4f }
fn hit_prim(k: u32, o0: vec3f, d0: vec3f, h: ptr<function, Hit>, any: bool) -> bool {
  let p = Placed(prims[k].pos, prims[k].rot, prims[k].half);
  let q = inv(p.rot);
  let o = rot(q, o0 - p.pos.xyz);
  let d = rot(q, d0);
  if (p.pos.w == 0.0) {  // box
    let iv = 1.0 / select(d, vec3f(1e-12), abs(d) < vec3f(1e-12));
    let a = (-p.half.xyz - o) * iv;
    let b = (p.half.xyz - o) * iv;
    let lo = min(a, b);
    let hi = max(a, b);
    let tn = max(max(lo.x, lo.y), lo.z);
    let tf = min(min(hi.x, hi.y), hi.z);
    if (tn > tf || tf <= 1e-4) { return false; }
    let inside = tn <= 1e-4;
    let t = select(tn, tf, inside);
    if (t >= (*h).t) { return false; }
    let m = select(lo, hi, inside);
    let s = select(-1.0, 1.0, inside);
    var n = vec3f(0.0);
    if (t == m.x) { n.x = s * sign(iv.x); } else if (t == m.y) { n.y = s * sign(iv.y); } else { n.z = s * sign(iv.z); }
    (*h).t = t; (*h).n = rot(p.rot, n); (*h).local = o + d * t;
    return true;
  }
  if (p.pos.w == 1.0) {  // cylinder along y: half.x radius, half.y half length
    let a = d.x * d.x + d.z * d.z;
    let b = o.x * d.x + o.z * d.z;
    let disc = b * b - a * (o.x * o.x + o.z * o.z - p.half.x * p.half.x);
    if (disc < 0.0) { return false; }
    var best = (*h).t;
    var n = vec3f(0.0);
    if (a > 1e-12) {
      let t = (-b - sqrt(disc)) / a;
      if (t > 1e-4 && t < best && abs(o.y + t * d.y) <= p.half.y) {
        best = t;
        n = vec3f(o.x + t * d.x, 0.0, o.z + t * d.z) / p.half.x;
      }
    }
    if (abs(d.y) > 1e-12) {
      let t = (-sign(d.y) * p.half.y - o.y) / d.y;
      let x = o + d * t;
      if (t > 1e-4 && t < best && x.x * x.x + x.z * x.z <= p.half.x * p.half.x) {
        best = t;
        n = vec3f(0.0, -sign(d.y), 0.0);
      }
    }
    if (best >= (*h).t) { return false; }
    (*h).t = best; (*h).n = rot(p.rot, n); (*h).local = o + d * best;
    return true;
  }
  if (p.pos.w >= 3.0) {
    let cloth = p.pos.w == 4.0;
    if (cloth) {
      if (!hit_cloth(prims[k].cache.x, o, d, h, any)) { return false; }
    } else if (!hit_mesh(prims[k].cache.x, o, d, h, any)) { return false; }
    if (any) { return true; }
    var t: Triangle;
    if (cloth) { t = cloth_triangles[(*h).part]; } else { t = triangles[(*h).part]; }
    let side = select(1.0, -1.0, (*h).back);
    let flat_n = side * normalize(cross(t.b.xyz - t.a.xyz, t.c.xyz - t.a.xyz));
    let uv = (*h).uv;
    var n = side * ((1.0 - uv.x - uv.y) * unpack_normal(t.normals.x) + uv.x * unpack_normal(t.normals.y) + uv.y * unpack_normal(t.normals.z));
    // Smoothed normals may point away from the viewer near an outline.
    if (dot(n, d) > -1e-3 * length(n) || dot(n, flat_n) <= 0.0) { n = flat_n; }
    (*h).n = rot(p.rot, normalize(n));
    (*h).flat_n = rot(p.rot, flat_n);
    return true;
  }
  let b = dot(o, d);
  let disc = b * b - dot(o, o) + p.half.x * p.half.x;
  if (disc < 0.0) { return false; }
  let t = -b - sqrt(disc);
  if (t <= 1e-4 || t >= (*h).t) { return false; }
  (*h).t = t; (*h).local = o + d * t; (*h).n = rot(p.rot, (o + d * t) / p.half.x);
  return true;
}

// `range`: bodies to look at. `any`: stop at the first hit, for shadows.
fn trace(range: vec2u, start: f32, o: vec3f, d: vec3f, tmax: f32, time: f32, any: bool) -> Hit {
  var h = Hit(tmax, -1, vec3f(0.0), vec3f(0.0), false, vec3f(0.0), false, 0u, vec2f(0.0));
  let iv = 1.0 / select(d, vec3f(1e-12), abs(d) < vec3f(1e-12));
  for (var i = range.x; i < range.y; i++) {
    let moves = bodies[i].prims.z == 1u;
    if (BOXES && moves && enters(bodies[i].low.xyz, bodies[i].high.xyz, o, iv, h.t) > FAR) { continue; }
    var oo = o;
    var dd = d;
    var q = vec4f(0.0, 0.0, 0.0, 1.0);
    if (moves) {
      let pose = pose_of(i, start, time);
      q = pose.rot;
      oo = rot(inv(q), o - pose.pos);
      dd = rot(inv(q), d);
    }
    for (var k = bodies[i].prims.x; k < bodies[i].prims.y; k++) {
      if (BOXES && !moves && enters(prims[k].low.xyz, prims[k].high.xyz, o, iv, h.t) > FAR) { continue; }
      if (hit_prim(k, oo, dd, &h, any)) {
        h.prim = i32(k);
        if (prims[k].pos.w < 3.0) {
          h.flat_n = h.n;
          h.back = dot(h.n, dd) > 0.0;
        }
        h.n = rot(q, h.n);
        h.flat_n = rot(q, h.flat_n);
        h.moves = moves;
        if (any) { return h; }
      }
    }
  }
  return h;
}

// Reflectance where a ray hit, averaged over `width` meters. w: roughness.
fn look_at(h: Hit, width: f32) -> vec4f {
  let p = prims[h.prim];
  if (p.pos.w == 4.0) { return p.albedo; }
  if (p.pos.w == 3.0) {
    let t = triangles[h.part];
    let look = looks[t.look];
    if (look.texture.x == 0u) { return look.color; }
    let level = log2(max(width * t.c.w * 1024.0, 1.0));
    let c = textureSampleLevel(textures, repeating, texture_at(t, h.uv), look.texture.x - 1u, level);
    return vec4f(look.color.xyz * c.xyz, look.color.w);
  }
  if (p.tiles.x == 0u) { return p.albedo; }
  let a = abs(h.local / p.half.xyz);
  var uv = h.local.xy;
  if (a.x >= a.y && a.x >= a.z) { uv = h.local.zy; } else if (a.y >= a.z) { uv = h.local.xz; }
  let repeats = bitcast<f32>(p.tiles.y);
  let level = log2(max(width * repeats * 1024.0, 1.0));
  let c = textureSampleLevel(textures, repeating, uv * repeats * vec2f(1.0, -1.0), p.tiles.x - 1u, level);
  return vec4f(p.albedo.xyz * c.xyz, p.albedo.w);
}

fn outside(p: Picture, d: vec3f) -> vec3f { return select(p.ground.xyz, p.sky.xyz, d.y >= 0.0); }

// Mean brightness of a flickering lamp while a row is exposed, from `from` for `span` seconds.
fn flicker(f: vec4f, from_s: f32, span: f32) -> f32 {
  let x = 0.5 * f.x * span;
  let blur = select(1.0, sin(x) / x, x > 1e-4);
  return 1.0 + f.y * blur * sin(f.z + f.x * (from_s + 0.5 * span));
}

struct Moment { time: f32, from_s: f32, span: f32 }  // geometry at `time`, light over the exposure
struct Gloss { view: vec3f, alpha: f32 }             // alpha 0: matte

// Irradiance from one lamp in xyz, and what a glossy surface reflects of it toward the viewer.
struct Lit { e: vec3f, gloss: vec3f }
fn lamp_light(p: Picture, range: vec2u, l: Lamp, x: vec3f, n: vec3f, m: Moment, g: Gloss) -> Lit {
  let none = Lit(vec3f(0.0), vec3f(0.0));
  var pos = l.pos.xyz;
  var dir = l.dir.xyz;
  var d: vec3f;
  var dist = FAR;
  var e: vec3f;
  if (l.right.w >= 0.0) {
    let pose = pose_of(u32(l.right.w), p.time.x, m.time);
    pos = pose.pos + rot(pose.rot, pos);
    dir = rot(pose.rot, dir);
  }
  if (l.dir.w == 2.0) {
    let y = pos + l.right.xyz * (2.0 * rnd() - 1.0) + l.up.xyz * (2.0 * rnd() - 1.0);
    let v = y - x;
    dist = length(v);
    d = v / dist;
    let area = 4.0 * length(cross(l.right.xyz, l.up.xyz));
    e = outside(p, d) * area * abs(dot(dir, d)) / (dist * dist);
    dist = FAR;
  } else {
    let r = l.pos.w * sqrt(rnd());
    let a = 2.0 * PI * rnd();
    let b = basis(dir);
    let offset = b[0] * r * cos(a) + b[1] * r * sin(a);
    if (l.dir.w == 1.0) {
      d = normalize(offset - dir);
      e = l.flux.xyz;
    } else {
      let v = pos + offset - x;
      dist = length(v);
      d = v / dist;
      let cl = -dot(dir, d);
      if (cl <= 0.0) { return none; }
      e = l.flux.xyz * pow(cl, l.flux.w) / (dist * dist) * flicker(l.flicker, m.from_s, m.span);
    }
  }
  let cs = dot(n, d);
  if (cs <= 0.0) { return none; }
  if (trace(range, p.time.x, x, d, dist - 1e-3, m.time, true).prim >= 0) { return none; }
  e *= cs;
  if (g.alpha == 0.0) { return Lit(e, vec3f(0.0)); }
  // GGX with Smith shadowing, for a plain dielectric.
  let h = normalize(d + g.view);
  let nh = max(dot(n, h), 0.0);
  let nv = max(dot(n, g.view), 1e-3);
  let a2 = g.alpha * g.alpha;
  let den = nh * nh * (a2 - 1.0) + 1.0;
  let shadow = cs * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(cs * cs * (1.0 - a2) + a2);
  return Lit(e, e * fresnel(max(dot(d, h), 0.0)) * a2 / (PI * den * den) * 0.5 / shadow);
}
fn fresnel(c: f32) -> f32 { return 0.04 + 0.96 * pow(1.0 - c, 5.0); }

fn one_of(p: Picture, range: vec2u, lo: u32, hi: u32, x: vec3f, n: vec3f, m: Moment) -> vec3f {
  if (hi == lo) { return vec3f(0.0); }
  let i = lo + min(u32(rnd() * f32(hi - lo)), hi - lo - 1u);
  return f32(hi - lo) * lamp_light(p, range, lamps[i], x, n, m, Gloss(vec3f(0.0), 0.0)).e;
}

// Sunlight that came in through a window and bounced off the first thing it hit: rarely found by
// rays from x, since the sunlit patch is small, but far brighter than the rest of the room.
fn sunlit_patch(p: Picture, range: vec2u, x: vec3f, n: vec3f) -> vec3f {
  var e = vec3f(0.0);
  let sun = lamps[p.lamps.y];
  for (var w = p.lamps.x; w < p.lamps.y; w++) {
    let l = lamps[w];
    let at = l.pos.xyz + l.right.xyz * (2.0 * rnd() - 1.0) + l.up.xyz * (2.0 * rnd() - 1.0);
    if (trace(range, p.time.x, at, -sun.dir.xyz, FAR, 0.0, true).prim >= 0) { continue; }
    let h = trace(range, p.time.x, at, sun.dir.xyz, FAR, 0.0, false);
    if (h.prim < 0) { continue; }
    let y = at + sun.dir.xyz * h.t + h.flat_n * 1e-4;
    let v = y - x;
    let dist = length(v);
    let d = v / dist;
    let cx = dot(n, d);
    let cy = -dot(h.n, d);
    if (cx <= 0.0 || cy <= 0.0) { continue; }
    if (trace(range, p.time.x, x, d, dist - 1e-3, 0.0, true).prim >= 0) { continue; }
    let lumens = sun.flux.xyz * 4.0 * length(cross(l.right.xyz, l.up.xyz)) * abs(dot(l.dir.xyz, sun.dir.xyz));
    e += lumens * look_at(h, 0.2).xyz / PI * cx * cy / max(dist * dist, 0.04);
  }
  return e;
}

// The stored light has a grid per box face. prims.cache: first texel, then cells along x, y, z.
fn grid(c: vec4u, axis: u32) -> vec2u {
  return select(select(c.yz, c.yw, axis == 1u), c.zw, axis == 0u);
}
fn face_start(c: vec4u, face: u32) -> u32 {
  let nx = c.z * c.w;
  let ny = c.y * c.w;
  let nz = c.y * c.z;
  let axis = face / 2u;
  let side = face & 1u;
  if (axis == 0u) { return side * nx; }
  if (axis == 1u) { return 2u * nx + side * ny; }
  return 2u * (nx + ny) + side * nz;
}
fn stored_in_air(p: Picture, x: vec3f, n: vec3f) -> vec3f {
  let last = vec3f(p.grid.xyz) - 1.0;
  let g = clamp((x - p.grid_low.xyz) / p.grid_step.xyz, vec3f(0.0), last);
  let i = min(vec3u(g), p.grid.xyz - 2u);
  let t = g - vec3f(i);
  let w = n * n;
  let faces = select(vec3u(0u, 2u, 4u), vec3u(1u, 3u, 5u), n > vec3f(0.0));
  var sum = vec4f(0.0);
  for (var k = 0u; k < 8u; k++) {
    let o = vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u);
    let f = mix(1.0 - t, t, vec3f(o));
    let c = i + o;
    let at = p.grid.w + 6u * (c.x + p.grid.x * (c.y + p.grid.y * c.z));
    sum += f.x * f.y * f.z * (w.x * cache[at + faces.x] + w.y * cache[at + faces.y] + w.z * cache[at + faces.z]);
  }
  return sum.xyz / max(sum.w, 1e-3);
}
fn stored(p: Picture, prim: Prim, local: vec3f, x: vec3f, n: vec3f, moves: bool) -> vec3f {
  if (moves || prim.pos.w != 0.0) {
    if (p.grid.x > 0u) { return stored_in_air(p, x, n); }  // light at the arena's center, by direction
    let s = p.scene.z;
    let w = n * n;
    return w.x * cache[s + select(0u, 1u, n.x > 0.0)].xyz
      + w.y * cache[s + select(2u, 3u, n.y > 0.0)].xyz
      + w.z * cache[s + select(4u, 5u, n.z > 0.0)].xyz;
  }
  let q = local / prim.half.xyz;
  let a = abs(q);
  var axis = 2u;
  var uv = q.xy;
  if (a.x >= a.y && a.x >= a.z) { axis = 0u; uv = q.yz; } else if (a.y >= a.z) { axis = 1u; uv = q.xz; }
  let face = 2u * axis + select(0u, 1u, q[axis] > 0.0);
  let m = grid(prim.cache, axis);
  let g = clamp((uv * 0.5 + 0.5) * vec2f(m) - 0.5, vec2f(0.0), vec2f(m) - 1.0);
  let i = vec2u(g);
  let j = min(i + 1u, m - 1u);
  let t = g - vec2f(i);
  let o = p.scene.z + prim.cache.x + face_start(prim.cache, face);
  // w is the part of a texel that isn't buried in something standing on it.
  let sum = cache[o + i.y * m.x + i.x] * (1.0 - t.x) * (1.0 - t.y)
    + cache[o + i.y * m.x + j.x] * t.x * (1.0 - t.y)
    + cache[o + j.y * m.x + i.x] * (1.0 - t.x) * t.y
    + cache[o + j.y * m.x + j.x] * t.x * t.y;
  return sum.xyz / max(sum.w, 1e-3);
}

// Light that arrives at a texel after bouncing, plus daylight: the mean over many paths. The texels of
// a group run in step, so each starts its next path as soon as one ends instead of waiting for the
// longest path of the group.
@compute @workgroup_size(64)
fn bake(@builtin(global_invocation_id) g: vec3u) {
  let id = g.x + g.y * 4194240u;
  if (id >= P.texels) { return; }
  let t = texels[id];
  let p = jobs[t.picture].picture;
  let range = vec2u(p.scene.x, p.scene.x + 1u);
  let now = Moment(0.0, 0.0, 1e6);  // so long that flicker averages out
  // The sun is always the first lamp.
  let sunny = p.sky.w == 1.0 && p.lamps.y < p.lamps.z && lamps[p.lamps.y].dir.w == 1.0;
  let side = select(-1.0, 1.0, (t.face & 1u) == 1u);
  let axis = t.face / 2u;
  var normal = vec3f(0.0);
  normal[axis] = side;
  var slot = p.scene.z + t.face;
  var at = vec3f(0.0, 0.1, 0.0);
  var cells = vec2u(0u);
  if (t.prim == GRID) {
    let c = vec3u(t.index % p.grid.x, (t.index / p.grid.x) % p.grid.y, t.index / (p.grid.x * p.grid.y));
    at = p.grid_low.xyz + vec3f(c) * p.grid_step.xyz;
    slot = p.grid.w + 6u * t.index + t.face;
  } else if (t.prim != PROBE) {
    let cache = prims[t.prim].cache;
    cells = grid(cache, axis);
    slot = p.scene.z + cache.x + face_start(cache, t.face) + t.index;
    normal = rot(prims[t.prim].rot, normal);
  }
  // Every texel uses the same random numbers, so that what is left of the noise varies smoothly
  // over a wall instead of speckling it.
  rng = pcg(t.face);
  // Sunlight on a small patch of the room is harder to find.
  let rays = P.rays * select(1u, 4u, p.sky.w == 1.0);
  let side_rays = u32(sqrt(f32(rays)) + 0.5);
  var sum = vec4f(0.0);
  var ray = 0u;
  var bounce = 0u;
  var x: vec3f;
  var n: vec3f;
  var f: vec3f;
  var e: vec3f;
  var first: vec2f;  // picks the first direction
  loop {
    let starts = bounce == 0u;
    if (starts) {
      if (t.prim != PROBE) { rng = pcg(ray + pcg(t.face)); }
      first = (vec2f(f32(ray % side_rays), f32(ray / side_rays)) + vec2f(rnd(), rnd())) / f32(side_rays);
      if (t.prim == PROBE) { rng = pcg(ray + pcg(t.face)); }
      x = at;
      n = normal;
      f = vec3f(1.0);
      e = vec3f(0.0);
      if (cells.x > 0u) {
        let c = (vec2f(f32(t.index % cells.x), f32(t.index / cells.x)) + vec2f(rnd(), rnd())) / vec2f(cells) * 2.0 - 1.0;
        var l = vec3f(c, side);
        if (axis == 0u) { l = vec3f(side, c); } else if (axis == 1u) { l = vec3f(c.x, side, c.y); }
        x = prims[t.prim].pos.xyz + rot(prims[t.prim].rot, l * prims[t.prim].half.xyz) + normal * 1e-3;
      }
    } else {
      e += f * one_of(p, range, p.lamps.x, p.lamps.y, x, n, now);
      // What the sun lights directly here, `sunlit_patch` has counted one bounce earlier.
      e += f * one_of(p, range, p.lamps.y + u32(sunny), p.lamps.z, x, n, now);
    }
    if (sunny) { e += f * sunlit_patch(p, range, x, n); }
    if (starts) {
      for (var w = p.lamps.x; w < p.lamps.y; w++) {
        e += lamp_light(p, range, lamps[w], x, n, now, Gloss(vec3f(0.0), 0.0)).e;
      }
    }
    var ends = bounce == 12u;
    var buried = false;
    if (!ends) {
      var u = first;
      if (!starts) { u = vec2f(rnd(), rnd()); }
      let d = cosine(n, u);
      let h = trace(range, p.time.x, x, d, FAR, 0.0, false);
      if (h.prim < 0) {
        if (p.sky.w == 0.0) { e += f * PI * outside(p, d); }
        ends = true;
      } else if (h.back) {
        buried = starts;
        ends = true;
      } else {
        let albedo = look_at(h, 0.2).xyz;
        let survive = clamp(max(albedo.x, max(albedo.y, albedo.z)), 0.05, 0.95);
        if (bounce > 1u) {
          ends = rnd() > survive;
          f /= survive;
        }
        f *= albedo;
        x += d * h.t + h.flat_n * 1e-4;
        n = h.n;
        bounce++;
      }
    }
    if (ends) {
      if (!buried) { sum += vec4f(e, 1.0); }
      bounce = 0u;
      ray++;
      if (ray == rays) { break; }
    }
  }
  // w: the part that isn't inside of something.
  if (t.prim == PROBE) { sum = vec4f(sum.xyz / max(sum.w, 1.0), 1.0); } else { sum /= f32(rays); }
  cache[slot] = sum;
}

struct Pixel { p: u32, x: u32, y: u32, ok: bool }
fn pixel(group: vec3u, local: vec3u) -> Pixel {
  let size = jobs[0].picture.size;  // the same for a whole batch
  let across = (size.x + 7u) / 8u;
  let down = (size.y + 7u) / 8u;
  let tile = group.x + group.y * 32768u;
  let i = tile % (across * down);
  let px = Pixel(tile / (across * down), (i % across) * 8u + local.x, (i / across) * 8u + local.y, false);
  return Pixel(px.p, px.x, px.y, px.p < P.pictures && px.x < size.x && px.y < size.y);
}
fn pixel_index(i: u32, x: u32, y: u32) -> u32 { return (i * jobs[0].picture.size.y + y) * jobs[0].picture.size.x + x; }
fn zone_index(i: u32, z: u32) -> u32 { return P.pictures * jobs[0].picture.size.x * jobs[0].picture.size.y + i * ZX * ZY + z; }

// How far away is what `luminance` saw last.
var<private> seen_at: f32;
fn luminance(p: Picture, range: vec2u, o: vec3f, d: vec3f, m: Moment, u: vec2f) -> vec3f {
  var h = trace(range, p.time.x, o, d, FAR, m.time, false);
  // Lamps seen directly.
  var glow = vec3f(-1.0);
  for (var i = p.lamps.y; i < p.lamps.w; i++) {
    let l = lamps[i];
    if (l.dir.w == 1.0) {
      let c = -dot(d, l.dir.xyz);
      if (h.prim < 0 && c > 0.0 && length(d + c * l.dir.xyz) < l.pos.w) { glow = l.flux.xyz / (PI * l.pos.w * l.pos.w); }
      continue;
    }
    var pos = l.pos.xyz;
    var dir = l.dir.xyz;
    if (l.right.w >= 0.0) {
      let pose = pose_of(u32(l.right.w), p.time.x, m.time);
      pos = pose.pos + rot(pose.rot, pos);
      dir = rot(pose.rot, dir);
    }
    let c = -dot(d, dir);
    if (c <= 1e-3) { continue; }
    let t = -dot(pos - o, dir) / c;
    if (t > 1e-3 && t < h.t && distance(o + d * t, pos) < l.pos.w) {
      h.t = t;
      glow = l.flux.xyz * pow(c, l.flux.w - 1.0) / (PI * l.pos.w * l.pos.w) * flicker(l.flicker, m.from_s, m.span);
    }
  }
  seen_at = h.t;
  if (glow.x >= 0.0) { return glow; }
  if (h.prim < 0) { return outside(p, d); }

  let prim = prims[h.prim];
  let x = o + d * h.t + h.flat_n * 1e-4;
  // A pixel covers more of a surface that is far away or seen from the side.
  let pixel = 2.0 * p.optics.x / f32(p.size.x) * p.lens.x * h.t;
  let look = look_at(h, 0.7 * pixel / sqrt(max(dot(h.n, -d), 0.05)));
  let alpha = look.w * look.w;
  let g = Gloss(-d, alpha);
  var e = stored(p, prim, h.local, x, h.n, h.moves) * p.time.w;
  var gloss = vec3f(0.0);
  for (var i = p.lamps.y; i < p.lamps.w; i++) {
    let lit = lamp_light(p, range, lamps[i], x, h.n, m, g);
    e += lit.e;
    gloss += lit.gloss;
  }
  // Lamps that move are not in the stored light: follow a ray from each to where it lands, and
  // from there to here.
  for (var i = p.lamps.z; i < p.lamps.w; i++) {
    let l = lamps[i];
    let pose = pose_of(u32(l.right.w), p.time.x, m.time);
    let c = pow(rnd(), 1.0 / (l.flux.w + 1.0));
    let s = sqrt(1.0 - c * c);
    let a = 2.0 * PI * rnd();
    let from_lamp = pose.pos + rot(pose.rot, l.pos.xyz);
    let ray = basis(rot(pose.rot, l.dir.xyz)) * vec3f(s * cos(a), s * sin(a), c);
    let spot = trace(range, p.time.x, from_lamp + ray * 1e-4, ray, FAR, m.time, false);
    if (spot.prim < 0) { continue; }
    let y = from_lamp + ray * spot.t + spot.flat_n * 1e-4;
    let v = y - x;
    let dist = length(v);
    let w = v / dist;
    let cx = dot(h.n, w);
    let cy = -dot(spot.n, w);
    if (cx <= 0.0 || cy <= 0.0) { continue; }
    if (trace(range, p.time.x, x, w, dist - 1e-3, m.time, true).prim >= 0) { continue; }
    let lumens = l.flux.xyz * 2.0 * PI / (l.flux.w + 1.0);
    // Very close to the spot its own light dominates; the limit avoids specks there.
    e += lumens * look_at(spot, 0.02).xyz / PI * cx * cy / max(dist * dist, 0.01);
  }
  var mirrored = 0.0;
  if (alpha > 0.0) {
    // Samples only the microfacets that are visible from here (Dupuy and Benyoub 2023). Others
    // would mostly reflect into the surface at shallow angles, which shows as black specks.
    let frame = basis(h.n);
    let view = -d * frame;
    let cap = normalize(vec3f(alpha * view.xy, view.z));
    let z = (1.0 - u.x) * (1.0 + cap.z) - cap.z;
    let s = sqrt(max(1.0 - z * z, 0.0));
    let half = cap + vec3f(s * cos(2.0 * PI * u.y), s * sin(2.0 * PI * u.y), z);
    let facet = frame * normalize(vec3f(alpha * half.xy, max(half.z, 1e-6)));
    let r = reflect(d, facet);
    mirrored = fresnel(max(dot(facet, -d), 0.0));
    let nl = dot(r, h.n);
    if (nl > 0.0) {
      let nv = max(view.z, 1e-3);
      let sv = sqrt(nv * nv * (1.0 - alpha * alpha) + alpha * alpha);
      let sl = sqrt(nl * nl * (1.0 - alpha * alpha) + alpha * alpha);
      let strength = mirrored * nl * (nv + sv) / (nl * sv + nv * sl);
      let next = trace(range, p.time.x, x, r, FAR, m.time, false);
      if (next.prim < 0) {
        gloss += strength * outside(p, r);
      } else {
        let y = x + r * next.t + next.flat_n * 1e-4;
        let np = prims[next.prim];
        let ne = stored(p, np, next.local, y, next.n, next.moves) * p.time.w
          + one_of(p, range, p.lamps.y, p.lamps.w, y, next.n, m);
        gloss += strength * look_at(next, 0.05).xyz / PI * ne;
      }
    }
  }
  return look.xyz / PI * e * (1.0 - mirrored) + gloss;
}

// Light scattered by dust at x, once and equally in all directions, with the albedo of desert dust.
fn dust_glow(p: Picture, range: vec2u, x: vec3f, m: Moment) -> vec3f {
  let n = vec3f(0.57735027);
  // Irradiance from two sides makes up half of the light that passes x.
  var e = 2.0 * p.time.w * (stored(p, prims[0], n, x, n, true) + stored(p, prims[0], n, x, -n, true));
  for (var i = p.lamps.y; i < p.lamps.w; i++) {
    let l = lamps[i];
    var toward = -l.dir.xyz;
    if (l.dir.w != 1.0) {
      var pos = l.pos.xyz;
      if (l.right.w >= 0.0) {
        let pose = pose_of(u32(l.right.w), p.time.x, m.time);
        pos = pose.pos + rot(pose.rot, pos);
      }
      toward = normalize(pos - x);
    }
    e += lamp_light(p, range, l, x, toward, m, Gloss(vec3f(0.0), 0.0)).e;
  }
  return vec3f(0.95, 0.945, 0.92) * e / (4.0 * PI);
}
// What is seen `distance` away, through dust that shines at one random place in between.
fn through_dust(p: Picture, range: vec2u, o: vec3f, d: vec3f, seen: vec3f, distance: f32, m: Moment) -> vec3f {
  let haze = p.grid_step.w;
  let left = exp(-haze * distance);
  let at = -log(1.0 - rnd() * (1.0 - left)) / haze;
  return seen * left + (1.0 - left) * dust_glow(p, range, o + d * at, m);
}

fn shading(i: u32, x: u32, y: u32) -> f32 {
  let size = vec2f(jobs[i].picture.size.xy);
  let optics = jobs[i].picture.optics.xy;
  let uv = (vec2f(f32(x), f32(y)) + 0.5) / size * 2.0 - 1.0;
  let k = clamp(length(uv * optics) / length(optics), 0.0, 1.0) * 15.0;
  let a = min(u32(k), 14u);
  return mix(jobs[i].curves.shading[a / 4u][a % 4u], jobs[i].curves.shading[(a + 1u) / 4u][(a + 1u) % 4u], k - f32(a));
}

@compute @workgroup_size(8, 8)
fn render(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let px = pixel(group, local);
  if (!px.ok) { return; }
  let p = jobs[px.p].picture;
  let range = p.scene.xy;
  rng = pcg(px.x + pcg(px.y + pcg(p.size.w)));
  let side = u32(sqrt(f32(p.size.z)) + 0.5);
  let spin = rnd();
  let turn = vec2f(rnd(), rnd());
  var seen = vec3f(0.0);
  var scattered = 0.0;
  // No pixel reads more than full, so a sample needs no more either: it keeps edges of lamps clean.
  let gray = p.response * vec3f(1.0);
  let full = p.noise.w * shading(px.p, px.x, px.y) / min(gray.x, min(gray.y, gray.z));
  for (var s = 0u; s < p.size.z; s++) {
    let j = (vec2f(f32(s % side), f32(s / side)) + vec2f(rnd(), rnd())) / f32(side);
    let uv = (vec2f(f32(px.x), f32(px.y)) + j) / vec2f(p.size.xy);
    let mm = (uv * 2.0 - 1.0) * vec2f(1.0, -1.0) * p.optics.xy;
    let r2 = dot(mm, mm);
    let r = sqrt(r2);
    let angle = r * (p.lens.x + r2 * (p.lens.y + r2 * (p.lens.z + r2 * p.lens.w)));
    let toward = vec3f(mm * sin(angle) / max(r, 1e-6), -cos(angle));
    let read_at = -p.time.y * (1.0 - uv.y);
    let m = Moment(read_at - p.time.z * fract(spin + f32(s) * 0.61803399), read_at - p.time.z, p.time.z);
    let pose = pose_of(u32(p.mount_pos.w), p.time.x, m.time);
    let q = p.mount_rot;
    let a = 2.0 * PI * rnd();
    let aperture = p.optics.z * sqrt(rnd()) * vec3f(cos(a), sin(a), 0.0);
    let d = normalize(toward * p.optics.w / cos(angle) - aperture);
    let o = pose.pos + rot(pose.rot, p.mount_pos.xyz + rot(q, aperture));
    let toward_scene = rot(pose.rot, rot(q, d));
    var l = luminance(p, range, o, toward_scene, m,
      fract(turn + f32(s) * vec2f(0.7548777, 0.5698403)));
    if (DUSTY && p.grid_step.w > 0.0) { l = through_dust(p, range, o, toward_scene, l, seen_at, m); }
    seen += min(l, vec3f(full));
    scattered += dot(l, LUMINANCE);
  }
  light[pixel_index(px.p, px.x, px.y)] = vec4f(seen, scattered) / f32(p.size.z);
}

fn zone_bounds(z: u32) -> vec4u {
  let size = jobs[0].picture.size.xy;
  let at = vec2u(z % ZX, z / ZX);
  return vec4u(at * size / vec2u(ZX, ZY), (at + 1u) * size / vec2u(ZX, ZY));
}

// Mean of every zone: of the light before `develop`, of the sensor levels after it.
@compute @workgroup_size(64)
fn zones(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x / (ZX * ZY);
  let z = g.x % (ZX * ZY);
  if (i >= P.pictures) { return; }
  let b = zone_bounds(z);
  var sum = vec4f(0.0);
  for (var y = b.y; y < b.w; y++) {
    for (var x = b.x; x < b.z; x++) { sum += light[pixel_index(i, x, y)]; }
  }
  let mean = sum / f32((b.z - b.x) * (b.w - b.y));
  light[zone_index(i, z)] = mean;
  let o = jobs[i].picture.scene.w + jobs[0].picture.size.x * jobs[0].picture.size.y + 3u * z;
  output[o] = bitcast<u32>(mean.x);
  output[o + 1u] = bitcast<u32>(mean.y);
  output[o + 2u] = bitcast<u32>(mean.z);
}

@compute @workgroup_size(8, 8)
fn develop(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let px = pixel(group, local);
  if (!px.ok) { return; }
  let p = jobs[px.p].picture;
  let i = pixel_index(px.p, px.x, px.y);
  rng = pcg(px.x + pcg(px.y + pcg(p.size.w ^ 0x9e3779b9u)));

  // Light that scatters in the lens: strongest near its source.
  let at = (vec2f(f32(px.x), f32(px.y)) + 0.5) / f32(p.size.x);
  // Dust on the lens scatters what it doesn't absorb, most where it lies thickest.
  let off = at - p.dirt.xy;
  let dust = p.dirt.w * exp(-dot(off, off) / (2.0 * p.dirt.z * p.dirt.z));
  let glare = min(p.ground.w + dust, 1.0);
  var haze = 0.0;
  var weights = 0.0;
  if (glare > 0.0) {
    for (var z = 0u; z < ZX * ZY; z++) {
      let c = (vec2f(f32(z % ZX), f32(z / ZX)) + 0.5) / f32(ZX) * vec2f(1.0, f32(p.size.y) * f32(ZX) / (f32(p.size.x) * f32(ZY)));
      let w = 1.0 / (dot(c - at, c - at) + 0.01);
      weights += w;
      haze += w * light[zone_index(px.p, z)].w;
    }
    haze *= glare / weights;
  }
  let dark = shading(px.p, px.x, px.y);
  let exact = p.response * (light[i].xyz * (1.0 - glare) + haze) * (1.0 - DUST_ABSORBS * dust) / dark;
  // Half of the sensor's pixels are green, a quarter red and a quarter blue.
  let count = p.noise.z * vec3f(0.25, 0.5, 0.25);
  let sigma = sqrt((p.noise.x * max(exact, vec3f(0.0)) + p.noise.y) / count);
  let level = clamp(exact + sigma * vec3f(gauss(), gauss(), gauss()), vec3f(0.0), vec3f(p.noise.w));
  light[i] = vec4f(level, 1.0);

  let corrected = level * (1.0 + (dark - 1.0) * p.balance.w) / p.noise.w;
  let rgb = clamp(p.correction * min(corrected * p.balance.xyz, vec3f(1.0)), vec3f(0.0), vec3f(1.0));
  var word = 255u << 24u;
  for (var c = 0u; c < 3u; c++) {
    let k = sqrt(rgb[c]) * 63.0;
    let a = min(u32(k), 62u);
    let v = mix(jobs[px.p].curves.tone[a / 4u][a % 4u], jobs[px.p].curves.tone[(a + 1u) / 4u][(a + 1u) % 4u], k - f32(a));
    word |= u32(v * 255.0 + 0.5) << (8u * c);
  }
  output[p.scene.w + px.y * p.size.x + px.x] = word;
}
