"""What the card runs: the studio picture, the shadow, the measurement and the last step to the finished picture."""

UNITS = {"Diffuse": 0, "Normal": 1, "Glow": 2, "Palette": 3, "Environment": 4, "Mask": 5, "Shine": 6, "Shade": 7, "Light": 0}     # of the textures

STUDIO_VERTEX = """#version 330
layout(location = 0) in vec3 pos; layout(location = 1) in vec3 normal; layout(location = 2) in vec2 uv; layout(location = 3) in vec4 color;
uniform mat4 Camera; uniform mat4 Shadow; uniform vec3 Eye; uniform float Push;
out vec3 P; out vec3 N; out vec2 UV; out vec4 C; out vec4 S;
void main() {
  P = pos; N = normal; UV = uv; C = color; S = Shadow * vec4(pos + normal * 0.25, 1);
  gl_Position = Camera * vec4(pos + normalize(pos - Eye) * Push, 1);   // skin steps back a little, so tight cloth stays on top
}"""

STUDIO_FRAGMENT = """#version 330
in vec3 P; in vec3 N; in vec2 UV; in vec4 C; in vec4 S; out vec4 Out;
uniform sampler2D Diffuse; uniform sampler2D Normal; uniform sampler2D Glow; uniform sampler2D Palette; uniform samplerCube Environment;
uniform sampler2D Mask; uniform sampler2D Shine; uniform sampler2DShadow Shade;
uniform vec3 Eye; uniform mat3 View;       // rows: right, up, towards the eye
uniform mat3 Turn; uniform int Flags; uniform float Test; uniform float Alpha;
uniform vec4 Specular;                     // colour, strength
uniform float Gloss; uniform float Mirror; uniform vec3 Emit; uniform vec3 Tint; uniform vec4 Falloff; uniform float Power;
const int MANNEQUIN = 1, MODEL = 2, GLOW = 4, SPECULAR = 8, ENV = 16, MASK = 32, HAIR = 64, EFFECT = 128, PALETTE = 256, PALETTE_A = 512,
  FALLOFF = 1024, ADD = 2048, PBR = 4096, OWN = 8192, SHINE = 16384, CUBE = 32768, SOLID = 65536;      // draw.F
const vec3 KEY = normalize(vec3(-0.55, 0.65, 0.75)), FILL = normalize(vec3(0.85, 0.1, 0.6)), RIM = normalize(vec3(0.35, 0.6, -0.75));

vec3 linear(vec3 c) { return pow(max(c, 0.0), vec3(2.2)); }
float box(vec3 d, vec3 at, float wide, float soft) { return smoothstep(wide - soft, wide + soft, dot(d, at)); }
// the lamps of the studio as a mirror sees them
float studio(vec3 d, float rough) {
  float soft = 0.03 + 0.45 * rough;
  return mix(0.10, 0.55, smoothstep(-0.7, 0.9, d.y)) + 2.6 * box(d, KEY, 0.86, soft) / (1.0 + 2.0 * rough) + 1.3 * box(d, FILL, 0.90, soft) / (1.0 + 2.0 * rough) + 1.2 * box(d, RIM, 0.8, soft) / (1.0 + 2.0 * rough);
}
float lit() {
  float sum = 0.0; vec3 q = S.xyz / S.w * 0.5 + 0.5;
  for (int i = -2; i <= 2; i++) for (int j = -2; j <= 2; j++) sum += texture(Shade, vec3(q.xy + vec2(i, j) * 0.0016, q.z - 0.002));
  return sum / 25.0;
}
void main() {
  vec4 base = texture(Diffuse, UV); vec3 V = normalize(Eye - P), n = normalize(N);
  if ((Flags & EFFECT) != 0) {
    float fall = 1.0;
    if ((Flags & FALLOFF) != 0) fall = mix(Falloff.z, Falloff.w, smoothstep(0.0, 1.0, clamp((abs(dot(n, V)) - Falloff.x) / min(Falloff.y - Falloff.x, -1e-5), 0.0, 1.0)));
    float a = base.a * Alpha * C.a * fall; vec3 c = base.rgb * Emit * C.rgb;
    if ((Flags & PALETTE) != 0) c = texture(Palette, clamp(vec2(base.g, Emit.r * C.r), 0.004, 0.996)).rgb;
    if ((Flags & PALETTE_A) != 0) a = texture(Palette, clamp(vec2(base.a, a), 0.004, 0.996)).a;
    if (Test > 0.0 && a < Test) discard;
    a = clamp(a, 0.0, 1.0); Out = vec4(linear(c * min(Power, 2.0)) * a, (Flags & ADD) != 0 ? 0.0 : a); return;
  }
  float alpha = base.a * C.a * Alpha; if ((Flags & MANNEQUIN) != 0) alpha = 1.0;
  if (alpha < Test) discard; if ((Flags & SOLID) != 0) alpha = 1.0;
  vec4 map = texture(Normal, UV); float gloss = (Flags & SHINE) != 0 ? texture(Shine, UV).r : map.a;
  if ((Flags & MODEL) != 0) n = normalize(Turn * (map.xzy * 2.0 - 1.0));
  else {
    vec3 t = map.xyz * 2.0 - 1.0; t.z = sqrt(max(1.0 - dot(t.xy, t.xy), 0.01)); if (!gl_FrontFacing) n = -n;
    vec3 px = dFdx(P), py = dFdy(P); vec2 ux = dFdx(UV), uy = dFdy(UV); vec3 a = cross(py, n), b = cross(n, px);
    vec3 X = a * ux.x + b * uy.x, Y = a * ux.y + b * uy.y; float s = inversesqrt(max(max(dot(X, X), dot(Y, Y)), 1e-20)) * (dot(cross(px, py), n) < 0.0 ? -1.0 : 1.0);
    n = normalize(X * s * t.x + Y * s * t.y + n * t.z);
  }
  vec3 color = base.rgb * C.rgb;
  if ((Flags & HAIR) != 0) color = base.rgb * mix(vec3(1), Tint, C.g);
  color = linear(color);
  if ((Flags & MANNEQUIN) != 0) { color = Tint; n = normalize(N) * (gl_FrontFacing ? 1.0 : -1.0); }
  vec3 m = View * n, v = View * V, r = reflect(-v, m); float shade = lit(), key = max(dot(m, KEY), 0.0) * mix(0.25, 1.0, shade);
  float light = 0.95 * key + 0.35 * max(dot(m, FILL), 0.0) + 0.35 * max(dot(m, RIM), 0.0) + mix(0.28, 0.55, m.y * 0.5 + 0.5);
  vec3 c;
  if ((Flags & PBR) != 0) {
    vec4 q = texture(Mask, UV); float rough = clamp(q.r, 0.05, 1.0); vec3 f0 = mix(vec3(0.04), color, q.g); float fres = pow(1.0 - clamp(dot(v, m), 0.0, 1.0), 5.0) * (1.0 - rough);
    c = (color * (1.0 - q.g) * light + (f0 + (1.0 - f0) * fres) * studio(r, rough) * mix(0.5, 1.0, shade)) * q.b;
  } else {
    c = color * light;
    if ((Flags & ENV) != 0) {
      float k = ((Flags & MASK) != 0 ? texture(Mask, UV).r : gloss) * Mirror; vec3 e = (Flags & CUBE) != 0 ? linear(textureLod(Environment, reflect(-V, n), 1.0).rgb) * 1.6 : vec3(0.35);
      k = clamp(k, 0.0, 1.5); c += k * (0.35 * e + 0.65 * studio(r, 0.35) * mix(vec3(0.5), color * 2.0, 0.6)) * mix(0.5, 1.0, shade);
    }
    if ((Flags & SPECULAR) != 0) {
      float s = 0.0, p = max(Gloss, 4.0);
      s += pow(max(dot(m, normalize(v + KEY)), 0.0), p) * mix(0.2, 1.0, shade) + 0.5 * pow(max(dot(m, normalize(v + FILL)), 0.0), p) + 0.5 * pow(max(dot(m, normalize(v + RIM)), 0.0), p);
      c += s * gloss * min(Specular.a, 4.0) * 0.4 * Specular.rgb;
    }
    if ((Flags & (GLOW | OWN)) != 0) c += linear(min(Emit, vec3(2.0)) * ((Flags & GLOW) != 0 ? texture(Glow, UV).rgb : base.rgb));
  }
  Out = vec4(c * alpha, (Flags & ADD) != 0 ? 0.0 : alpha);
}"""

FLAT_VERTEX = """#version 330
layout(location = 0) in vec3 pos; layout(location = 2) in vec2 uv; layout(location = 3) in vec4 color; layout(location = 4) in float region;
uniform mat4 Camera; uniform float Push; out vec2 UV; out float A; flat out float Region; out vec3 At;
void main() { At = pos; UV = uv; A = color.a; Region = region; gl_Position = Camera * vec4(pos, 1); gl_Position.z += Push; }"""

# the measurement: a number per region of bare skin, another for everything else; second the spot it is (model.SPOTS), by its place in the skin's texture
FLAT_FRAGMENT = """#version 330
in vec2 UV; in float A; flat in float Region; in vec3 At; out vec4 Out;
uniform sampler2D Diffuse; uniform float Test; uniform float Alpha;
uniform vec4 Spots[5]; uniform int Skin;                    // middle and radii; Skin: 0 none, -1 look at the spots, -2 a head, else all of it is this one
const float Middle[11] = float[](0.0, 0.0, 100.0, 82.0, 71.0, 96.0, 80.0, 0.0, 52.0, 21.0, 0.0);      // height that parts a region in halves
const int SPOT[5] = int[](1, 2, 3, 4, 4);
void main() {
  if (Test > 0.0 && texture(Diffuse, UV).a * A * Alpha < Test) discard;
  int spot = max(Skin, 0);
  for (int i = 0; i < 5 && Skin == -1; ++i) if (length((UV - Spots[i].xy) / Spots[i].zw) < 1.0) spot = SPOT[i];
  if (Skin == -2 && Region == 0.0 && At.y > 2.0 && At.z < 127.5)
    spot = At.z > 121.5 && At.z < 125.0 && abs(At.x) < 4.6 ? 6 : At.z > 116.5 && At.z < 119.5 && abs(At.x) < 2.6 ? 7 : 8;
  Out = vec4(Region / 255.0, spot / 255.0, Region < 11.0 && At.z > Middle[int(Region)] ? 1.0 : 0.0, 0); }"""

FINISH_VERTEX = """#version 330
out vec2 At; void main() { At = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0; gl_Position = vec4(At * 2.0 - 1.0, 0, 1); }"""

# light above the shoulder is bent, not cut, so shiny steel keeps its shape
FINISH_FRAGMENT = """#version 330
in vec2 At; out vec4 Out; uniform sampler2D Light;
void main() {
  vec3 c = texture(Light, vec2(At.x, 1.0 - At.y)).rgb; vec3 x = max(c - 0.7, 0.0); c = min(c, 0.7) + 0.3 * x / (x + 0.3);
  Out = vec4(mix(12.92 * c, 1.055 * pow(max(c, 1e-5), vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)), 1);
}"""
