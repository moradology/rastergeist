// The same paged level walk feeds the standalone and MapLibre colour ports.
// Each binding has its own page table, physical window and integer/float sampler.
import {
  BG,
  PAGED_RGBA_SAMPLING_GLSL,
  PAGED_SAMPLING_GLSL,
  TILE_VS,
  PAGED_SCALAR_FS,
  PAGED_RGBA_FS,
  expressionBinding,
  pagedFilter,
  program,
  programUniforms,
} from "./programs.js";
import {
  EXPR_BLOCK_BYTES,
  GPU_DTYPE,
  MAX_RAW_INPUTS,
  expressionGLSL,
  expressionShape,
} from "./expr_glsl.js";
import { ExpressionRing, ShaderCache } from "./shader_cache.js";

const fpBits = x => new Uint32Array(new Float32Array([x]).buffer)[0];
const dataUnit = i => 2 * i;
const tableUnit = i => 2 * i + 1;
const rampUnit = 2 * MAX_RAW_INPUTS;

function inputSource({ dtype }, i) {
  const floating = dtype === GPU_DTYPE.F32;
  const sampler = floating ? "sampler" : dtype === GPU_DTYPE.I16 ? "isampler" : "usampler";
  return `uniform highp ${sampler}2DArray raw${i};
uniform highp usampler2D table${i};
uniform ivec4 windows${i}[MAX_LEVELS];
uniform ivec3 geom${i};
uniform uvec3 meta${i};
uint entry${i}(int l, ivec2 page) {
  ivec4 w=windows${i}[l];
  int side=1<<geom${i}.z;
  ivec2 rel=page-w.zw;
  if(w.x<0||any(lessThan(rel,ivec2(0)))||any(greaterThanEqual(rel,ivec2(side)))) return 0u;
  return texelFetch(table${i},w.xy+(page&(side-1)),0).r;
}
int read${i}(ivec3 at, out Lane value) {
  ${floating ? "float" : dtype === GPU_DTYPE.I16 ? "int" : "uint"} raw=texelFetch(raw${i},at,0).r;
  uint bits=${floating ? "floatBitsToUint(raw)" : "uint(raw)"};
  uint nd=meta${i}.x;
  bool invalid=meta${i}.y!=0u && (bits==nd ${floating ? "|| ((bits|nd)&0x7fffffffu)==0u || ((bits&0x7fffffffu)>0x7f800000u && (nd&0x7fffffffu)>0x7f800000u)" : ""});
  value=Lane(float(raw),!invalid,${floating ? "(bits&0x7fffffffu)>0x7f800000u" : "false"});
  return invalid ? NODATA : PRESENT;
}`;
}

export function rawSampling(layer, compiled, rgb) {
  const bindings = layer.bindings;
  return `${expressionGLSL(bindings.length, compiled ? layer.segments : null)}
${bindings.map(inputSource).join("\n")}
uniform vec3 u_rgb_min,u_rgb_inv;
uniform float u_inv_gamma;
int activeSlot;
ivec3 activeGeom;
uint rawEntry(int l,ivec2 page) {
  ${bindings.map((_, i) => `if(activeSlot==${i}) return entry${i}(l,page);`).join("\n")}
  return 0u;
}
int pageTap(uint e,ivec2 local,out Lane v) {
  v=missing();
  if(!rowReady(e,local.y)) return ABSENT;
  int slot=int(e&32767u), mask=(1<<activeGeom.y)-1;
  ivec2 cell=ivec2(slot&mask,(slot>>activeGeom.y)&mask);
  ivec3 at=ivec3((cell<<activeGeom.x)+local,slot>>(2*activeGeom.y));
  ${bindings.map((_, i) => `if(activeSlot==${i}) return read${i}(at,v);`).join("\n")}
  return ABSENT;
}
int rawTap(int l,ivec2 t,out Lane v) {
  if(!insideLevel(l,t)) { v=missing(); return NODATA; }
  return pageTap(rawEntry(l,t>>activeGeom.x),t&((1<<activeGeom.x)-1),v);
}
vec2 bilinear(int l,vec2 x) {
  vec2 b=floor(x-.5), f=x-.5-b;
  ivec2 origin=u_level_anchor[l].xy+ivec2(b);
  int mask=(1<<activeGeom.x)-1;
  ivec2 local=origin&mask;
  bool samePage=all(lessThan(local,ivec2(mask))) && insideLevel(l,origin) && insideLevel(l,origin+1);
  uint e=0u;
  if(samePage) e=rawEntry(l,origin>>activeGeom.x);
  float sum=0., total=0.;
  for(int k=0;k<4;k++) {
    ivec2 off=ivec2(k&1,k>>1);
    float wt=rounded((off.x==1?f.x:1.-f.x)*(off.y==1?f.y:1.-f.y));
    Lane v;
    if(!(wt>0.)) continue;
    int state=samePage ? pageTap(e,local+off,v) : rawTap(l,origin+off,v);
    if(state==PRESENT) {
      sum=rounded(sum+rounded(v.x*wt)); total=rounded(total+wt);
    }
  }
  return vec2(sum,total);
}
${pagedFilter(false).split("int sampleLevels")[0]}
bool prefetch(int l,vec2 q,vec2 dx,vec2 dy,bool filtered) {
  bool present=true;
  ${bindings
    .map(
      (_, i) => `{
    activeSlot=${i}; activeGeom=geom${i}; Lane v;
    int state=rawTap(l,ownTexel(l,q),v);
    present=present && state!=ABSENT;
    if(state==PRESENT && filtered && meta${i}.z==0u) {
      v.x=footprintAt(l,q,dx,dy,v.x);
      v.nan=mag(v.x)>0x7f800000u;
    }
    inputs[${i}]=v;
  }`
    )
    .join("\n")}
  return present;
}
float centerValue(int l,vec2 x,float fallback) {
  vec2 q=(x-u_level_map[l].xy)/u_level_map[l].zw;
  if(!prefetch(l,q,vec2(0),vec2(0),true)) return fallback;
  uint w=evaluate().x;
  return w!=0u ? uintBitsToFloat(w^0x7f800000u) : fallback;
}
int sampleLevels(vec2 q,vec2 dx,vec2 dy,bool filtered,out ${rgb ? "vec3" : "float"} value,out int selected,out float blend) {
  int first=wantedLevel(dx,dy,filtered,blend);
  selected=-1;
  for(int l=first;l<u_levels;l++) {
    if(u_fixed_level>=0 && l!=first) break;
    if(!insideLevel(l,ownTexel(l,q))) return NODATA;
    if(!prefetch(l,q,dx,dy,filtered)) continue;
    if(l==first && blend>0. && l+1<u_levels) {
      Lane fine[${bindings.length}]=inputs;
      bool coarse=prefetch(l+1,q,dx,dy,filtered);
      ${bindings
        .map(
          (_, i) => `if(meta${i}.z==0u && coarse && inputs[${i}].ok && fine[${i}].ok) {
        fine[${i}].x=mix(fine[${i}].x,inputs[${i}].x,blend);
        fine[${i}].nan=fine[${i}].nan || inputs[${i}].nan || mag(fine[${i}].x)>0x7f800000u;
      }`
        )
        .join("\n")}
      inputs=fine;
    }
    selected=l; blend=0.;
    uvec3 w=evaluate();
    ${
      rgb
        ? `if(any(equal(w,uvec3(0)))) return NODATA;
    vec3 t=clamp((uintBitsToFloat(w^uvec3(0x7f800000u))-u_rgb_min)*u_rgb_inv,0.,1.);
    if(u_inv_gamma!=1.) t=pow(t,vec3(u_inv_gamma));
    vec3 scaled=vec3(rounded(255.*t.x),rounded(255.*t.y),rounded(255.*t.z));
    value=floor(scaled+.5)/255.;`
        : `if(w.x==0u) return NODATA;
    value=uintBitsToFloat(w.x^0x7f800000u);`
    }
    return PRESENT;
  }
  return ABSENT;
}`;
}

function layerMeta(layer) {
  const rgb = Boolean(layer.stretch);
  const signature = [rgb, ...layer.bindings.map(b => b.dtype)].join("/");
  const shape = signature + "|" + expressionShape(layer.segments);
  return { rgb, signature, shape };
}

export class RawPass {
  static ringBytes(gl) {
    return ExpressionRing.ringSize(gl, EXPR_BLOCK_BYTES);
  }

  constructor(gl, sources = [TILE_VS, PAGED_SCALAR_FS, PAGED_RGBA_FS]) {
    this.gl = gl;
    this.sources = sources;
    this.binding = expressionBinding(gl);
    this.tiers = new Map();
    this.cache = new ShaderCache(gl, p => programUniforms(gl, p));
    this.ring = new ExpressionRing(gl, EXPR_BLOCK_BYTES);
    this.meta = new WeakMap();
    this.shapes = new Set();
    this._seenShapes = new Set();
    this._requested = new Set();
    this.boundLayer = null;
  }

  _meta(layer) {
    let info = this.meta.get(layer);
    if (!info) {
      info = layerMeta(layer);
      this.meta.set(layer, info);
    }
    return info;
  }

  // Link (or reuse) the Tier-1 program of a layer signature. Every program is stamped with
  // the binding count its sampler declarations were generated for (`rawArity`).
  _tier(signature, layer, rgb) {
    let pass = this.tiers.get(signature);
    if (!pass) {
      pass = program(this.gl, this.fragment(false, layer, rgb), this.sources[0]);
      pass.rawArity = layer.bindings.length;
      this.tiers.set(signature, pass);
    }
    return pass;
  }

  install(layer, layers = null) {
    this.layer = layer;
    this._seenShapes.clear();
    this._requested.clear();
    const primary = this._meta(layer);
    this.rgb = primary.rgb;
    this.signature = primary.signature;
    this.shape = primary.shape;
    this.shapes = new Set([this.shape]);
    this.offsets = this.ring.update(layer.segments);
    this.boundLayer = layer;
    this._tier(this.signature, layer, this.rgb);
    if (layers) {
      for (const sceneLayer of layers) {
        if (!sceneLayer || sceneLayer === layer) continue;
        const info = this._meta(sceneLayer);
        this.shapes.add(info.shape);
        this._tier(info.signature, sceneLayer, info.rgb);
      }
    }
  }

  fragment(compiled, layer = this.layer, rgb = this.rgb) {
    const chunk = rgb ? PAGED_RGBA_SAMPLING_GLSL : PAGED_SAMPLING_GLSL;
    return this.sources[rgb ? 2 : 1].replace(chunk, () => rawSampling(layer, compiled, rgb));
  }

  beginFrame() {
    this._requested.clear();
  }

  get pending() {
    if (!this.cache.ext) return false;
    let checked = 0;
    for (const shape of this._requested) {
      if (checked++ >= this.cache.limit) break;
      const entry = this.cache.entries.get(shape);
      if (!entry || (entry.program && !entry.ready)) return true;
    }
    return false;
  }

  pass(layer = this.layer) {
    const { rgb, signature, shape } = layer === this.layer ? this : this._meta(layer);
    this._requested.add(shape);
    const first = !this._seenShapes.has(shape);
    this._seenShapes.add(shape);
    const tier = this._tier(signature, layer, rgb);
    // A stable draw order larger than the LRU would otherwise evict every
    // specialization before its next poll. Overflow misses can use Tier 1.
    if ((first || this._requested.size > this.cache.limit) && !this.cache.entries.has(shape)) {
      return tier;
    }
    const compiled = this.cache.get(shape, this.sources[0], () => this.fragment(true, layer, rgb));
    if (!compiled) return tier;
    // A shape embeds its signature, so a specialization has its layer's arity.
    compiled.rawArity ??= layer.bindings.length;
    return compiled;
  }

  bind(pass, pools, scene, lut) {
    const gl = this.gl,
      layer = scene.rawLayer,
      n = layer.bindings.length;
    // A program declares raw0..raw{arity-1}: a scene of another arity would leave samplers
    // on unit 0 (two sampler types on one unit) or address uniforms the program lacks.
    if (pass.rawArity !== n) {
      throw Error(`Raw pass built for ${pass.rawArity} bindings cannot draw a scene with ${n}`);
    }
    if (this.boundLayer !== layer) {
      this.offsets = this.ring.update(layer.segments);
      this.boundLayer = layer;
    }
    this.ring.bind(this.binding);
    // Sampler units are program state, set once: `rawUnits` is how many bindings have theirs.
    if (pass.rawUnits !== n) {
      gl.uniformBlockBinding(pass.p, gl.getUniformBlockIndex(pass.p, "Expression"), this.binding);
      for (let i = 0; i < n; i++) {
        gl.uniform1i(pass["raw" + i], dataUnit(i));
        gl.uniform1i(pass["table" + i], tableUnit(i));
      }
      gl.uniform1i(pass.u_lut, rampUnit);
      gl.uniform3fv(pass.u_bg, BG);
      pass.rawUnits = n;
    }
    gl.activeTexture(gl.TEXTURE0 + rampUnit);
    gl.bindTexture(gl.TEXTURE_2D, lut);
    gl.uniform3iv(pass.u_segments, this.offsets);
    if (layer.stretch) {
      const { min, max, gamma } = layer.stretch;
      gl.uniform3fv(pass.u_rgb_min, min);
      gl.uniform3fv(
        pass.u_rgb_inv,
        max.map((x, i) => (x > min[i] ? 1 / Math.fround(x - min[i]) : 0))
      );
      gl.uniform1f(
        pass.u_inv_gamma,
        Number.isFinite(gamma) && gamma > 0 && Math.abs(gamma - 1) > 1e-6 ? 1 / gamma : 1
      );
    }
    for (const [i, b] of layer.bindings.entries()) {
      const pool = pools.get(b.poolId),
        g = pool.geometry;
      gl.activeTexture(gl.TEXTURE0 + dataUnit(i));
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, pool.tex);
      gl.activeTexture(gl.TEXTURE0 + tableUnit(i));
      gl.bindTexture(gl.TEXTURE_2D, pool.table);
      if (pass.rawScene === scene.uniforms) continue;
      gl.uniform3i(pass["geom" + i], g.pageLog2, g.atlasLog2, g.sideLog2);
      gl.uniform3ui(
        pass["meta" + i],
        b.dtype === GPU_DTYPE.F32 ? fpBits(b.nodata) : b.nodata >>> 0,
        +(b.nodata !== null),
        +b.nearest
      );
      const windows = new Int32Array(4 * b.windows.length);
      b.windows.forEach(({ window }, l) => {
        const w = pool.windows[window];
        windows.set(
          w
            ? [
                (window & ((1 << g.colsLog2) - 1)) << g.sideLog2,
                (window >> g.colsLog2) << g.sideLog2,
                w.ox,
                w.oy,
              ]
            : [-1, 0, 0, 0],
          4 * l
        );
      });
      gl.uniform4iv(pass["windows" + i], windows);
    }
    pass.rawScene = scene.uniforms;
  }

  dispose() {
    this.cache.dispose();
    for (const pass of this.tiers.values()) this.gl.deleteProgram(pass.p);
    this.ring.dispose();
  }
}
