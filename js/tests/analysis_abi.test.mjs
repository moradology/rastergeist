import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { Abi, POLL, decodePoll } from "../host/abi.js";
import { compileFormula } from "../host/expr.js";
import { buildRegisteredTiff128 } from "./registered_tiff.mjs";

const bytes = await readFile(new URL("../../dist/wasm/rg_analysis.wasm", import.meta.url));
const {instance: {exports: wasm}} = await WebAssembly.instantiate(bytes);
const ring = [63.5,63.25, 64.75,63.25, 64.75,64.5, 63.5,64.5, 63.5,63.25];
const args = {bindings:[1,0], ir:compileFormula("b0",{b0:0}), crs:0, ifd:0, weighting:0,
  polygonEnds:[1], ringEnds:[5], coordinates:ring, quantiles:[]};

function engine(t) {
  const abi = new Abi(wasm, wasm.rg_engine_new(1<<24, 1));
  const ptr = wasm.rg_alloc(65536);
  t.after(() => {
    wasm.rg_free(ptr,65536);
    wasm.rg_free(abi.inPtr,abi.inCap);
    wasm.rg_free(abi.outPtr,abi.outCap);
    wasm.rg_engine_free(abi.handle);
  });
  assert.equal(wasm.rg_abi_version(),6);
  assert.equal(abi.supportsZonalStats,true);
  assert.equal(abi.resolveSource("https://example.org/test.tif"),1);
  return {abi, run(tiff, options={}) {
    const id = abi.submit("analysis",{...args,...options});
    let gets = 0;
    for (let i=0; i<1000; i++) {
      const r = abi.poll(1e6);
      if (r.code === POLL.fetch) {
        gets++;
        const chunk = tiff.subarray(Number(r.offset), Number(r.offset+r.len));
        abi.fixtureRange(r,tiff.length);
        new Uint8Array(wasm.memory.buffer,ptr,chunk.length).set(chunk);
        assert.equal(wasm.rg_ingest_bytes(abi.handle,r.fetchId,ptr,chunk.length),0);
        abi.fetchEnd(r.fetchId,true);
      } else if (r.code !== POLL.yield) {
        assert.equal(r.code,POLL.analysisDone,JSON.stringify(r));
        assert.equal(r.query,id);
        assert.equal(r.stats.unitsEmitted,0);
        assert.equal(abi.poll(1e6).code,POLL.idle);
        return {...r,gets};
      }
    }
    assert.fail("analysis stalled");
  }};
}

const fixture = nodata => buildRegisteredTiff128((x,y) => [[2,4],[8,16]][y-63]?.[x-63] ?? 77,"u8",nodata);

test("four-tile fractional window, warm repeat, MultiPolygon and held oversized terminal", t => {
  const {abi,run} = engine(t);
  const raster = fixture(null);
  const {result:s} = run(raster);
  assert.deepEqual([s.min,s.max,s.sum,s.count,s.areaM2,s.validPixels,s.maskedPixels],[2,16,14,1.5625,1.5625,4,0]);
  assert.ok(Math.abs(s.mean-8.96)<1e-12);
  const again = run(raster,{quantiles:Array(9000).fill(0.5)});
  assert.equal(again.gets,0);
  assert.ok(abi.outCap>65536);
  assert.equal(again.result.quantiles.length,9000);
  assert.ok(again.result.quantiles.every(v => v>=2 && v<=16));
  const multi = run(raster,{polygonEnds:[1,2],ringEnds:[5,10],coordinates:[...ring,1,1,2,1,2,2,1,2,1,1]});
  assert.equal(multi.result.sum,91);
  const empty = run(raster,{coordinates:ring.map(x=>x+500),quantiles:[0.5]});
  assert.equal(empty.stats.blocksFetched,0);
  assert.deepEqual([empty.result.mean,empty.result.min,empty.result.count,empty.result.quantiles],[null,null,0,[null]]);
});

test("finite nodata is excluded before expression evaluation", t => {
  const {run} = engine(t);
  const raster = fixture(16);
  const {result:s} = run(raster);
  assert.deepEqual([s.min,s.max,s.sum,s.count,s.validPixels,s.maskedPixels],[2,8,5,1,3,1]);
  assert.equal(s.validPercent,75);
  assert.ok(Math.abs(s.std-Math.sqrt(6))<1e-12);
  const derived = run(raster,{ir:compileFormula("b0 * 2",{b0:0})}).result;
  assert.equal(derived.max,16);
  assert.equal(derived.sum,10);
});

test("bad offsets, coordinates and quantiles are rejected before supersession", t => {
  const {abi} = engine(t);
  const qid = abi.submit("probe",{sources:[1]});
  for (const bad of [{polygonEnds:[]},{ringEnds:[6]},{ringEnds:[4]},{coordinates:ring.slice(1)},
      {coordinates:[...ring.slice(0,-1),NaN]},{quantiles:[-0.1]},{ifd:65536},{crs:3}]) {
    assert.throws(()=>abi.submit("analysis",{...args,...bad}));
  }
  assert.equal(abi.poll(1e6).query,qid);
});

test("longitude/latitude input transforms to source pixel edges and holes subtract coverage", t => {
  const {run} = engine(t);
  const raster = fixture(null);
  const degrees = 180/Math.PI;
  const coordinates = ring.map((v,i) => degrees*(i%2 ? Math.atan(Math.sinh(v/6378137)) : v/6378137));
  const transformed = run(raster,{coordinates,crs:1}).result;
  assert.ok(Math.abs(transformed.sum-14)<1e-7, JSON.stringify(transformed));
  const hole = run(raster,{crs:2, polygonEnds:[2], ringEnds:[5,10],
    coordinates:[62,62,66,62,66,66,62,66,62,62, 63,63,65,63,65,65,63,65,63,63]}).result;
  assert.equal(hole.count,12);
  assert.equal(hole.sum,12*77);
});

test("analysis terminal accepts 65536 quantiles and rejects one more", () => {
  function record(count) {
    const bytes = 80 + 8 * count;
    const data = new Uint8Array(88 + bytes);
    const view = new DataView(data.buffer);
    view.setUint32(0, POLL.analysisDone, true);
    view.setUint32(8, 72 + bytes, true);
    view.setUint32(84, bytes, true);
    return data;
  }
  assert.equal(decodePoll(record(65536)).result.quantiles.length, 65536);
  assert.throws(() => decodePoll(record(65537)), /Invalid zonal statistics record/);
});

test("vector grid and output validation before supersession", t=>{
  const {abi,run}=engine(t);
  assert.equal(abi.supportsContours,true);
  const vector={operation:"contours",bounds:[0,0,128,128],width:128,height:128,levels:[63.5]};
  const query=abi.submit("probe",{sources:[1]});
  for (const bad of [{levels:[]},{levels:[NaN]},{levels:[2,1]},{width:4097},{height:0},
    {operation:"isobands"},{output:"mvt",extent:0},{output:"mvt",layer:""},{resample:2}]) {
    assert.throws(()=>abi.submit("analysis",{...args,...vector,...bad}));
  }
  assert.equal(abi.poll(1e6).query,query);
  const raster=buildRegisteredTiff128(x=>x);
  const r=engine(t).run(raster,vector);
  assert.equal(r.result.features[0].geometry.coordinates[0].length,128);
  const bytes=engine(t).run(raster,{...vector,output:"mvt"}).result;
  assert.ok(bytes instanceof Uint8Array);
});

// Independent protobuf reader for the numeric MVT subset emitted here.
function varints(bytes) {
  let i=0;
  const next=()=>{
    let v=0, scale=1;
    for (;;) {
      assert.ok(i<bytes.length);
      const b=bytes[i++];
      v+=(b&127)*scale;
      if (!(b&128)) return v;
      scale*=128;
    }
  };
  return {next, more:()=>i<bytes.length, take(n) {
    assert.ok(i+n<=bytes.length);
    i+=n;
    return bytes.subarray(i-n,i);
  }};
}
function fields(bytes) {
  const r=varints(bytes), out={};
  while (r.more()) {
    const key=r.next(), wire=key&7;
    assert.ok([0,1,2].includes(wire));
    const value=wire===0?r.next():wire===2?r.take(r.next()):
      new DataView(r.take(8).slice().buffer).getFloat64(0,true);
    (out[key>>3]??=[]).push(value);
  }
  return out;
}
const zigzag=v=>(v&1)?-(v+1)/2:v/2;
function tile(bytes, layer, extent=4096) {
  const layers=fields(bytes)[3];
  assert.equal(layers.length,1);
  const l=fields(layers[0]), text=b=>new TextDecoder().decode(b);
  assert.deepEqual([text(l[1][0]),l[15][0],l[5][0]],[layer,2,extent]);
  const keys=l[3].map(text), values=l[4].map(b=>{
    const v=fields(b);
    return v[3]?.[0] ?? v[4]?.[0] ?? zigzag(v[6][0]);
  });
  return l[2].map(b=>{
    const f=fields(b), tags=varints(f[2][0]), g=varints(f[4][0]);
    const props={}, paths=[];
    while (tags.more()) props[keys[tags.next()]]=values[tags.next()];
    let x=0,y=0;
    while (g.more()) {
      const word=g.next(), op=word&7, n=word>>>3;
      assert.ok(n>0 && [1,2,7].includes(op));
      if (op===1) { assert.equal(n,1); paths.push([]); }
      if (op===7) { assert.equal(n,1); paths.at(-1).push(paths.at(-1)[0]); continue; }
      for(let j=0;j<n;j++) paths.at(-1).push([x+=zigzag(g.next()), y+=zigzag(g.next())]);
    }
    return {id:f[1][0], type:f[3][0], props, paths};
  });
}
const area2=ring=>ring.slice(1).reduce((s,[x,y],i)=>s+ring[i][0]*y-ring[i][1]*x,0);

test("MVT 2.1 lines and bands agree with native bytes and analytical tile coordinates",t=>{
  const {run}=engine(t);
  const grid={bounds:[0,0,2,2],width:2,height:2,output:"mvt",tileBounds:[0.5,0.5,1.5,1.5],buffer:0};
  const raster=buildRegisteredTiff128(x=>10*x);
  const lines={...grid,operation:"contours",levels:[5]};
  const bytes=run(raster,lines).result;
  assert.equal(Buffer.from(bytes).toString("hex"),"1a3678020a08636f6e746f75727312130801120200001802220909802080400a00ff3f1a056c6576656c2209190000000000001440288020");
  assert.deepEqual(tile(bytes,"contours"),[{id:1,type:2,props:{level:5},paths:[[[2048,4096],[2048,0]]]}]);
  const bands=run(raster,{...grid,operation:"isobands",breaks:[2,8]}).result;
  assert.equal(Buffer.from(bands).toString("hex"),"1a5078020a0869736f62616e6473121b08011204000001011803220f09e60c001ab42600008040b326000f1a056c6f7765721a05757070657222091900000000000000402209190000000000002040288020");
  assert.deepEqual(tile(bands,"isobands"),[{id:1,type:3,props:{lower:2,upper:8},
    paths:[[[819,0],[3277,0],[3277,4096],[819,4096],[819,0]]]}]);
  const clipped=run(raster,{...lines,layer:"halo",tileBounds:[0.75,0.75,1.25,1.25],extent:256,buffer:8}).result;
  assert.deepEqual(tile(clipped,"halo",256)[0].paths,[[[128,264],[128,-8]]]);
});

test("MVT signed classes, hole ownership and Y-down winding",t=>{
  const {run}=engine(t);
  const raster=buildRegisteredTiff128((x,y)=>x===1&&y===126?255:2,"u8",255);
  const bytes=run(raster,{operation:"polygonize",bounds:[0,0,4,4],width:4,height:4,
    ir:compileFormula("b0 - 5",{b0:0}),output:"mvt",extent:4,buffer:0}).result;
  const features=tile(bytes,"classes",4);
  assert.equal(features.length,1);
  const [{id,type,props,paths}]=features;
  assert.deepEqual([id,type,props],[1,3,{class:-3}]);
  assert.deepEqual(paths.map(area2),[32,-2]);
  assert.ok(paths[1].every(([x,y])=>x>=1&&x<=2&&y>=2&&y<=3));
});
