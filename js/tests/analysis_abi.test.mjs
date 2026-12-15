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
