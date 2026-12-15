import test from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {setImmediate as flush} from "node:timers/promises";
import {RastergeistClient, compileFormula} from "../../dist/rastergeist.js";
import {buildRegisteredTiff128} from "./registered_tiff.mjs";
import {gpu} from "./gl_mock.mjs";

const workerUrl = new URL("../../dist/host/worker.js",import.meta.url);
const wasm = await readFile(new URL("../wasm/rg_analysis.wasm",workerUrl));
const fixture = buildRegisteredTiff128((x,y)=>[[2,4],[8,16]][y-63]?.[x-63] ?? 77);
const opts = {
  inputs:[{url:"https://example.org/a.tif"}], geometryCrs:"source",
  geometry:{type:"Polygon",coordinates:[[[63.5,63.25],[64.75,63.25],[64.75,64.5],[63.5,64.5],[63.5,63.25]]]},
};

async function setup(t, tiff = fixture) {
  const events=[], requests=[], driver=gpu();
  t.mock.method(performance,"addEventListener",()=>{});
  t.mock.method(globalThis,"fetch",async (url, options) => {
    if (url instanceof URL && url.pathname.endsWith(".wasm")) {
      assert.ok(url.pathname.endsWith("rg_analysis.wasm"));
      return new Response(wasm,{headers:{"Content-Type":"application/wasm"}});
    }
    requests.push(options.signal);
    if (String(url).includes("hold")) return new Promise((_,reject)=>{
      options.signal.addEventListener("abort",()=>reject(options.signal.reason),{once:true});
    });
    const [,start,last]=options.headers.Range.match(/^bytes=(\d+)-(\d+)$/);
    const end=Math.min(+last+1,tiff.length);
    return new Response(tiff.subarray(+start,end),{status:206,headers:{"Content-Range":`bytes ${start}-${end-1}/${tiff.length}`}});
  });
  const worker={postMessage(data){void self.onmessage({data});},terminate(){}};
  globalThis.self={location:workerUrl,postMessage(data){events.push(data);worker.onmessage?.({data});}};
  globalThis.requestAnimationFrame=()=>1;
  await import(`${workerUrl}?analysis=${encodeURIComponent(t.name)}`);
  const client=new RastergeistClient({workerFactory:()=>worker});
  t.after(async ()=>{
    client.cancel();
    client.dispose();
    await flush();
    delete globalThis.self;
    delete globalThis.requestAnimationFrame;
  });
  await client.init({getContext:()=>driver.gl,addEventListener(){}},{analysis:true});
  assert.equal(client.supportsZonalStats,true);
  return {client,events,requests,driver};
}

test("client to worker to WASM: exact statistics, calibration, revisions, no uploads",async t=>{
  const {client,requests,events,driver}=await setup(t);
  const telemetry=[];
  client.on("analysisResult", e=>telemetry.push(e));
  const before=[driver.uploads,driver.segments,driver.draws];
  const result=await client.zonalStats(opts);
  assert.deepEqual([result.min,result.max,result.sum,result.count,result.areaM2],[2,16,14,1.5625,1.5625]);
  const cold=requests.length;
  assert.ok(cold>0);
  const input=opts.inputs[0];
  const warm=await client.zonalStats({...opts,inputs:[{...input,scale:2}]});
  assert.equal(warm.sum,28);
  assert.equal(requests.length,cold);
  const changed=await client.zonalStats({...opts,inputs:[{...input,revision:"new"}],formula:"b0 + 1"});
  assert.equal(changed.sum,15.5625);
  assert.ok(requests.length>cold);
  assert.deepEqual([driver.uploads,driver.segments,driver.draws],before);
  assert.deepEqual(telemetry,events.filter(e=>e.type==="analysisResult"));
  assert.equal(telemetry.length,3);
  assert.ok(telemetry[0].bytesFetched>0);
  assert.equal(telemetry[1].httpGets,0);
});

test("supersession and abort settle one terminal per run",async t=>{
  const {client,events,requests}=await setup(t);
  const hold={...opts,inputs:[{url:"https://example.org/hold.tif"}]};
  const first=assert.rejects(client.zonalStats(hold),/superseded/i);
  await flush();
  const controller=new AbortController();
  const second=assert.rejects(client.zonalStats({...hold,signal:controller.signal}),{name:"AbortError"});
  await first;
  controller.abort();
  await second;
  await flush();
  assert.ok(requests.length && requests.every(signal=>signal.aborted));
  const errors=events.filter(e=>e.type==="analysisError");
  assert.equal(errors.length,2);
  assert.equal(new Set(errors.map(e=>e.seq)).size,2);
});

const send = data => self.onmessage({data});

async function heldAnalysis(client, requests) {
  const controller = new AbortController();
  const before = requests.length;
  const pending = assert.rejects(client.zonalStats({
    ...opts, inputs:[{url:"https://example.org/hold.tif"}], signal:controller.signal,
  }), {name:"AbortError"});
  await flush();
  assert.ok(requests.length > before);
  return async () => {
    assert.equal(requests[before].aborted, false);
    controller.abort();
    await pending;
    await flush();
    assert.equal(requests[before].aborted, true);
  };
}

test("wheel reversal leaves an analysis waiting for headers active", async t => {
  const {client, requests} = await setup(t);
  const finish = await heldAnalysis(client, requests);
  await send({type:"camera", reverseWheel:true, bounds:[0,0,128,128]});
  await finish();
});

test("a deferred native filter upgrade cannot supersede a later analysis", async t => {
  const seam = await readFile(new URL("../demo/fixtures/seam_3857.tif", import.meta.url));
  const {client, requests, events} = await setup(t, seam);
  await send({
    type:"nativeMosaic3857", scenes:["a","b"].map(id => ({inputs:[{url:`https://t/${id}.tif`}]})),
    irBytes:compileFormula("b0",{b0:0}), bounds:[1004,1976,1056,1992], width:128, height:128,
    arenaBytes:1<<24, bandRows:16, vmin:0, vmax:256, rampKind:0, resample:0, slowMo:"off", sliceMs:5000,
  });
  for (const until = Date.now() + 5000; Date.now() < until && !events.some(e=>e.type==="done"); ) {
    await new Promise(resolve => setTimeout(resolve, 5));
  }
  assert.ok(events.some(e=>e.type==="done"));
  await send({type:"nativeStyle", seq:301, style:{resample:1}});
  const finish = await heldAnalysis(client, requests);
  await new Promise(resolve => setTimeout(resolve, 10));
  assert.equal(events.filter(e=>e.type==="done").length, 1);
  await finish();
});
