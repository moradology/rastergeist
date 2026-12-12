import assert from "node:assert/strict";
import {writeFile} from "node:fs/promises";
import {join} from "node:path";
import test from "node:test";
import {sandbox,runInChrome} from "./swiftshader.mjs";

async function viewportOracle(glUrl) {
  const {NativeRenderer,GpuLedger,createTexture}=await import(glUrl);
  const canvas=document.createElement("canvas");
  canvas.width=canvas.height=2;
  const gl=canvas.getContext("webgl2",{alpha:false,antialias:false,preserveDrawingBuffer:true});
  const ledger=new GpuLedger();
  const r=new NativeRenderer(gl,(fmt,w,h)=>createTexture(gl,fmt,w,h),{gpuBudgetBytes:1<<24},ledger);
  r.layer("derived","min");
  const before=r.gpuBytes;
  r.beginViewportComposite([0,0,2,2],2,2);
  const bytes=r.gpuBytes-before;
  const word=v=>new Uint32Array(new Float32Array([v]).buffer)[0]^0x7f800000;
  r.uploadCompositePatch([0,0,2,2],Uint32Array.of(word(10),word(20),word(30),0));
  const lut = Uint8Array.from({length:1024},(_,i)=>i%4===3 ? 255 : Math.floor(i/4));
  const pixels=()=>{
    r.draw([0,0,2,2],2,2,false);
    const data=new Uint8Array(16);
    gl.readPixels(0,0,2,2,gl.RGBA,gl.UNSIGNED_BYTE,data);
    return [data[0],data[8],data[12]];
  };
  r.style(0,255,false,lut);
  const first=pixels();
  r.style(0,127.5,false,lut);
  const second=pixels();
  const read=[r.lookup(.5,1.5).value,r.lookup(1.5,.5).valid,r.lookup(.5+2*Math.PI*6378137,1.5).value];
  r.dispose();
  return {bytes,remaining:ledger.bytes,first,second,read,error:gl.getError()};
}

test("viewport composite draws and restyles the same R32UI texture and reads its original word",async t=>{
  const browser=await sandbox(t);
  if(!browser) return t.skip("Chromium unavailable");
  const file=join(browser.dir,"viewport.html");
  const url=new URL("../host/gl_native.js",import.meta.url).href;
  await writeFile(file,`<script type="module">try{console.log("VIEWPORT "+JSON.stringify(await (${viewportOracle})(${JSON.stringify(url)})));}catch(e){console.log("VIEWPORT "+JSON.stringify({error:String(e.stack)}))}</script>`);
  const result=await runInChrome(t,browser.chrome,browser.dir,file,"VIEWPORT");
  assert.equal(result?.error,0,JSON.stringify(result));
  assert.deepEqual(result.read,[10,false,10]);
  assert.deepEqual(result.first,[30,10,20]);
  assert.deepEqual(result.second,[60,20,40]);
  assert.equal(result.bytes,16);
  assert.equal(result.remaining,0);
});
