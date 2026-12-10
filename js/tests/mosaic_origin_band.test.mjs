// Window identities and origins now belong to scene records. The page table routes strips.
import assert from "node:assert/strict";
import test from "node:test";
import { NativeRenderer, createTexture } from "../host/gl_native.js";
import { MockWebGL2 } from "./maplibre_harness.mjs";
import { encodeV4, mosaicStack, takeSeq } from "./paged_harness.mjs";

test("moving one mosaic scene replaces only its geometry and keeps both groups' page data", () => {
  const gl = new MockWebGL2(), first=gl.nextId;
  const r=new NativeRenderer(gl,(...args)=>createTexture(gl,...args),{pagedNative:true});
  try {
    const stack=mosaicStack(2);
    r.manifest(stack.manifest);
    for(const strip of stack.strips)r.upload(...strip);
    const [top,bottom]=r.pagedScenes;
    assert.equal(r.lookup(1.5,-.5).value,2);
    const scene={...stack.scenes[0],origin:[100,0]};
    r.manifest(encodeV4({seq:takeSeq(),flags:5,scenes:[scene,stack.scenes[1]]}));
    assert.notEqual(r.pagedScenes[0].geometry,top.geometry);
    assert.equal(r.pagedScenes[1].geometry,bottom.geometry);
    assert.equal(r.lookup(1.5,-.5).value,1);
    assert.equal(r.lookup(101.5,-.5).value,2);
    assert.equal(r.pagedStats.pool.used,2);
    assert.equal(r.pagedStats.divergences,0);
  }finally{
    r.dispose();
    assert.deepEqual(gl.live(first),{});
  }
});
