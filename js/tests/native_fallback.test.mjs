// A partial foreground reveals the first available valid scene behind it.
import assert from "node:assert/strict";
import test from "node:test";
import { NativeRenderer, createTexture } from "../host/gl_native.js";
import { MockWebGL2 } from "./maplibre_harness.mjs";
import { encodeV4, mosaicStack, takeSeq, V4 } from "./paged_harness.mjs";

test("holes, incomplete rows and painter reordering use the resident scene pages", () => {
  const gl = new MockWebGL2(), first = gl.nextId;
  const r = new NativeRenderer(gl,(...args)=>createTexture(gl,...args),{pagedNative:true});
  const stack = mosaicStack(4);
  const order = groups => encodeV4({seq:takeSeq(), flags:5, scenes:groups.map(group => stack.scenes.find(s=>s.group===group))});
  try {
    r.manifest(stack.manifest);
    const lookup = (x,y) => r.lookup(x+.5,-y-.5);
    const upload = group => {for(const strip of stack.strips.filter(([desc])=>desc[10]===group))r.upload(...strip);};
    upload(0);
    assert.equal(lookup(3,0).value,1);
    assert.equal(lookup(0,0).valid,false);
    for(const group of [1,2,3])upload(group);
    assert.equal(lookup(3,0).value,4);
    assert.equal(lookup(2,0).value,3);
    assert.equal(lookup(1,0).value,2);
    const tex=r.pool.tex,table=r.pool.table,bytes=r.gpuBytes;
    r.manifest(order([0,1,2,3]));
    assert.equal(lookup(3,0).scene,0);
    assert.equal(lookup(3,0).value,1);
    r.manifest(order([3,2,1,0]));
    assert.equal(lookup(3,0).value,4);
    assert.equal(r.pool.tex,tex);
    assert.equal(r.pool.table,table);
    assert.equal(r.gpuBytes,bytes);
    r.manifest(encodeV4({seq:takeSeq(),flags:5,commands:[[V4.CLEAR_LAYER]]}));
    assert.equal(r.lookup(3.5,-.5),null);
  }finally{
    r.dispose();
    assert.deepEqual(gl.live(first),{});
  }
});
