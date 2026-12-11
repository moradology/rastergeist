import assert from "node:assert/strict";
import test from "node:test";
import {buildStack} from "../stac/mosaic.js";

test("a time stack retains repeat acquisitions, item labels, and radiometric changes", () => {
  const item = (id,datetime,scale,cloud) => ({
    id,properties:{datetime,"grid:code":"A","eo:cloud_cover":cloud},
    assets:{red:{href:"https://example.org/"+id+".tif",type:"image/tiff","raster:bands":[{scale,offset:scale}]}},
  });
  const a = item("a","2020-01-01",0.25,0), b=item("b","2021-01-01",0.125,90);
  const result=buildStack([b,a,b],{assets:["red"],order:"datetime"});
  assert.deepEqual(result.map(s=>[s.id,s.datetime,s.inputs[0].scale]),[
    ["a","2020-01-01",0.25],["b","2021-01-01",0.125],
  ]);
  assert.deepEqual(buildStack([a,b],{assets:["red"],order:"painter"}).map(s=>s.id),["b","a"]);
});
