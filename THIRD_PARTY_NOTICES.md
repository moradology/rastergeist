# Third-Party Notices

Rastergeist's own source code is licensed under the MIT License (see `LICENSE`).

This repository and its compiled WASM bundles embed third-party colormap palette data via the
`cmaps` crate (`https://github.com/moradology/cmaps`, default `catalog` feature enabled). The
following notices apply to that embedded palette data.

---

## cmaps — Third-Party Data & Test Vector Notices

The Rust source code in `cmaps` is licensed under the MIT License.

The embedded 211-colormap table (`colormaps_all.bin`) is exported from `rio-tiler` 9.4.14
(`rio_tiler.colormap.cmap`). It contains third-party palette data under the licenses listed below,
including two tables (`cfastie`, `schwarzwald`) under CC BY-SA 3.0 Unported.

Package license expression:
`MIT AND BSD-3-Clause AND Apache-2.0 AND PSF-2.0 AND CC-BY-SA-3.0 AND LicenseRef-Yorick`

1. **rio-tiler** (colormap export; `rplumbo`)
   - https://github.com/cogeotiff/rio-tiler
   - License: BSD-3-Clause
   - Copyright (c) 2021, cogeotiff. No endorsement by the copyright holders or contributors is implied.
   - `rplumbo`: contributed by DanSchoppe (https://github.com/cogeotiff/rio-tiler/pull/90).

2. **color-operations / rio-color** (formula reference)
   - https://github.com/vincentsarago/color-operations
   - https://github.com/mapbox/rio-color
   - License: MIT
   - Copyright (c) 2022 Vincent Sarago; Copyright (c) 2015 Mapbox.

3. **ColorBrewer colormaps** (via Matplotlib / rio-tiler)
   - https://colorbrewer2.org/
   - License: Apache-2.0
   - Copyright (c) 2002, Cynthia Brewer, Mark Harrower, and The Pennsylvania State University.

4. **Google Turbo colormap** (via Matplotlib / rio-tiler)
   - https://research.google/blog/turbo-an-improved-rainbow-colormap-for-visualization/
   - License: Apache-2.0
   - Copyright 2019 Google LLC.

5. **cmocean colormaps** (via rio-tiler)
   - https://matplotlib.org/cmocean/
   - License: MIT
   - Copyright (c) 2015 Kristen M. Thyng.

6. **Matplotlib colormaps** (via rio-tiler)
   - https://matplotlib.org/
   - Copyright (c) 2012- Matplotlib Development Team; All Rights Reserved.
   - License: Matplotlib license (PSF-2.0).
   - Credits recorded in Matplotlib's source:
     - `viridis`, `magma`, `plasma`, `inferno`: Nathaniel J. Smith, Stefan van der Walt, and (`viridis`) Eric Firing; released by the authors under CC0.
     - `cubehelix`: D. A. Green.
     - `cmrmap`: Carey Rappaport.
     - `coolwarm`: Kenneth Moreland.

   6a. **GIST / Yorick palettes** by David H. Munro (via Matplotlib):
       `gist_earth`, `gist_gray`, `gist_heat`, `gist_ncar`, `gist_rainbow`, `gist_stern`, `gist_yarg`.
       Copyright (c) 1996. The Regents of the University of California. All rights reserved.
       (SPDX: `LicenseRef-Yorick`).

   6b. **Wistia heatmap** (via Matplotlib):
       https://github.com/wistia/heatmap-palette
       Copyright (c) 2014 jringenberg. License: MIT.

   6c. **`tab10`, `tab20`, `tab20b`, `tab20c` and reversed maps** (via Matplotlib):
       Vega 2.6.5 uses the D3 category scales (both BSD-3-Clause).
       - Vega: Copyright (c) 2013, Trifacta Inc.; Copyright (c) 2015, University of Washington Interactive Data Lab (https://github.com/vega/vega/tree/v2.6.5).
       - D3: Copyright (c) 2010-2016, Michael Bostock (https://github.com/d3/d3/tree/v3.5.17).

7. **CC BY-SA 3.0 Unported tables** (via rio-tiler)
   - License: CC BY-SA 3.0 Unported (https://creativecommons.org/licenses/by-sa/3.0/).
   - Changes: `rio-tiler` dropped the leading black row and added opaque alpha; `cmaps` stores the 256 RGBA8 entries as per-channel byte deltas. The converted tables are offered under the same license. The share-alike terms apply to these two tables only, not to the rest of the crate or Rastergeist.
   - `cfastie`: "New NDVI colormap" (`NDVI_VGYRM.lut`), Chris Fastie (`cfastie`), Public Lab, 2014 (https://publiclab.org/notes/cfastie/08-26-2014/new-ndvi-colormap).
   - `schwarzwald`: cpt-city `wiki-schwarzwald-cont`, W-j-s and Jide, 2012 (https://commons.wikimedia.org/wiki/File:Schwarzwald-topographie.png).

8. **OKLab color space conversion** (`cmaps::oklab`)
   - Based on the reference algorithm by Bjorn Ottosson (public domain / MIT, https://bottosson.github.io/posts/oklab/).

9. **Bivariate presets** (`cmaps::bivariate`)
   - `joshua_stevens`, `teal_magenta`: corner colors of the example schemes in Joshua Stevens, "Bivariate Choropleth Maps: A How-to Guide" (https://www.joshuastevens.net/cartography/make-a-bivariate-choropleth-map/).
   - `blue_orange`, `purple_green`: original to `cmaps` (MIT); `purple_green` green corner (`#4daf4a`) is ColorBrewer Set1's green.
