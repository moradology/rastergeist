//! A source pixel-edge grid viewed through one display projection: footprint tracing and
//! overview-scale selection shared by native mesh planning and reprojected planning.
use crate::GeoGrid;
use rg_core::mercator::{Bounds, CAP, EMPTY, WORLD, extend};

pub type Point = [f64; 2];

/// A source pixel-edge grid viewed through one display projection. Native
/// Mesh planning and Screen Patch overview selection share this footprint.
pub trait ViewProjection {
    fn grid(&self) -> &GeoGrid;
    fn forward(&self, p: Point) -> Option<Point>;
    fn inverse(&self, p: Point) -> Option<Point>;
    fn wrap_x(&self, x: f64, _reference: f64) -> f64 {
        x
    }
    fn rect(&self) -> Bounds {
        [
            0.,
            0.,
            f64::from(self.grid().width),
            f64::from(self.grid().height),
        ]
    }
    /// Source-CRS pole and display cap ordinate of a concentric polar chart.
    fn concentric_polar_cap(&self) -> Option<(Point, f64)> {
        None
    }
    /// Conservative display-space envelope of the whole raster, if known.
    fn tm_envelope(&self) -> Option<Bounds> {
        None
    }
    // Symmetric one-source-pixel stencil on a single world copy. Overview
    // selection limits the stencil to the visible Mercator domain.
    fn jacobian(&self, p: Point, q: Point, y_limit: f64) -> Option<[Point; 2]> {
        if q[1].abs() > y_limit {
            return None;
        }
        let column = |axis: usize| {
            let mut left = p;
            let mut right = p;
            left[axis] -= 0.5;
            right[axis] += 0.5;
            let lo = self.forward(left)?;
            let hi = self.forward(right)?;
            (lo[1].abs() <= y_limit && hi[1].abs() <= y_limit).then(|| {
                [
                    self.wrap_x(hi[0], q[0]) - self.wrap_x(lo[0], q[0]),
                    hi[1] - lo[1],
                ]
            })
        };
        Some([column(0)?, column(1)?])
    }
}

pub fn mix(a: Point, b: Point, t: f64) -> Point {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}
pub fn contains(b: Bounds, p: Point) -> bool {
    p[0] >= b[0] && p[0] <= b[2] && p[1] >= b[1] && p[1] <= b[3]
}
pub fn corners(b: Bounds) -> [Point; 4] {
    [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]
}

// Parametric segment/box intersection, including a camera edge grazing the footprint.
pub fn clip_segment(a: Point, b: Point, rect: Bounds) -> Option<[Point; 2]> {
    let (mut lo, mut hi) = (0f64, 1f64);
    for i in 0..2 {
        let d = b[i] - a[i];
        if d == 0. {
            if a[i] < rect[i] || a[i] > rect[i + 2] {
                return None;
            }
        } else {
            let s = (rect[i] - a[i]) / d;
            let t = (rect[i + 2] - a[i]) / d;
            lo = lo.max(s.min(t));
            hi = hi.min(s.max(t));
        }
    }
    (lo <= hi).then(|| [mix(a, b, lo), mix(a, b, hi)])
}

/// Where a camera piece lands on one IFD's native raster.
pub enum Footprint {
    /// The image is provably invisible (e.g. inside the hidden polar cap).
    Hidden,
    /// Native pixel bounds of the overlap, with scale sample points.
    Traced { bounds: Bounds, covered: Vec<Point> },
    /// A missing chart or unresolved edge: the whole raster is a candidate and
    /// the forward mesh decides visibility.
    Unbounded { covered: Vec<Point> },
}

/// Accumulator for edge densification while building a [`Footprint`].
pub struct Trace {
    pub bounds: Bounds,
    /// Native pixels where the camera and image overlap.
    pub covered: Vec<Point>,
    pub uncertain: bool,
}

impl Trace {
    pub fn edge(
        &mut self,
        proj: &impl ViewProjection,
        screen: [Point; 2],
        pixels: [Option<Point>; 2],
        depth: u8,
        rect: Bounds,
    ) {
        let mid = mix(screen[0], screen[1], 0.5);
        let pm = proj.inverse(mid);
        let limit = match (pixels[0], pm, pixels[1]) {
            (Some(a), Some(m), Some(b)) => {
                let linear = mix(a, b, 0.5);
                let bend = (linear[0] - m[0]).hypot(linear[1] - m[1]);
                // On a continuous branch the two half-edge tangents converge
                // to the same direction. Never clip a chord across a reversal.
                let continuous =
                    (m[0] - a[0]) * (b[0] - m[0]) + (m[1] - a[1]) * (b[1] - m[1]) >= 0.;
                if depth >= 2 && continuous && bend <= 0.5 {
                    for p in [a, m, b] {
                        extend(&mut self.bounds, p);
                    }
                    if let Some(clipped) = clip_segment(a, b, rect) {
                        self.covered.extend(clipped);
                        self.covered.push(mix(clipped[0], clipped[1], 0.5));
                    }
                    return;
                }
                12 // Resolve continuous curved edges to half a source pixel.
            }
            _ => {
                // A missing chart cannot bound a native tile search. Let the
                // forward mesh decide visibility, while isolating valid branches
                // to recover scale samples at crossings.
                self.uncertain = true;
                if pixels == [None, None] && pm.is_none() {
                    return;
                }
                8 // Limit work isolating a missing projection branch.
            }
        };
        if depth >= limit {
            self.uncertain = true;
            return;
        }
        self.edge(proj, [screen[0], mid], [pixels[0], pm], depth + 1, rect);
        self.edge(proj, [mid, screen[1]], [pm, pixels[1]], depth + 1, rect);
    }
}

impl Footprint {
    /// Native pixel rectangle to search for tiles; `rect` is the raster extent.
    pub fn tile_bounds(&self, rect: Bounds) -> Bounds {
        match self {
            Self::Hidden => EMPTY,
            Self::Traced { bounds, .. } => *bounds,
            Self::Unbounded { .. } => rect,
        }
    }

    pub fn covered(&self) -> &[Point] {
        match self {
            Self::Hidden => &[],
            Self::Traced { covered, .. } | Self::Unbounded { covered } => covered,
        }
    }

    pub fn new(proj: &impl ViewProjection, view: Bounds) -> Self {
        let mut f = Trace {
            bounds: EMPTY,
            covered: vec![],
            uncertain: false,
        };
        let rect = proj.rect();
        let cx = (view[0] + view[2]) * 0.5;
        if let Some(([px, py], cap)) = proj.concentric_polar_cap() {
            // In this chart the hidden polar cap is a convex disk. The
            // affine raster lies in it iff all four corners lie in it.
            if corners(rect).iter().all(|&p| match proj.forward(p) {
                Some(q) => cap.signum() * q[1] > CAP,
                None => proj.grid().project_edge(p[0], p[1]) == (px, py),
            }) {
                return Self::Hidden;
            }
        }
        let mut screen_bounds = EMPTY;
        let mut count = 0;
        for row in 0..5 {
            for col in 0..5 {
                let p = [rect[2] * f64::from(col) / 4., rect[3] * f64::from(row) / 4.];
                if let Some([x, y]) = proj.forward(p) {
                    let q = [proj.wrap_x(x, cx), y];
                    extend(&mut screen_bounds, q);
                    count += 1;
                    if contains(view, q) {
                        f.covered.push(p);
                        extend(&mut f.bounds, p);
                    }
                }
            }
        }
        if count == 25 && corners(screen_bounds).iter().all(|&p| contains(view, p)) {
            // Sample the centers between forward probes for overview selection.
            for j in [1., 3., 5., 7.] {
                for i in [1., 3., 5., 7.] {
                    let p = [rect[2] * i / 8., rect[3] * j / 8.];
                    if proj
                        .forward(p)
                        .is_some_and(|[x, y]| contains(view, [proj.wrap_x(x, cx), y]))
                    {
                        f.covered.push(p);
                    }
                }
            }
            return Self::Traced {
                bounds: rect,
                covered: f.covered,
            };
        }
        let mut trace = |window| {
            let c = corners(window);
            let pixels = c.map(|p| proj.inverse(p));
            for i in 0..4 {
                let j = (i + 1) % 4;
                f.edge(proj, [c[i], c[j]], [pixels[i], pixels[j]], 0, rect);
            }
        };
        if let Some([x0, y0, x1, y1]) = proj.tm_envelope() {
            let k = ((cx - (x0 + x1) * 0.5) / WORLD).round();
            for copy in [k - 1., k, k + 1.] {
                let window = [
                    view[0].max(x0 + copy * WORLD),
                    view[1].max(y0),
                    view[2].min(x1 + copy * WORLD),
                    view[3].min(y1),
                ];
                if window[0] <= window[2] && window[1] <= window[3] {
                    trace(window);
                }
            }
        } else {
            trace(view);
        }
        if f.uncertain {
            Self::Unbounded { covered: f.covered }
        } else {
            Self::Traced {
                bounds: f.bounds,
                covered: f.covered,
            }
        }
    }
}

// The smallest inverse singular value is the reciprocal of the largest
// forward singular value. All probes stay local even for a world-wide view.
fn scale_at(proj: &impl ViewProjection, p: Point, res: Point) -> Option<f64> {
    let [a, b] = proj.jacobian(p, proj.forward(p)?, CAP)?;
    let [a, c] = [a[0] / res[0], a[1] / res[1]];
    let [b, d] = [b[0] / res[0], b[1] / res[1]];
    let sigma = 2. / ((a + d).hypot(c - b) + (a - d).hypot(c + b));
    sigma.is_finite().then_some(sigma)
}

pub fn target_scale(proj: &impl ViewProjection, view: Bounds) -> f64 {
    coverage_scale(proj, &[Footprint::new(proj, view)], [1., 1.])
}

pub fn coverage_scale(
    proj: &impl ViewProjection,
    footprints: &[Footprint],
    resolution: Point,
) -> f64 {
    let mut ratio = footprints
        .iter()
        .flat_map(|f| f.covered())
        .filter_map(|&p| scale_at(proj, p, resolution))
        .fold(f64::INFINITY, f64::min);
    if !ratio.is_finite() {
        let center = [
            f64::from(proj.grid().width) * 0.5,
            f64::from(proj.grid().height) * 0.5,
        ];
        ratio = scale_at(proj, center, resolution).unwrap_or(f64::INFINITY);
    }

    ratio
}
