//! Demo camera and submit clocks. Motion is measured in CSS pixels; target
//! bounds are Mercator metres. No timer is restarted during stationary frames.
use crate::Rng;
use rg_plan::Camera3857;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Trajectory {
    T1,
    T2,
    T3,
    T4,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EventKind {
    Drag,
    Wheel,
    Submit,
}

#[derive(Clone, Copy)]
pub struct Event {
    pub ms: f64,
    pub kind: EventKind,
    pub camera: Camera3857,
}

pub const VIEWPORT: [u32; 2] = [1440, 900];
pub const DPR: f64 = 2.;

fn view(center: [f64; 2], res: f64) -> Camera3857 {
    let [w, h] = VIEWPORT.map(|n| f64::from(n) * res / 2.);
    Camera3857 {
        bounds: [center[0] - w, center[1] - h, center[0] + w, center[1] + h],
        width: VIEWPORT[0],
        height: VIEWPORT[1],
    }
}

fn wheel_delay(gap: f64) -> f64 {
    if gap >= 240. {
        110.
    } else {
        110. + ((240. - gap) / 3.).min(35.)
    }
}

/// Returns a deterministic sequence suitable for interleaving with transport
/// events. A slow host may supersede queries, as it would in the browser.
pub fn script(path: Trajectory, seed: u64, start: [f64; 2], start_res: f64) -> Vec<Event> {
    use EventKind::*;
    let mut events = vec![];
    let mut center = start;
    let mut res = start_res;
    let mut sample = |ms, kind, center, res| {
        events.push(Event {
            ms,
            kind,
            camera: view(center, res),
        })
    };
    sample(0., Submit, center, res);
    if path == Trajectory::T4 {
        let [w, h] = VIEWPORT.map(f64::from);
        let anchor = [center[0] + 0.23 * w * res, center[1] - 0.11 * h * res];
        let mut ms = 0.;
        let mut notches = 0.;
        for (pass, direction) in [-1., 1., -1.].into_iter().enumerate() {
            for notch in 0..6 {
                ms += if pass > 0 && notch == 0 { 400. } else { 50. };
                notches += direction;
                let factor = f64::powf(1.0018, 100. * notches);
                res = start_res * factor;
                center = std::array::from_fn(|k| anchor[k] + (start[k] - anchor[k]) * factor);
                sample(ms, Wheel, center, res);
            }
            sample(ms + wheel_delay(50.), Submit, center, res);
        }
    } else {
        const DT: f64 = 1000. / 60.;
        let mut rng = Rng::new(seed);
        let (mut angle, mut speed) = match path {
            Trajectory::T2 => (35f64.to_radians(), 450.),
            _ => (0., 600.),
        };
        let mut turn = 0.;
        let mut submit = None;
        let frames = if path == Trajectory::T3 { 300 } else { 180 };
        for i in 0..=frames {
            let ms = f64::from(i) * DT;
            if let Some(t) = submit
                && t <= ms
            {
                sample(t, Submit, center, res);
                submit = None;
            }
            if i == frames {
                break;
            }
            if path != Trajectory::T3 && ms % 820. >= 700. {
                continue;
            }
            if path == Trajectory::T3 && ms >= turn {
                angle = (rng.range(0, 3600) as f64 / 10.).to_radians();
                speed = rng.range(300, 901) as f64;
                turn = ms + rng.range(150, 401) as f64;
            }
            let d = res * speed / 60.;
            center[0] += d * angle.cos();
            center[1] += d * angle.sin();
            if path == Trajectory::T2 {
                res *= 2f64.powf(0.2 / 60.);
            }
            sample(ms, Drag, center, res);
            submit = Some(ms + 90.);
        }
        if let Some(t) = submit {
            sample(t, Submit, center, res);
        }
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trailing_debounce_submits_on_pauses_and_wheel_holds() {
        for path in [
            Trajectory::T1,
            Trajectory::T2,
            Trajectory::T3,
            Trajectory::T4,
        ] {
            let e = script(path, 27, [0.; 2], 1.);
            assert!(e.windows(2).all(|v| v[0].ms <= v[1].ms));
            let submits: Vec<_> = e.iter().filter(|v| v.kind == EventKind::Submit).collect();
            assert_eq!(
                submits.len(),
                match path {
                    Trajectory::T3 => 2,
                    Trajectory::T4 => 4,
                    _ => 5,
                }
            );
            if path == Trajectory::T4 {
                assert_eq!(submits[1].camera.bounds, submits[3].camera.bounds);
                assert!((submits[1].ms - 445.).abs() < 1e-6);
            }
        }
    }
}
