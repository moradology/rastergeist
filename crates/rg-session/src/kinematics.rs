//! Continuous-time motion estimates in CSS pixels and log2 metres per pixel.
use rg_plan::predict::CameraForecast;

pub const IDLE_MS: f64 = 500.;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Motion {
    Drag,
    WheelNotch,
    WheelContinuous,
    Program {
        target: [f64; 4],
        eta_ms: f64,
    },
    #[default]
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub t_ms: f64,
    pub bounds: [f64; 4],
    pub width: u32,
    pub height: u32,
    pub motion: Motion,
}

fn valid_bounds(b: [f64; 4]) -> bool {
    b.iter().all(|v| v.is_finite()) && b[2] > b[0] && b[3] > b[1]
}

impl Sample {
    fn res(self) -> f64 {
        (self.bounds[2] - self.bounds[0]) / f64::from(self.width)
    }
    fn center(self, i: usize) -> f64 {
        (self.bounds[i] + self.bounds[i + 2]) * 0.5
    }
}

#[derive(Clone, Debug, Default)]
pub struct CameraKinematics {
    last: Option<Sample>,
    v: [f64; 2],
    vz: f64,
    variance: f64,
    zoom_variance: f64,
    decay_rate: f64,
    reversals: f64,
    anchor: Option<[f64; 2]>,
}

impl CameraKinematics {
    pub fn observe(&mut self, sample: Sample) {
        if sample.width == 0
            || sample.height == 0
            || !sample.t_ms.is_finite()
            || !valid_bounds(sample.bounds)
            || !sample.res().is_finite()
        {
            return;
        }
        let Some(prev) = self.last else {
            self.last = Some(sample);
            return;
        };
        let elapsed = sample.t_ms - prev.t_ms;
        // Keep the old baseline: the next accepted sample includes the full
        // displacement and elapsed time of all coalesced packets.
        if elapsed < 4. {
            return;
        }
        if elapsed > 250. || prev.width != sample.width || prev.height != sample.height {
            // A pause starts a new velocity estimate, but the reversal history
            // outlives a wheel burst. The first opposite notch after a hold
            // is evidence for retaining blocks under the previous anchor.
            let zoom_delta = (sample.res() / prev.res()).log2();
            let opposite_notch =
                matches!(sample.motion, Motion::WheelNotch | Motion::WheelContinuous)
                    && sample.width == prev.width
                    && sample.height == prev.height
                    && self.vz.abs() >= 0.1
                    && zoom_delta * self.vz < 0.;
            let reversals = self.reversals * (-elapsed / 1000.).exp() + f64::from(opposite_notch);
            *self = Self {
                last: Some(sample),
                reversals,
                ..Self::default()
            };
            return;
        }
        let dt = elapsed / 1000.;
        let weight = -(-dt / 0.080).exp_m1();
        let wheel = matches!(sample.motion, Motion::WheelNotch | Motion::WheelContinuous);
        let zoom_weight = -(-dt
            / if matches!(sample.motion, Motion::WheelNotch) {
                0.030
            } else {
                0.060
            })
        .exp_m1();
        let scale = sample.res() / prev.res();
        let raw_z = scale.log2() / dt;
        let anchor = if (1. - scale).abs() > 1e-6 {
            Some(std::array::from_fn(|i| {
                prev.bounds[i] + (sample.bounds[i] - prev.bounds[i]) / (1. - scale)
            }))
        } else {
            None
        };
        let meters_per_px = (sample.res() * prev.res()).sqrt();
        let anchored_zoom = wheel || (matches!(sample.motion, Motion::Unknown) && anchor.is_some());
        let u = if anchored_zoom {
            [0.; 2]
        } else {
            std::array::from_fn(|i| (sample.center(i) - prev.center(i)) / (meters_per_px * dt))
        };
        let speed = self.v[0].hypot(self.v[1]);
        let pan_reverse = u[0] * self.v[0] + u[1] * self.v[1] < -0.25 * speed * speed;
        let zoom_reverse = raw_z * self.vz < -0.25 * self.vz * self.vz;
        let old_z = self.vz;
        // Exponential event density with one-second memory.
        self.reversals *= (-dt).exp();
        if pan_reverse || zoom_reverse {
            self.reversals += 1.;
            self.decay_rate = 0.;
        }
        if pan_reverse {
            self.v = u;
            self.variance += speed * speed;
        } else {
            for (v, raw) in self.v.iter_mut().zip(u) {
                *v += weight * (raw - *v);
            }
            let residual = (u[0] - self.v[0]).hypot(u[1] - self.v[1]);
            self.variance += weight * (residual * residual - self.variance);
        }
        if zoom_reverse {
            self.vz = raw_z;
            self.zoom_variance += old_z * old_z;
        } else {
            self.vz += zoom_weight * (raw_z - self.vz);
            self.zoom_variance += zoom_weight * ((raw_z - self.vz).powi(2) - self.zoom_variance);
        }
        if !pan_reverse && !zoom_reverse {
            let (prior, now) = if wheel {
                (old_z.abs(), self.vz.abs())
            } else {
                (speed, self.v[0].hypot(self.v[1]))
            };
            let rate = if prior > 0. && now > 0. && now < prior {
                -(now / prior).ln() / dt
            } else {
                0.
            };
            self.decay_rate += weight * (rate - self.decay_rate);
        }
        // A wheel changes center only through its anchor. Drag/combined pan
        // uses observed center velocity and scales around that moving center.
        self.anchor = if anchored_zoom {
            anchor.or(self.anchor)
        } else {
            None
        };
        self.last = Some(sample);
    }

    pub fn forecast(&self, now_ms: f64) -> Option<CameraForecast> {
        let s = self.last?;
        let age = (now_ms - s.t_ms).max(0.);
        if !now_ms.is_finite() || age >= IDLE_MS {
            return None;
        }
        let decay = (-age / 120.).exp();
        let v = self.v.map(|v| v * decay);
        let vz = self.vz * decay;
        let intent = match s.motion {
            Motion::Program { target, eta_ms }
                if valid_bounds(target)
                    && eta_ms.is_finite()
                    && eta_ms > age
                    && target != s.bounds =>
            {
                Some((target, eta_ms - age))
            }
            _ => None,
        };
        if v[0].hypot(v[1]) < 30. && vz.abs() < 0.1 && intent.is_none() {
            return None;
        }
        Some(CameraForecast {
            bounds: s.bounds,
            viewport_px: [s.width, s.height],
            v,
            vz,
            sigma: self.variance.sqrt(),
            sigma_z: self.zoom_variance.sqrt(),
            anchor: self.anchor,
            tau_d: (self.decay_rate > 0.01).then(|| 1. / self.decay_rate),
            reversal_rate: self.reversals,
            intent,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drag(ms: f64, x: f64) -> Sample {
        Sample {
            t_ms: ms,
            bounds: [x, 0., x + 512., 256.],
            width: 512,
            height: 256,
            motion: Motion::Drag,
        }
    }

    #[test]
    fn irregular_packets_integrate_by_elapsed_time_and_expire() {
        let mut k = CameraKinematics::default();
        for ms in [0., 2., 20., 49., 80.] {
            k.observe(drag(ms, ms));
        }
        let expected = 1000. * (1. - (-1_f64).exp());
        let f = k.forecast(80.).unwrap();
        assert!((f.v[0] - expected).abs() < 1e-9);
        assert!((k.forecast(200.).unwrap().v[0] - expected * (-1_f64).exp()).abs() < 1e-9);
        assert!(k.forecast(580.).is_none());
        k.observe(drag(400., 350.));
        assert!(k.forecast(400.).is_none());
    }

    #[test]
    fn reversal_restarts_and_deceleration_limits_displacement() {
        let mut k = CameraKinematics::default();
        for n in 0..10 {
            let ms = f64::from(n) * 20.;
            k.observe(drag(ms, ms));
        }
        k.observe(drag(200., 160.));
        let f = k.forecast(200.).unwrap();
        assert_eq!(f.v, [-1000., 0.]);
        assert!(f.reversal_rate >= 1.);
        assert!(f.sigma > 500.);
        k.observe(drag(220., 158.));
        let f = k.forecast(220.).unwrap();
        assert!(f.tau_d.is_some());
        assert!((f.camera_at(1000.).bounds[0] - 158.).abs() < f.v[0].abs());
    }

    #[test]
    fn wheel_fixed_point_survives_projection_and_holds_record_reversals() {
        let mut k = CameraKinematics::default();
        let orig = drag(0., 0.);
        let a = [128., 64.];
        for (ms, s) in [(0., 1.), (50., 0.8), (100., 0.64), (550., 0.8), (600., 1.)] {
            let b = std::array::from_fn(|i| a[i % 2] + (orig.bounds[i] - a[i % 2]) * s);
            k.observe(Sample {
                t_ms: ms,
                bounds: b,
                motion: Motion::WheelNotch,
                ..orig
            });
        }
        let f = k.forecast(600.).unwrap();
        assert_eq!(f.v, [0.; 2]);
        assert!(f.reversal_rate > 0.);
        let future = f.camera_at(100.).bounds;
        for i in 0..2 {
            assert!((a[i] - (future[i] + 0.25 * (future[i + 2] - future[i]))).abs() < 1e-7);
        }
    }

    #[test]
    fn program_intent_can_lead_the_first_motion_sample() {
        let mut k = CameraKinematics::default();
        let s = drag(100., 0.);
        let target = drag(0., 200.).bounds;
        k.observe(Sample {
            motion: Motion::Program {
                target,
                eta_ms: 400.,
            },
            ..s
        });
        let f = k.forecast(100.).unwrap();
        assert_eq!(f.camera_at(200.).bounds, drag(0., 100.).bounds);
        assert_eq!(f.camera_at(500.).bounds, target);
    }
}
