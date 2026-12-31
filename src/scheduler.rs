use anyhow::{bail, Result};

/// H3 rectified-flow Euler scheduler. Video and audio require separate instances.
#[derive(Debug, Clone)]
pub struct H3Scheduler {
    shift: f32,
    sigmas: Vec<f32>,
    timesteps: Vec<f32>,
    step_index: usize,
}

impl H3Scheduler {
    pub fn video(num_inference_steps: usize) -> Result<Self> {
        Self::new(num_inference_steps, 12.0)
    }

    pub fn audio(num_inference_steps: usize) -> Result<Self> {
        Self::new(num_inference_steps, 3.0)
    }

    pub fn new(num_inference_steps: usize, shift: f32) -> Result<Self> {
        if !(2..=100_000).contains(&num_inference_steps) {
            bail!("H3 scheduler requires 2..=100000 sigma grid points");
        }
        if !shift.is_finite() || shift <= 0.0 {
            bail!("H3 scheduler shift must be finite and greater than zero");
        }

        // MiniMax-H3 defines num_inference_steps as sigma-grid points, including
        // terminal zero. Consequently the grid drives num_inference_steps - 1
        // model evaluations; preserve this convention for reference parity.
        let last = (num_inference_steps - 1) as f32;
        let mut sigmas = Vec::with_capacity(num_inference_steps);
        for index in 0..num_inference_steps {
            let sigma = 1.0 - index as f32 / last;
            let shifted = shift * sigma / (1.0 + (shift - 1.0) * sigma);
            if !shifted.is_finite() || (index + 1 < num_inference_steps && shifted <= 0.0) {
                bail!("H3 scheduler produced an invalid sigma at grid point {index}");
            }
            if let Some(previous) = sigmas.last() {
                if shifted >= *previous {
                    bail!("H3 scheduler sigma grid is not strictly decreasing at grid point {index}");
                }
            }
            sigmas.push(shifted);
        }
        if sigmas.first().copied() != Some(1.0) || sigmas.last().copied() != Some(0.0) {
            bail!("H3 scheduler sigma grid must begin at one and end at zero");
        }
        let timesteps = sigmas[..num_inference_steps - 1]
            .iter()
            .map(|sigma| 1.0 - sigma)
            .collect();

        Ok(Self { shift, sigmas, timesteps, step_index: 0 })
    }

    pub fn shift(&self) -> f32 { self.shift }
    pub fn sigmas(&self) -> &[f32] { &self.sigmas }
    pub fn timesteps(&self) -> &[f32] { &self.timesteps }
    pub fn step_index(&self) -> usize { self.step_index }
    pub fn is_complete(&self) -> bool { self.step_index >= self.sigmas.len() - 1 }

    /// Applies one H3 data-ward Euler update in FP32.
    /// x0 = xt + sigma * velocity; x_next = (sigma_next/sigma)*xt + (1-ratio)*x0.
    pub fn step(&mut self, sample: &[f32], velocity: &[f32]) -> Result<Vec<f32>> {
        if sample.len() != velocity.len() {
            bail!("sample and velocity tensor lengths differ");
        }
        if self.is_complete() {
            bail!("H3 scheduler has no remaining steps");
        }
        if sample.iter().chain(velocity.iter()).any(|value| !value.is_finite()) {
            bail!("H3 scheduler sample and velocity must contain only finite values");
        }

        let sigma = self.sigmas[self.step_index];
        let sigma_next = self.sigmas[self.step_index + 1];
        if sigma <= 0.0 {
            bail!("invalid non-positive sigma at scheduler step {}", self.step_index);
        }
        let ratio = sigma_next / sigma;
        let keep = 1.0 - ratio;

        let next = sample.iter()
            .zip(velocity.iter())
            .map(|(&x_t, &v)| {
                let x0 = x_t + sigma * v;
                ratio * x_t + keep * x0
            })
            .collect::<Vec<_>>();
        if next.iter().any(|value| !value.is_finite()) {
            bail!("H3 scheduler update produced a non-finite sample; step was not advanced");
        }
        self.step_index += 1;
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 1e-5, "actual={actual}, expected={expected}");
    }

    #[test]
    fn video_and_audio_use_distinct_shifted_sigma_grids() {
        let video = H3Scheduler::video(5).unwrap();
        let audio = H3Scheduler::audio(5).unwrap();

        close(video.sigmas()[0], 1.0);
        close(video.sigmas()[1], 36.0 / 37.0);
        close(video.sigmas()[2], 12.0 / 13.0);
        close(video.sigmas()[3], 0.8);
        close(video.sigmas()[4], 0.0);

        close(audio.sigmas()[1], 0.9);
        close(audio.sigmas()[2], 0.75);
        close(audio.sigmas()[3], 0.5);
        close(audio.sigmas()[4], 0.0);
        assert_eq!(video.sigmas().len(), 5);
        assert_eq!(audio.sigmas().len(), 5);
        assert_eq!(video.timesteps().len(), 4);
        assert_eq!(audio.timesteps().len(), 4);
    }

    #[test]
    fn uses_h3_data_ward_velocity_sign_and_euler_update() {
        let mut scheduler = H3Scheduler::new(3, 1.0).unwrap();
        let next = scheduler.step(&[2.0], &[3.0]).unwrap();
        // sigma 1 -> 0.5; x0 = 2 + 1*3 = 5; next = 0.5*2 + 0.5*5 = 3.5.
        close(next[0], 3.5);
        assert_eq!(scheduler.step_index(), 1);
    }

    #[test]
    fn final_step_returns_clean_estimate() {
        let mut scheduler = H3Scheduler::new(2, 1.0).unwrap();
        let next = scheduler.step(&[2.0, -1.0], &[3.0, 4.0]).unwrap();
        assert_eq!(next, vec![5.0, 3.0]);
        assert!(scheduler.is_complete());
        assert!(scheduler.step(&[1.0], &[0.0]).is_err());
    }

    #[test]
    fn rejects_invalid_parameters_and_shape_mismatch() {
        assert!(H3Scheduler::new(1, 12.0).is_err());
        assert!(H3Scheduler::new(100_001, 12.0).is_err());
        assert!(H3Scheduler::new(4, 0.0).is_err());
        assert!(H3Scheduler::new(4, f32::from_bits(1)).is_err());
        let mut scheduler = H3Scheduler::video(4).unwrap();
        assert!(scheduler.step(&[1.0], &[1.0, 2.0]).is_err());
        assert!(scheduler.step(&[f32::NAN], &[1.0]).is_err());
        assert!(scheduler.step(&[1.0], &[f32::INFINITY]).is_err());
        let mut overflow = H3Scheduler::new(3, 1.0).unwrap();
        assert!(overflow.step(&[f32::MAX], &[f32::MAX]).is_err());
        assert_eq!(overflow.step_index(), 0);
    }
}
