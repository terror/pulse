use super::*;

pub(crate) struct Analyzer {
  bin_width: f32,
  fft: Arc<dyn RealToComplex<f32>>,
  input: Vec<f32>,
  output: Vec<Complex<f32>>,
  samples: VecDeque<f32>,
  scratch: Vec<Complex<f32>>,
  window: Vec<f32>,
}

impl Analyzer {
  const FFT_SIZE: usize = 2048;
  const MAX_FREQUENCY: f32 = 16_000.0;
  const MIN_FREQUENCY: f32 = 20.0;

  #[allow(clippy::cast_precision_loss)]
  pub(crate) fn bands(&mut self) -> Result<[f32; BAR_COUNT]> {
    for ((input, sample), window) in
      self.input.iter_mut().zip(&self.samples).zip(&self.window)
    {
      *input = sample * window;
    }

    self.fft.process_with_scratch(
      &mut self.input,
      &mut self.output,
      &mut self.scratch,
    )?;

    Ok(std::array::from_fn(|band| {
      let magnitudes = &self.output[self.bins(band)];

      let average = magnitudes.iter().map(|bin| bin.norm()).sum::<f32>()
        / magnitudes.len() as f32;

      let boost = 1.0 + band as f32 / BAR_COUNT as f32 * 4.0;

      (average * boost * 25.0).ln_1p()
    }))
  }

  #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
  fn bins(&self, band: usize) -> RangeInclusive<usize> {
    let last = self.output.len() - 1;

    let bin = |frequency: f32| {
      ((frequency / self.bin_width).round() as usize).clamp(1, last)
    };

    bin(Self::frequency(band))..=bin(Self::frequency(band + 1))
  }

  #[allow(clippy::cast_precision_loss)]
  fn frequency(band: usize) -> f32 {
    Self::MIN_FREQUENCY
      * (Self::MAX_FREQUENCY / Self::MIN_FREQUENCY)
        .powf(band as f32 / BAR_COUNT as f32)
  }

  #[allow(clippy::cast_precision_loss)]
  pub(crate) fn new(sample_rate: u32) -> Self {
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(Self::FFT_SIZE);

    let window = (0..Self::FFT_SIZE)
      .map(|i| {
        0.5 * (1.0 - (2.0 * PI * i as f32 / (Self::FFT_SIZE - 1) as f32).cos())
      })
      .collect();

    Self {
      bin_width: sample_rate as f32 / Self::FFT_SIZE as f32,
      input: fft.make_input_vec(),
      output: fft.make_output_vec(),
      samples: VecDeque::from(vec![0.0; Self::FFT_SIZE]),
      scratch: fft.make_scratch_vec(),
      window,
      fft,
    }
  }

  pub(crate) fn push(&mut self, samples: impl IntoIterator<Item = f32>) {
    self.samples.extend(samples);

    let excess = self.samples.len().saturating_sub(Self::FFT_SIZE);

    self.samples.drain(..excess);
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn silence() {
    assert_eq!(Analyzer::new(44_100).bands().unwrap(), [0.0; BAR_COUNT]);
  }

  #[test]
  #[allow(clippy::cast_precision_loss)]
  fn sine() {
    let mut analyzer = Analyzer::new(44_100);

    analyzer.push(
      (0..Analyzer::FFT_SIZE)
        .map(|i| (2.0 * PI * 1000.0 * i as f32 / 44_100.0).sin()),
    );

    let bands = analyzer.bands().unwrap();

    let loudest = (0..BAR_COUNT)
      .max_by(|&a, &b| bands[a].total_cmp(&bands[b]))
      .unwrap();

    assert_eq!(loudest, 18);
  }
}
