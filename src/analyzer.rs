use super::*;

pub(crate) struct Analyzer {
  bands: Vec<Band>,
  fft: Arc<dyn RealToComplex<f32>>,
  input: Vec<f32>,
  output: Vec<Complex<f32>>,
  reference: f64,
  sample_rate: f64,
  samples: VecDeque<f32>,
  scale: f64,
  scratch: Vec<Complex<f32>>,
  window: Vec<f32>,
}

impl Analyzer {
  const ATTACK: f64 = 0.05;
  const FFT_SIZE: u16 = 4096;
  const FLOOR: f64 = -70.0;
  const HEADROOM: f64 = 18.0;
  const MAX_FREQUENCY: f64 = 16_000.0;
  const MIN_FREQUENCY: f64 = 30.0;
  const RANGE: f64 = 55.0;
  const RELEASE: f64 = 0.01;

  fn layout(&self, count: u16) -> Vec<Band> {
    let bin_width = self.sample_rate / f64::from(Self::FFT_SIZE);

    let edge = |band: u16| {
      Self::MIN_FREQUENCY
        * (Self::MAX_FREQUENCY / Self::MIN_FREQUENCY)
          .powf(f64::from(band) / f64::from(count))
    };

    (0..count)
      .map(|band| {
        let (low, high) = (edge(band), edge(band + 1));

        Band::new(low..high, bin_width, Self::FFT_SIZE / 2)
      })
      .collect()
  }

  pub(crate) fn levels(&mut self, count: u16) -> Result<Vec<f64>> {
    if self.bands.len() != usize::from(count) {
      self.bands = self.layout(count);
    }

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

    let decibels = self
      .bands
      .iter()
      .map(|band| {
        10.0 * (band.power(&self.output) * self.scale).max(1e-12).log10()
      })
      .collect::<Vec<f64>>();

    let average = decibels
      .iter()
      .map(|decibels| decibels.max(Self::FLOOR))
      .sum::<f64>()
      / f64::from(count);

    let rate = if average > self.reference {
      Self::ATTACK
    } else {
      Self::RELEASE
    };

    self.reference += (average - self.reference) * rate;

    let top = self.reference + Self::HEADROOM;

    Ok(
      decibels
        .into_iter()
        .map(|decibels| {
          ((decibels - top + Self::RANGE) / Self::RANGE).clamp(0.0, 1.0)
        })
        .collect(),
    )
  }

  pub(crate) fn new(sample_rate: u32) -> Self {
    let fft = RealFftPlanner::<f32>::new()
      .plan_fft_forward(usize::from(Self::FFT_SIZE));

    let window = (0..Self::FFT_SIZE)
      .map(|i| {
        0.5
          * (1.0
            - (2.0 * PI * f32::from(i) / f32::from(Self::FFT_SIZE - 1)).cos())
      })
      .collect::<Vec<f32>>();

    let window_sum = window.iter().copied().map(f64::from).sum::<f64>();

    Self {
      bands: Vec::new(),
      input: fft.make_input_vec(),
      output: fft.make_output_vec(),
      reference: Self::FLOOR,
      sample_rate: f64::from(sample_rate),
      samples: VecDeque::from(vec![0.0; usize::from(Self::FFT_SIZE)]),
      scale: (2.0 / window_sum).powi(2),
      scratch: fft.make_scratch_vec(),
      window,
      fft,
    }
  }

  pub(crate) fn push(&mut self, samples: impl IntoIterator<Item = f32>) {
    self.samples.extend(samples);

    let excess = self
      .samples
      .len()
      .saturating_sub(usize::from(Self::FFT_SIZE));

    self.samples.drain(..excess);
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn silence() {
    assert_eq!(Analyzer::new(48_000).levels(4).unwrap(), [0.0; 4]);
  }

  #[test]
  fn sine() {
    let mut analyzer = Analyzer::new(48_000);

    analyzer.push(
      (0..Analyzer::FFT_SIZE)
        .map(|i| (2.0 * PI * 1000.0 * f32::from(i) / 48_000.0).sin()),
    );

    let loudest = analyzer
      .levels(32)
      .unwrap()
      .iter()
      .enumerate()
      .max_by(|(_, a), (_, b)| a.total_cmp(b))
      .unwrap()
      .0;

    assert_eq!(loudest, 18);
  }
}
