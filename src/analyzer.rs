use super::*;

struct Band {
  bins: RangeInclusive<usize>,
  gain: f32,
}

pub(crate) struct Analyzer {
  bands: Vec<Band>,
  fft: Arc<dyn RealToComplex<f32>>,
  input: Vec<f32>,
  output: Vec<Complex<f32>>,
  samples: VecDeque<f32>,
  scratch: Vec<Complex<f32>>,
  window: Vec<f32>,
}

impl Analyzer {
  const FFT_SIZE: u16 = 2048;
  const MAX_FREQUENCY: f64 = 16_000.0;
  const MIN_FREQUENCY: f64 = 20.0;

  pub(crate) fn bands(&mut self) -> Result<Vec<f32>> {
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

    Ok(
      self
        .bands
        .iter()
        .map(|band| {
          let (sum, count) = self.output[band.bins.clone()]
            .iter()
            .fold((0.0, 0.0), |(sum, count), bin| {
              (sum + bin.norm(), count + 1.0)
            });

          (sum / count * band.gain).ln_1p()
        })
        .collect(),
    )
  }

  pub(crate) fn new(sample_rate: u32) -> Self {
    let fft = RealFftPlanner::<f32>::new()
      .plan_fft_forward(usize::from(Self::FFT_SIZE));

    let bin_width = f64::from(sample_rate) / f64::from(Self::FFT_SIZE);

    let bin = |frequency: f64| {
      usize::from(round(frequency / bin_width, Self::FFT_SIZE / 2).max(1))
    };

    let frequency = |band: u16| {
      Self::MIN_FREQUENCY
        * (Self::MAX_FREQUENCY / Self::MIN_FREQUENCY)
          .powf(f64::from(band) / f64::from(BAR_COUNT))
    };

    let bands = (0..BAR_COUNT)
      .map(|band| Band {
        bins: bin(frequency(band))..=bin(frequency(band + 1)),
        gain: (1.0 + f32::from(band) / f32::from(BAR_COUNT) * 4.0) * 25.0,
      })
      .collect();

    let window = (0..Self::FFT_SIZE)
      .map(|i| {
        0.5
          * (1.0
            - (2.0 * PI * f32::from(i) / f32::from(Self::FFT_SIZE - 1)).cos())
      })
      .collect();

    Self {
      bands,
      input: fft.make_input_vec(),
      output: fft.make_output_vec(),
      samples: VecDeque::from(vec![0.0; usize::from(Self::FFT_SIZE)]),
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
    assert_eq!(
      Analyzer::new(44_100).bands().unwrap(),
      vec![0.0; usize::from(BAR_COUNT)],
    );
  }

  #[test]
  fn sine() {
    let mut analyzer = Analyzer::new(44_100);

    analyzer.push(
      (0..Analyzer::FFT_SIZE)
        .map(|i| (2.0 * PI * 1000.0 * f32::from(i) / 44_100.0).sin()),
    );

    let loudest = analyzer
      .bands()
      .unwrap()
      .iter()
      .enumerate()
      .max_by(|(_, a), (_, b)| a.total_cmp(b))
      .unwrap()
      .0;

    assert_eq!(loudest, 18);
  }
}
