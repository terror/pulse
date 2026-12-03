use super::*;

pub(crate) struct Band {
  weights: Vec<(usize, f64)>,
}

impl Band {
  pub(crate) fn new(
    frequencies: Range<f64>,
    bin_width: f64,
    bins: u16,
  ) -> Self {
    Self {
      weights: (1..=bins)
        .filter_map(|bin| {
          let center = f64::from(bin) * bin_width;

          let overlap = frequencies.end.min(center + bin_width / 2.0)
            - frequencies.start.max(center - bin_width / 2.0);

          (overlap > 0.0).then(|| (usize::from(bin), overlap / bin_width))
        })
        .collect(),
    }
  }

  pub(crate) fn power(&self, spectrum: &[Complex<f32>]) -> f64 {
    self
      .weights
      .iter()
      .map(|&(bin, weight)| f64::from(spectrum[bin].norm_sqr()) * weight)
      .sum()
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn new() {
    assert_eq!(
      Band::new(20.0..40.0, 10.0, 8).weights,
      [(2, 0.5), (3, 1.0), (4, 0.5)]
    );
  }
}
