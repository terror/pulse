use super::*;

static GRADIENT: LazyLock<LinearGradient> = LazyLock::new(|| {
  GradientBuilder::new()
    .html_colors(&["#b432dc", "#32c8dc", "#50c8a0", "#f06478", "#f096b4"])
    .build::<LinearGradient>()
    .unwrap()
});

pub(crate) struct Spectrum {
  bars: Vec<f32>,
  peaks: Vec<f32>,
}

impl Spectrum {
  const ATTACK: f32 = 0.7;
  const BAR_GAP: u16 = 1;
  const BAR_SYMBOLS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
  const BAR_WIDTH: u16 = 2;
  const DECAY: f32 = 0.08;
  const MAX_LEVEL: f32 = 6.0;
  const PEAK_COLOR: Color = Color::Rgb(255, 255, 255);
  const PEAK_DECAY: f32 = 0.98;
  const PEAK_SYMBOL: char = '━';

  fn color(index: u16, level: f32, shade: f32) -> Color {
    let color = GRADIENT.at(f32::from(index) / f32::from(BAR_COUNT));

    let brightness = shade * (1.0 + 0.2 * level);

    let [r, g, b, _] = colorgrad::Color::new(
      color.r * brightness,
      color.g * brightness,
      color.b * brightness,
      1.0,
    )
    .to_rgba8();

    Color::Rgb(r, g, b)
  }

  fn fill(buf: &mut Buffer, x: u16, y: u16, symbol: char, color: Color) {
    for x in x..x + Self::BAR_WIDTH {
      if let Some(cell) = buf.cell_mut((x, y)) {
        cell.set_char(symbol).set_fg(color);
      }
    }
  }

  fn height(value: f32, area: Rect) -> u16 {
    round(
      f64::from(
        (value / Self::MAX_LEVEL).clamp(0.0, 1.0) * f32::from(area.height),
      ),
      area.height,
    )
  }

  pub(crate) fn new() -> Self {
    Self {
      bars: vec![0.0; usize::from(BAR_COUNT)],
      peaks: vec![0.0; usize::from(BAR_COUNT)],
    }
  }

  pub(crate) fn update(&mut self, targets: &[f32]) {
    for ((bar, peak), target) in
      self.bars.iter_mut().zip(&mut self.peaks).zip(targets)
    {
      let rate = if target > bar {
        Self::ATTACK
      } else {
        Self::DECAY
      };

      *bar += (target - *bar) * rate;

      *peak = if *bar > *peak {
        *bar
      } else {
        *peak * Self::PEAK_DECAY
      };
    }
  }
}

impl Widget for &Spectrum {
  fn render(self, area: Rect, buf: &mut Buffer) {
    let step = Spectrum::BAR_WIDTH + Spectrum::BAR_GAP;

    let count = ((area.width + Spectrum::BAR_GAP) / step).min(BAR_COUNT);

    if count == 0 || area.height == 0 {
      return;
    }

    let left = area.x + (area.width - (count * step - Spectrum::BAR_GAP)) / 2;

    let bottom = area.bottom() - 1;

    for ((&bar, &peak), index) in
      self.bars.iter().zip(&self.peaks).zip(0..count)
    {
      let x = left + index * step;

      let height = Spectrum::height(bar, area);

      let level = f32::from(height) / f32::from(area.height);

      for row in 0..height {
        let symbol = Spectrum::BAR_SYMBOLS[usize::from(round(
          f64::from(row) / f64::from(area.height) * 7.0,
          7,
        ))];

        let shade = 0.4 + 0.6 * (f32::from(row) / f32::from(height)).powf(0.7);

        Spectrum::fill(
          buf,
          x,
          bottom - row,
          symbol,
          Spectrum::color(index, level, shade),
        );
      }

      Spectrum::fill(
        buf,
        x,
        bottom - Spectrum::height(peak, area).min(area.height - 1),
        Spectrum::PEAK_SYMBOL,
        Spectrum::PEAK_COLOR,
      );
    }
  }
}

#[cfg(test)]
mod tests {
  use {super::*, ratatui::buffer::Cell};

  #[test]
  fn render() {
    let mut spectrum = Spectrum::new();

    spectrum.bars[0] = Spectrum::MAX_LEVEL;
    spectrum.peaks[0] = Spectrum::MAX_LEVEL;

    let area = Rect::new(0, 0, 2, 4);

    let mut buf = Buffer::empty(area);

    spectrum.render(area, &mut buf);

    assert_eq!(
      buf
        .content()
        .chunks(2)
        .map(|row| row.iter().map(Cell::symbol).collect::<String>())
        .collect::<Vec<String>>(),
      ["━━", "▅▅", "▃▃", "▁▁"],
    );
  }

  #[test]
  fn update() {
    #[track_caller]
    fn case(start: f32, target: f32, bar: f32, peak: f32) {
      let mut spectrum = Spectrum {
        bars: vec![start; usize::from(BAR_COUNT)],
        peaks: vec![start; usize::from(BAR_COUNT)],
      };

      spectrum.update(&vec![target; usize::from(BAR_COUNT)]);

      assert_eq!((spectrum.bars[0], spectrum.peaks[0]), (bar, peak));
    }

    case(0.0, 1.0, 0.7, 0.7);
    case(1.0, 0.0, 0.92, 0.98);
  }
}
