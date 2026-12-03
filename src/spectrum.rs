use super::*;

static GRADIENT: LazyLock<LinearGradient> = LazyLock::new(|| {
  GradientBuilder::new()
    .html_colors(&["#b432dc", "#32c8dc", "#50c8a0", "#f06478", "#f096b4"])
    .build::<LinearGradient>()
    .unwrap()
});

#[derive(Default)]
pub(crate) struct Spectrum {
  bars: [f32; BAR_COUNT],
  peaks: [f32; BAR_COUNT],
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

  #[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
  )]
  fn color(index: usize, level: f32, shade: f32) -> Color {
    let color = GRADIENT.at(index as f32 / BAR_COUNT as f32);

    let brightness = shade * (1.0 + 0.2 * level);

    let channel =
      |value: f32| (value * brightness * 255.0).clamp(0.0, 255.0).round() as u8;

    Color::Rgb(channel(color.r), channel(color.g), channel(color.b))
  }

  fn fill(buf: &mut Buffer, x: u16, y: u16, symbol: char, color: Color) {
    for x in x..x + Self::BAR_WIDTH {
      if let Some(cell) = buf.cell_mut((x, y)) {
        cell.set_char(symbol).set_fg(color);
      }
    }
  }

  #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
  fn height(value: f32, area: Rect) -> u16 {
    ((value / Self::MAX_LEVEL).clamp(0.0, 1.0) * f32::from(area.height)).round()
      as u16
  }

  pub(crate) fn update(&mut self, targets: &[f32; BAR_COUNT]) {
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
  #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
  fn render(self, area: Rect, buf: &mut Buffer) {
    let step = Spectrum::BAR_WIDTH + Spectrum::BAR_GAP;

    let count = ((area.width + Spectrum::BAR_GAP) / step).min(BAR_COUNT as u16);

    if count == 0 || area.height == 0 {
      return;
    }

    let left = area.x + (area.width - (count * step - Spectrum::BAR_GAP)) / 2;

    let bottom = area.bottom() - 1;

    for (index, (&bar, &peak)) in self
      .bars
      .iter()
      .zip(&self.peaks)
      .take(usize::from(count))
      .enumerate()
    {
      let x = left + index as u16 * step;

      let height = Spectrum::height(bar, area);

      let level = f32::from(height) / f32::from(area.height);

      for row in 0..height {
        let symbol = Spectrum::BAR_SYMBOLS
          [(f32::from(row) / f32::from(area.height) * 7.0).round() as usize];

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
    let mut spectrum = Spectrum::default();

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
        bars: [start; BAR_COUNT],
        peaks: [start; BAR_COUNT],
      };

      spectrum.update(&[target; BAR_COUNT]);

      assert_eq!((spectrum.bars[0], spectrum.peaks[0]), (bar, peak));
    }

    case(0.0, 1.0, 0.7, 0.7);
    case(1.0, 0.0, 0.92, 0.98);
  }
}
