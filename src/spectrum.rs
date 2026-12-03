use super::*;

static GRADIENT: LazyLock<LinearGradient> = LazyLock::new(|| {
  GradientBuilder::new()
    .html_colors(&[
      "#7b3fe4", "#3d6cf2", "#1fb5e8", "#2ee6b0", "#c8e65a", "#ffb347",
      "#ff6f91",
    ])
    .mode(BlendMode::Oklab)
    .build::<LinearGradient>()
    .unwrap()
});

#[derive(Default)]
pub(crate) struct Spectrum {
  bars: Vec<f64>,
}

impl Spectrum {
  const ATTACK: f64 = 0.6;
  const BAR_GAP: u16 = 1;
  const BAR_WIDTH: u16 = 2;
  const DECAY: f64 = 0.12;
  const EIGHTHS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

  pub(crate) fn bar_count(width: u16) -> u16 {
    width.saturating_add(Self::BAR_GAP) / (Self::BAR_WIDTH + Self::BAR_GAP)
  }

  fn color(index: u16, count: u16, row: u16, height: u16) -> Color {
    let color = GRADIENT.at(f32::from(index) / f32::from(count));

    let brightness = 0.35 + 0.65 * f32::from(row + 1) / f32::from(height);

    let [r, g, b, _] = colorgrad::Color::new(
      color.r * brightness,
      color.g * brightness,
      color.b * brightness,
      1.0,
    )
    .to_rgba8();

    Color::Rgb(r, g, b)
  }

  fn column(index: u16, count: u16, span: u16) -> u16 {
    u16::try_from(u32::from(index) * u32::from(span) / u32::from(count))
      .unwrap_or(span)
  }

  fn fill(
    buf: &mut Buffer,
    columns: Range<u16>,
    y: u16,
    symbol: char,
    color: Color,
  ) {
    for x in columns {
      if let Some(cell) = buf.cell_mut((x, y)) {
        cell.set_char(symbol).set_fg(color);
      }
    }
  }

  pub(crate) fn update(&mut self, levels: &[f64]) {
    self.bars.resize(levels.len(), 0.0);

    for (bar, level) in self.bars.iter_mut().zip(levels) {
      let rate = if level > bar {
        Self::ATTACK
      } else {
        Self::DECAY
      };

      *bar += (level - *bar) * rate;
    }
  }
}

impl Widget for &Spectrum {
  fn render(self, area: Rect, buf: &mut Buffer) {
    let count = Spectrum::bar_count(area.width);

    if count == 0 || area.height == 0 {
      return;
    }

    let span = area.width.saturating_add(Spectrum::BAR_GAP);

    let bottom = area.bottom() - 1;

    for (&bar, index) in self.bars.iter().zip(0..count) {
      let columns = area.x + Spectrum::column(index, count, span)
        ..area.x + Spectrum::column(index + 1, count, span) - Spectrum::BAR_GAP;

      let eighths = round(
        bar * f64::from(area.height) * 8.0,
        area.height.saturating_mul(8),
      );

      let (full, partial) = (eighths / 8, eighths % 8);

      for row in 0..full {
        Spectrum::fill(
          buf,
          columns.clone(),
          bottom - row,
          '█',
          Spectrum::color(index, count, row, area.height),
        );
      }

      if partial > 0 {
        Spectrum::fill(
          buf,
          columns.clone(),
          bottom - full,
          Spectrum::EIGHTHS[usize::from(partial - 1)],
          Spectrum::color(index, count, full, area.height),
        );
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use {super::*, ratatui::buffer::Cell};

  #[test]
  fn bar_count() {
    #[track_caller]
    fn case(width: u16, expected: u16) {
      assert_eq!(Spectrum::bar_count(width), expected);
    }

    case(0, 0);
    case(1, 0);
    case(2, 1);
    case(5, 2);
    case(u16::MAX, 21_845);
  }

  #[test]
  fn render() {
    let spectrum = Spectrum {
      bars: vec![1.0, 0.25],
    };

    let area = Rect::new(0, 0, 5, 2);

    let mut buf = Buffer::empty(area);

    spectrum.render(area, &mut buf);

    assert_eq!(
      buf
        .content()
        .chunks(5)
        .map(|row| row.iter().map(Cell::symbol).collect::<String>())
        .collect::<Vec<String>>(),
      ["██   ", "██ ▄▄"],
    );
  }

  #[test]
  fn update() {
    #[track_caller]
    fn case(start: f64, level: f64, expected: f64) {
      let mut spectrum = Spectrum { bars: vec![start] };

      spectrum.update(&[level]);

      assert_eq!(spectrum.bars, [expected]);
    }

    case(0.0, 1.0, 0.6);
    case(1.0, 0.0, 0.88);
  }
}
