use super::*;

pub(crate) struct Spectrum {
  attack: f64,
  bar_gap: u16,
  bar_width: u16,
  bars: Vec<f64>,
  decay: f64,
  gradient: LinearGradient,
}

impl Spectrum {
  const EIGHTHS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

  pub(crate) fn bar_count(&self, width: u16) -> u16 {
    width.saturating_add(self.bar_gap)
      / self.bar_width.saturating_add(self.bar_gap)
  }

  fn color(&self, index: u16, count: u16, row: u16, height: u16) -> Color {
    let color = self.gradient.at(f32::from(index) / f32::from(count));

    let brightness = 0.5 + 0.5 * f32::from(row + 1) / f32::from(height);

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

  pub(crate) fn new(config: &Config) -> Result<Self> {
    Ok(Self {
      attack: config.attack,
      bar_gap: config.bar_gap,
      bar_width: config.bar_width.get(),
      bars: default(),
      decay: config.decay,
      gradient: GradientBuilder::new()
        .html_colors(&config.colors)
        .mode(BlendMode::Oklab)
        .build::<LinearGradient>()
        .context(error::Colors)?,
    })
  }

  pub(crate) fn update(&mut self, levels: &[f64]) {
    self.bars.resize(levels.len(), 0.0);

    for (bar, level) in self.bars.iter_mut().zip(levels) {
      let rate = if level > bar { self.attack } else { self.decay };

      *bar += (level - *bar) * rate;
    }
  }
}

impl Widget for &Spectrum {
  fn render(self, area: Rect, buf: &mut Buffer) {
    let count = self.bar_count(area.width);

    if count == 0 || area.height == 0 {
      return;
    }

    let span = area.width.saturating_add(self.bar_gap);

    let bottom = area.bottom() - 1;

    for (&bar, index) in self.bars.iter().zip(0..count) {
      let columns = area.x + Spectrum::column(index, count, span)
        ..area.x + Spectrum::column(index + 1, count, span) - self.bar_gap;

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
          self.color(index, count, row, area.height),
        );
      }

      if partial > 0 {
        Spectrum::fill(
          buf,
          columns.clone(),
          bottom - full,
          Spectrum::EIGHTHS[usize::from(partial - 1)],
          self.color(index, count, full, area.height),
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
      assert_eq!(
        Spectrum::new(&Config::default()).unwrap().bar_count(width),
        expected
      );
    }

    case(0, 0);
    case(1, 0);
    case(2, 1);
    case(5, 2);
    case(u16::MAX, 21_845);
  }

  #[test]
  fn render() {
    let mut spectrum = Spectrum::new(&Config::default()).unwrap();

    spectrum.bars = vec![1.0, 0.25];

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
      let mut spectrum = Spectrum::new(&Config::default()).unwrap();

      spectrum.bars = vec![start];

      spectrum.update(&[level]);

      assert_eq!(spectrum.bars, [expected]);
    }

    case(0.0, 1.0, 0.6);
    case(1.0, 0.0, 0.88);
  }
}
