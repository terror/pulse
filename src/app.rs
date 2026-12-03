use super::*;

pub(crate) struct App {
  analyzer: Analyzer,
  capture: Capture,
  spectrum: Spectrum,
}

impl App {
  const FRAME_INTERVAL: Duration = Duration::from_millis(10);

  pub(crate) fn new(capture: Capture) -> Self {
    Self {
      analyzer: Analyzer::new(capture.sample_rate()),
      capture,
      spectrum: Spectrum::default(),
    }
  }

  fn quit_requested(deadline: Instant) -> Result<bool> {
    while let Some(timeout) = deadline.checked_duration_since(Instant::now()) {
      if !event::poll(timeout)? {
        break;
      }

      if let Event::Key(key) = event::read()? {
        if key.kind == KeyEventKind::Press
          && (matches!(key.code, KeyCode::Char('q') | KeyCode::Esc)
            || key.code == KeyCode::Char('c')
              && key.modifiers.contains(KeyModifiers::CONTROL))
        {
          return Ok(true);
        }
      }
    }

    Ok(false)
  }

  pub(crate) fn run(mut self, terminal: &mut DefaultTerminal) -> Result {
    loop {
      let deadline = Instant::now() + Self::FRAME_INTERVAL;

      if let Some(error) = self.capture.error() {
        return Err(error).context("audio stream failed");
      }

      self.analyzer.push(self.capture.samples());

      self.spectrum.update(&self.analyzer.bands()?);

      terminal
        .draw(|frame| frame.render_widget(&self.spectrum, frame.area()))?;

      if Self::quit_requested(deadline)? {
        return Ok(());
      }
    }
  }
}
