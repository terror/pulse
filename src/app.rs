use super::*;

pub(crate) struct App {
  analyzer: Analyzer,
  capture: Capture,
  spectrum: Spectrum,
}

impl App {
  const FRAME_INTERVAL: Duration = Duration::from_millis(10);

  fn is_quit(event: &Event) -> bool {
    let Event::Key(key) = event else {
      return false;
    };

    if key.kind != KeyEventKind::Press {
      return false;
    }

    match key.code {
      KeyCode::Char('q') | KeyCode::Esc => true,
      KeyCode::Char('c') => key.modifiers.contains(KeyModifiers::CONTROL),
      _ => false,
    }
  }

  pub(crate) fn new(capture: Capture) -> Self {
    Self {
      analyzer: Analyzer::new(capture.sample_rate()),
      capture,
      spectrum: Spectrum::new(),
    }
  }

  fn quit_requested(deadline: Instant) -> Result<bool> {
    while let Some(timeout) = deadline.checked_duration_since(Instant::now()) {
      if !event::poll(timeout)? {
        break;
      }

      if Self::is_quit(&event::read()?) {
        return Ok(true);
      }
    }

    Ok(false)
  }

  pub(crate) fn run(mut self, terminal: &mut DefaultTerminal) -> Result {
    loop {
      let deadline = Instant::now() + Self::FRAME_INTERVAL;

      if self.capture.is_stale() {
        self.capture = Capture::start()?;
        self.analyzer = Analyzer::new(self.capture.sample_rate());
      }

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

#[cfg(test)]
mod tests {
  use {super::*, ratatui::crossterm::event::KeyEvent};

  #[test]
  fn is_quit() {
    #[track_caller]
    fn case(key: KeyEvent, expected: bool) {
      assert_eq!(App::is_quit(&Event::Key(key)), expected);
    }

    case(KeyCode::Char('q').into(), true);
    case(KeyCode::Esc.into(), true);
    case(
      KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
      true,
    );
    case(KeyCode::Char('c').into(), false);

    case(
      KeyEvent::new_with_kind(
        KeyCode::Char('q'),
        KeyModifiers::NONE,
        KeyEventKind::Release,
      ),
      false,
    );
  }
}
