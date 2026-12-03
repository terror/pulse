use super::*;

pub(crate) struct App {
  analyzer: Analyzer,
  capture: Capture,
  config: Config,
  device_checked: Instant,
  spectrum: Spectrum,
}

impl App {
  const DEVICE_CHECK_INTERVAL: Duration = Duration::from_secs(1);
  const FRAME_INTERVAL: Duration = Duration::from_millis(16);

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

  pub(crate) fn new(capture: Capture, config: Config) -> Result<Self> {
    Ok(Self {
      analyzer: Analyzer::new(capture.sample_rate(), config.clone()),
      capture,
      device_checked: Instant::now(),
      spectrum: Spectrum::new(&config)?,
      config,
    })
  }

  fn quit_requested(deadline: Instant) -> Result<bool> {
    loop {
      if !event::poll(deadline.saturating_duration_since(Instant::now()))
        .context(error::Terminal)?
      {
        return Ok(false);
      }

      if Self::is_quit(&event::read().context(error::Terminal)?) {
        return Ok(true);
      }
    }
  }

  pub(crate) fn run(mut self, terminal: &mut DefaultTerminal) -> Result {
    loop {
      let deadline = Instant::now() + Self::FRAME_INTERVAL;

      if self.device_checked.elapsed() >= Self::DEVICE_CHECK_INTERVAL {
        self.device_checked = Instant::now();

        if self.capture.is_stale() {
          self.capture = Capture::start()?;
          self.analyzer =
            Analyzer::new(self.capture.sample_rate(), self.config.clone());
        }
      }

      if let Some(error) = self.capture.error() {
        return Err(error).context(error::Stream);
      }

      self.analyzer.push(self.capture.samples());

      let count = self
        .spectrum
        .bar_count(terminal.size().context(error::Terminal)?.width);

      self.spectrum.update(&self.analyzer.levels(count)?);

      terminal
        .draw(|frame| frame.render_widget(&self.spectrum, frame.area()))
        .context(error::Terminal)?;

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
