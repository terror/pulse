use {
  analyzer::Analyzer,
  app::App,
  band::Band,
  capture::Capture,
  colorgrad::{
    BlendMode, Gradient, GradientBuilder, GradientBuilderError, LinearGradient,
  },
  config::Config,
  cpal::{
    traits::{DeviceTrait, HostTrait, StreamTrait},
    Device, ErrorKind, FromSample, SampleFormat, SizedSample, Stream,
    StreamConfig, I24, U24,
  },
  error::Error,
  ratatui::{
    buffer::Buffer,
    crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    layout::Rect,
    style::Color,
    widgets::Widget,
    DefaultTerminal,
  },
  realfft::{num_complex::Complex, FftError, RealFftPlanner, RealToComplex},
  ringbuf::{
    traits::{Consumer, Producer, Split},
    HeapCons, HeapRb,
  },
  serde::{Deserialize, Serialize},
  snafu::{ErrorCompat, OptionExt, ResultExt, Snafu},
  spectrum::Spectrum,
  std::{
    backtrace::{Backtrace, BacktraceStatus},
    collections::VecDeque,
    f32::consts::PI,
    io,
    num::NonZeroU16,
    ops::Range,
    process::ExitCode,
    sync::{
      mpsc::{self, Receiver},
      Arc,
    },
    time::{Duration, Instant},
  },
};

mod analyzer;
mod app;
mod band;
mod capture;
mod config;
mod error;
mod spectrum;

type Result<T = (), E = Error> = std::result::Result<T, E>;

fn main() -> ExitCode {
  if let Err(err) = run() {
    eprintln!("error: {err}");

    let causes = err.iter_chain().skip(1).collect::<Vec<_>>();

    for (i, cause) in causes.iter().enumerate() {
      eprintln!(
        "       {}─ {cause}",
        if i == causes.len() - 1 { '└' } else { '├' }
      );
    }

    if let Some(backtrace) = ErrorCompat::backtrace(&err) {
      if backtrace.status() == BacktraceStatus::Captured {
        eprintln!();
        eprintln!("backtrace:");
        eprintln!("{backtrace}");
      }
    }

    return ExitCode::FAILURE;
  }

  ExitCode::SUCCESS
}

fn default<T: Default>() -> T {
  T::default()
}

fn run() -> Result {
  let config = Config::load()?;
  let app = App::new(Capture::start()?, config)?;
  ratatui::run(|terminal| app.run(terminal))
}

fn round(value: f64, max: u16) -> u16 {
  (0..=max)
    .rev()
    .find(|&n| f64::from(n) - 0.5 <= value)
    .unwrap_or_default()
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn rounding() {
    #[track_caller]
    fn case(value: f64, expected: u16) {
      assert_eq!(round(value, 10), expected);
    }

    case(-1.0, 0);
    case(2.4, 2);
    case(2.5, 3);
    case(11.0, 10);
    case(f64::NAN, 0);
  }
}
