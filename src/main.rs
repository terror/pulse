use {
  analyzer::Analyzer,
  anyhow::{bail, Context},
  app::App,
  capture::Capture,
  colorgrad::{Gradient, GradientBuilder, LinearGradient},
  cpal::{
    traits::{DeviceTrait, HostTrait, StreamTrait},
    Device, ErrorKind, FromSample, Host, SampleFormat, SizedSample, Stream,
    StreamConfig, I24, U24,
  },
  ratatui::{
    buffer::Buffer,
    crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    layout::Rect,
    style::Color,
    widgets::Widget,
    DefaultTerminal,
  },
  realfft::{num_complex::Complex, RealFftPlanner, RealToComplex},
  ringbuf::{
    traits::{Consumer, Producer, Split},
    HeapCons, HeapRb,
  },
  spectrum::Spectrum,
  std::{
    collections::VecDeque,
    f32::consts::PI,
    ops::RangeInclusive,
    sync::{
      mpsc::{self, Receiver},
      Arc, LazyLock,
    },
    time::{Duration, Instant},
  },
};

mod analyzer;
mod app;
mod capture;
mod spectrum;

const BAR_COUNT: u16 = 32;

type Result<T = (), E = anyhow::Error> = std::result::Result<T, E>;

fn main() -> Result {
  let capture = Capture::start()?;
  ratatui::run(|terminal| App::new(capture).run(terminal))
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
