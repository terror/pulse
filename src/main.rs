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

const BAR_COUNT: usize = 32;

type Result<T = (), E = anyhow::Error> = std::result::Result<T, E>;

fn main() -> Result {
  let capture = Capture::start()?;
  ratatui::run(|terminal| App::new(capture).run(terminal))
}
