use super::*;

#[derive(Debug, Snafu)]
#[snafu(context(suffix(false)), visibility(pub(crate)))]
pub(crate) enum Error {
  #[snafu(display("failed to build input stream for `{device}`"))]
  BuildStream {
    backtrace: Option<Backtrace>,
    device: String,
    source: cpal::Error,
  },
  #[snafu(display("invalid colors"))]
  Colors {
    backtrace: Option<Backtrace>,
    source: GradientBuilderError,
  },
  #[snafu(display("failed to load configuration"))]
  ConfigLoad {
    backtrace: Option<Backtrace>,
    source: Box<confy::ConfyError>,
  },
  #[snafu(display("no default output device found"))]
  DefaultOutputDevice { backtrace: Option<Backtrace> },
  #[snafu(display("failed to compute FFT"))]
  Fft {
    backtrace: Option<Backtrace>,
    source: FftError,
  },
  #[snafu(display("failed to get output config for `{device}`"))]
  OutputConfig {
    backtrace: Option<Backtrace>,
    device: String,
    source: cpal::Error,
  },
  #[snafu(display("failed to start audio stream"))]
  PlayStream {
    backtrace: Option<Backtrace>,
    source: cpal::Error,
  },
  #[snafu(display("audio stream failed"))]
  Stream {
    backtrace: Option<Backtrace>,
    source: cpal::Error,
  },
  #[snafu(display("terminal I/O failed"))]
  Terminal {
    backtrace: Option<Backtrace>,
    source: io::Error,
  },
  #[snafu(display("unsupported sample format `{format}`"))]
  UnsupportedSampleFormat {
    backtrace: Option<Backtrace>,
    format: SampleFormat,
  },
}
