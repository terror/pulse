use super::*;

pub(crate) struct Capture {
  errors: Receiver<cpal::Error>,
  sample_rate: u32,
  samples: HeapCons<f32>,
  stream: Stream,
}

impl Capture {
  const BUFFER_SIZE: usize = 1 << 16;
  const PREFERRED_DEVICE: &str = "BlackHole";

  fn build<T>(device: &Device, config: StreamConfig) -> Result<Self>
  where
    T: SizedSample,
    f32: FromSample<T>,
  {
    let channels = usize::from(config.channels);
    let scale = f32::from(config.channels);

    let (mut producer, samples) = HeapRb::<f32>::new(Self::BUFFER_SIZE).split();

    let (sender, errors) = mpsc::channel();

    let stream = device.build_input_stream(
      config,
      move |data: &[T], _: &_| {
        producer.push_iter(data.chunks_exact(channels).map(|frame| {
          frame
            .iter()
            .map(|sample| sample.to_sample::<f32>())
            .sum::<f32>()
            / scale
        }));
      },
      move |error| {
        if error.kind() != ErrorKind::Xrun {
          sender.send(error).ok();
        }
      },
      None,
    )?;

    Ok(Self {
      errors,
      sample_rate: config.sample_rate,
      samples,
      stream,
    })
  }

  fn device(host: &Host) -> Result<Device> {
    let preferred = host
      .input_devices()?
      .find(|device| device.to_string().contains(Self::PREFERRED_DEVICE));

    match preferred {
      Some(device) => Ok(device),
      None => host
        .default_input_device()
        .context("no default input device found"),
    }
  }

  pub(crate) fn error(&self) -> Option<cpal::Error> {
    self.errors.try_recv().ok()
  }

  pub(crate) fn sample_rate(&self) -> u32 {
    self.sample_rate
  }

  pub(crate) fn samples(&mut self) -> impl Iterator<Item = f32> + '_ {
    self.samples.pop_iter()
  }

  pub(crate) fn start() -> Result<Self> {
    let device = Self::device(&cpal::default_host())?;

    let supported = device
      .default_input_config()
      .with_context(|| format!("failed to get input config for `{device}`"))?;

    let config = supported.config();

    let capture = match supported.sample_format() {
      SampleFormat::F32 => Self::build::<f32>(&device, config),
      SampleFormat::F64 => Self::build::<f64>(&device, config),
      SampleFormat::I8 => Self::build::<i8>(&device, config),
      SampleFormat::I16 => Self::build::<i16>(&device, config),
      SampleFormat::I24 => Self::build::<I24>(&device, config),
      SampleFormat::I32 => Self::build::<i32>(&device, config),
      SampleFormat::U8 => Self::build::<u8>(&device, config),
      SampleFormat::U16 => Self::build::<u16>(&device, config),
      SampleFormat::U24 => Self::build::<U24>(&device, config),
      SampleFormat::U32 => Self::build::<u32>(&device, config),
      format => bail!("unsupported sample format `{format}`"),
    }?;

    capture.stream.play()?;

    Ok(capture)
  }
}
