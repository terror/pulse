use super::*;

#[derive(Debug, Parser)]
#[clap(
  about,
  author,
  version,
  help_template = "\
{before-help}{name} {version}

{about}

\x1b[1;4mUsage\x1b[0m: {usage}

{all-args}{after-help}
"
)]
pub(crate) struct Arguments {
  #[clap(long, value_name = "PATH")]
  config: Option<PathBuf>,
}

impl Arguments {
  pub(crate) fn run(self) -> Result {
    let config = Config::load(self.config.as_deref())?;
    let app = App::new(Capture::start()?, config)?;
    ratatui::run(|terminal| app.run(terminal))
  }
}

#[cfg(test)]
mod tests {
  use {super::*, clap::CommandFactory};

  #[test]
  fn command() {
    Arguments::command().debug_assert();
  }

  #[test]
  fn config() {
    assert_eq!(
      Arguments::try_parse_from(["pulse", "--config", "foo.toml"])
        .unwrap()
        .config,
      Some(PathBuf::from("foo.toml")),
    );
  }
}
