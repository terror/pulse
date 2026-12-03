use super::*;

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Config {
  pub(crate) attack: f64,
  pub(crate) bar_gap: u16,
  pub(crate) bar_width: NonZeroU16,
  pub(crate) colors: Vec<String>,
  pub(crate) decay: f64,
  pub(crate) headroom: f64,
  pub(crate) max_frequency: f64,
  pub(crate) min_frequency: f64,
  pub(crate) range: f64,
}

impl Default for Config {
  fn default() -> Self {
    Self {
      attack: 0.6,
      bar_gap: 1,
      bar_width: NonZeroU16::new(2).unwrap(),
      colors: [
        "#7b3fe4", "#3d6cf2", "#1fb5e8", "#2ee6b0", "#c8e65a", "#ffb347",
        "#ff6f91",
      ]
      .into_iter()
      .map(str::to_string)
      .collect(),
      decay: 0.12,
      headroom: 30.0,
      max_frequency: 16_000.0,
      min_frequency: 30.0,
      range: 60.0,
    }
  }
}

impl Config {
  pub(crate) fn load(path: Option<&Path>) -> Result<Self> {
    match path {
      Some(path) => confy::load_path(path),
      None => confy::load("pulse", Some("config")),
    }
    .map_err(Box::new)
    .context(error::ConfigLoad)
  }
}

#[cfg(test)]
mod tests {
  use {super::*, std::fs};

  #[test]
  fn parsing() {
    let directory = tempfile::tempdir().unwrap();

    let path = directory.path().join("config.toml");

    fs::write(&path, "bar_width = 3\nheadroom = 12.0\n").unwrap();

    assert_eq!(
      confy::load_path::<Config>(&path).unwrap(),
      Config {
        bar_width: NonZeroU16::new(3).unwrap(),
        headroom: 12.0,
        ..default()
      },
    );
  }
}
