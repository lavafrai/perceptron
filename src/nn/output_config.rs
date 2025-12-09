#[derive(Clone)]
pub struct OutputConfig {
    pub labels: Vec<String>,
}

impl OutputConfig {
    pub fn numeric(count: usize) -> Self {
        Self {
            labels: (0..count).map(|i| i.to_string()).collect(),
        }
    }

    pub fn custom(labels: Vec<&str>) -> Self {
        Self {
            labels: labels.into_iter().map(|s| s.to_string()).collect(),
        }
    }

    pub fn num_classes(&self) -> usize {
        self.labels.len()
    }

    pub fn label(&self, index: usize) -> &str {
        self.labels.get(index).map(|s| s.as_str()).unwrap_or("?")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_numeric_config() {
        let config = OutputConfig::numeric(10);
        assert_eq!(config.num_classes(), 10);
        assert_eq!(config.label(0), "0");
        assert_eq!(config.label(9), "9");
    }

    #[test]
    fn test_custom_config() {
        let config = OutputConfig::custom(vec!["cat", "dog", "bird"]);
        assert_eq!(config.num_classes(), 3);
        assert_eq!(config.label(0), "cat");
        assert_eq!(config.label(1), "dog");
        assert_eq!(config.label(2), "bird");
    }
}

