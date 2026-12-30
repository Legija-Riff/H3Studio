#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture { Fl2va, Ref2va }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelVariant { Pruned20B, Original33B }

impl Architecture {
    pub fn label(self) -> &'static str { match self { Self::Fl2va => "FL2VA", Self::Ref2va => "Ref2VA" } }
    pub fn id(self, variant: ModelVariant) -> &'static str {
        match (self, variant) {
            (Self::Fl2va, ModelVariant::Pruned20B) => "minimax_h3_fl2va_pruned",
            (Self::Fl2va, ModelVariant::Original33B) => "minimax_h3_fl2va",
            (Self::Ref2va, ModelVariant::Pruned20B) => "minimax_h3_ref2va_pruned",
            (Self::Ref2va, ModelVariant::Original33B) => "minimax_h3_ref2va",
        }
    }
}

impl ModelVariant {
    pub fn label(self) -> &'static str { match self { Self::Pruned20B => "Pruned 20B", Self::Original33B => "Original 33B" } }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn architecture_ids_are_exact() {
        assert_eq!(Architecture::Fl2va.id(ModelVariant::Pruned20B), "minimax_h3_fl2va_pruned");
        assert_eq!(Architecture::Fl2va.id(ModelVariant::Original33B), "minimax_h3_fl2va");
        assert_eq!(Architecture::Ref2va.id(ModelVariant::Pruned20B), "minimax_h3_ref2va_pruned");
        assert_eq!(Architecture::Ref2va.id(ModelVariant::Original33B), "minimax_h3_ref2va");
    }
}
