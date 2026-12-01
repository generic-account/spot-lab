//! Catalog pricing: on-demand from the catalog, spot = on-demand × (1 − discount) (arch §12.4).

use std::sync::Arc;

use super::Catalog;
use crate::error::CoreError;
use crate::traits::Pricing;
use crate::types::{Market, Time};

/// Time-invariant pricing from the catalog's `on_demand_per_hour` and a swept spot discount.
#[derive(Clone, Debug)]
pub struct CatalogPricing {
    catalog: Arc<Catalog>,
    spot_discount: f64,
}

impl CatalogPricing {
    /// `spot_discount` ∈ [0, 1).
    pub fn new(catalog: Arc<Catalog>, spot_discount: f64) -> Result<Self, CoreError> {
        if !(spot_discount.is_finite() && (0.0..1.0).contains(&spot_discount)) {
            return Err(CoreError::invalid(
                "spot_discount",
                format!("{spot_discount} not in [0, 1)"),
            ));
        }
        Ok(CatalogPricing {
            catalog,
            spot_discount,
        })
    }

    pub fn spot_discount(&self) -> f64 {
        self.spot_discount
    }

    /// Checks that `instance_type` exists and has an on-demand price. Planners call this for every
    /// candidate type before running, because [`Pricing::price_per_s`] cannot return an error.
    pub fn check_priced(&self, instance_type: &str) -> Result<(), CoreError> {
        match self.catalog.instance_type(instance_type) {
            None => Err(CoreError::invalid(
                "instance_type",
                format!("{instance_type:?} not in catalog"),
            )),
            Some(t) if t.on_demand_per_hour.is_none() => Err(CoreError::invalid(
                "instance_type",
                format!("{instance_type:?} has no on_demand_per_hour"),
            )),
            Some(_) => Ok(()),
        }
    }

    /// $/hour for a type and market, or `None` if unpriced/unknown.
    pub fn price_per_hour(&self, instance_type: &str, m: Market) -> Option<f64> {
        let od = self
            .catalog
            .instance_type(instance_type)?
            .on_demand_per_hour?;
        Some(match m {
            Market::OnDemand => od,
            Market::Spot => od * (1.0 - self.spot_discount),
        })
    }
}

impl Pricing for CatalogPricing {
    /// # Panics
    /// If the type is unknown or unpriced (an invariant violation: call
    /// [`CatalogPricing::check_priced`] at planning time).
    fn price_per_s(&self, instance_type: &str, m: Market, _t: Time) -> f64 {
        match self.price_per_hour(instance_type, m) {
            Some(p) => p / 3600.0,
            None => panic!("no price for instance type {instance_type:?} ({m}); check_priced must reject it at planning"),
        }
    }
}
