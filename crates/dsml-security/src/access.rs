//! Access control: RBAC with tenant scoping, hashed API keys, token-bucket rate
//! limiting (model-extraction / scraping defence) and per-tenant quotas.

use crate::crypto::{constant_time_eq, sha256};
use dsml_core::{DsmlError, Result};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::time::Instant;

/// Permissions on DSML resources.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Permission {
    ReadData,
    WriteData,
    TrainModel,
    Predict,
    ReadModel,
    ExportModel,
    DeleteModel,
    ManageKeys,
    ViewAudit,
}

/// A role is a named set of permissions.
#[derive(Clone, Debug)]
pub struct Role {
    pub name: String,
    pub permissions: HashSet<Permission>,
}

impl Role {
    pub fn new(name: &str, perms: &[Permission]) -> Self {
        Role {
            name: name.to_string(),
            permissions: perms.iter().copied().collect(),
        }
    }
    /// Built-in roles.
    pub fn viewer() -> Self {
        Role::new("viewer", &[Permission::ReadModel, Permission::Predict])
    }
    pub fn data_scientist() -> Self {
        Role::new(
            "data_scientist",
            &[
                Permission::ReadData,
                Permission::WriteData,
                Permission::TrainModel,
                Permission::Predict,
                Permission::ReadModel,
            ],
        )
    }
    pub fn admin() -> Self {
        Role::new(
            "admin",
            &[
                Permission::ReadData,
                Permission::WriteData,
                Permission::TrainModel,
                Permission::Predict,
                Permission::ReadModel,
                Permission::ExportModel,
                Permission::DeleteModel,
                Permission::ManageKeys,
                Permission::ViewAudit,
            ],
        )
    }
}

#[derive(Clone, Debug)]
struct Principal {
    tenant: String,
    roles: Vec<String>,
    key_hash: Option<[u8; 32]>,
}

/// Role-based access control with tenant isolation. Deny by default.
#[derive(Default)]
pub struct AccessControl {
    roles: HashMap<String, Role>,
    principals: HashMap<String, Principal>,
}

impl AccessControl {
    pub fn new() -> Self {
        let mut ac = AccessControl::default();
        for r in [Role::viewer(), Role::data_scientist(), Role::admin()] {
            ac.roles.insert(r.name.clone(), r);
        }
        ac
    }
    pub fn add_role(&mut self, role: Role) {
        self.roles.insert(role.name.clone(), role);
    }
    pub fn add_principal(&mut self, id: &str, tenant: &str, roles: &[&str]) -> Result<()> {
        for r in roles {
            if !self.roles.contains_key(*r) {
                return Err(DsmlError::security(format!("unknown role `{r}`")));
            }
        }
        self.principals.insert(
            id.to_string(),
            Principal {
                tenant: tenant.to_string(),
                roles: roles.iter().map(|s| s.to_string()).collect(),
                key_hash: None,
            },
        );
        Ok(())
    }
    /// Issue an API key with 256 bits of operating-system randomness; only its SHA-256 hash is
    /// stored. It replaces the principal's previous key. For keys that expire or are limited to
    /// some models, see [`crate::apikeys`].
    pub fn issue_api_key(&mut self, id: &str) -> Result<String> {
        let p = self
            .principals
            .get_mut(id)
            .ok_or_else(|| DsmlError::security(format!("unknown principal `{id}`")))?;
        let key = format!("dsml_{}", crate::rng::token(32));
        p.key_hash = Some(sha256(key.as_bytes()));
        Ok(key)
    }
    /// Invalidate the principal's API key. Returns whether there was one.
    pub fn revoke_api_key(&mut self, id: &str) -> bool {
        self.principals
            .get_mut(id)
            .is_some_and(|p| p.key_hash.take().is_some())
    }
    /// Authenticate an API key, returning the principal id.
    pub fn authenticate(&self, id: &str, api_key: &str) -> Result<&str> {
        let (pid, p) = self
            .principals
            .get_key_value(id)
            .ok_or_else(|| DsmlError::security("authentication failed"))?;
        match p.key_hash {
            Some(h) if constant_time_eq(&h, &sha256(api_key.as_bytes())) => Ok(pid.as_str()),
            _ => Err(DsmlError::security("authentication failed")),
        }
    }
    /// Authorise `principal` to perform `perm` on a resource owned by `tenant`.
    pub fn authorize(&self, principal: &str, perm: Permission, tenant: &str) -> Result<()> {
        let p = self
            .principals
            .get(principal)
            .ok_or_else(|| DsmlError::security(format!("unknown principal `{principal}`")))?;
        if p.tenant != tenant {
            return Err(DsmlError::security(format!(
                "cross-tenant access denied: `{principal}` cannot access tenant `{tenant}`"
            )));
        }
        let allowed = p
            .roles
            .iter()
            .filter_map(|r| self.roles.get(r))
            .any(|r| r.permissions.contains(&perm));
        if allowed {
            Ok(())
        } else {
            Err(DsmlError::security(format!(
                "`{principal}` lacks permission {perm:?}"
            )))
        }
    }
}

/// Clients a [`RateLimiter`] remembers at once.
const MAX_CLIENTS: usize = 100_000;

/// Token-bucket rate limiter keyed by client. Its memory is bounded: clients whose bucket has
/// refilled are forgotten when the table is full, and if none has, new clients are refused.
pub struct RateLimiter {
    capacity: f64,
    refill_per_sec: f64,
    buckets: Mutex<HashMap<String, (f64, Instant)>>,
}

impl RateLimiter {
    pub fn new(capacity: f64, refill_per_sec: f64) -> Self {
        RateLimiter {
            capacity,
            refill_per_sec,
            buckets: Mutex::new(HashMap::new()),
        }
    }
    /// A long-term average of `per_sec`, with bursts of ten seconds' worth.
    pub fn with_burst(per_sec: f64) -> Self {
        Self::new((10.0 * per_sec).max(1.0), per_sec)
    }
    /// The most that can ever be consumed at once.
    pub fn capacity(&self) -> f64 {
        self.capacity
    }
    /// Try to consume `cost` tokens; `Err` when the client is over its rate.
    pub fn check(&self, client: &str, cost: f64) -> Result<()> {
        self.check_at(client, cost, Instant::now())
    }
    pub fn check_at(&self, client: &str, cost: f64, now: Instant) -> Result<()> {
        if !(cost >= 0.0) {
            return Err(DsmlError::invalid("the cost must not be negative"));
        }
        let mut b = self.buckets.lock().expect("rate limiter lock");
        if b.len() >= MAX_CLIENTS && !b.contains_key(client) {
            b.retain(|_, (tokens, at)| {
                let idle = now.saturating_duration_since(*at).as_secs_f64();
                *tokens + idle * self.refill_per_sec < self.capacity
            });
            if b.len() >= MAX_CLIENTS {
                return Err(DsmlError::security("rate limiter is full"));
            }
        }
        let entry = b.entry(client.to_string()).or_insert((self.capacity, now));
        let elapsed = now.saturating_duration_since(entry.1).as_secs_f64();
        entry.0 = (entry.0 + elapsed * self.refill_per_sec).min(self.capacity);
        entry.1 = now;
        if entry.0 >= cost {
            entry.0 -= cost;
            Ok(())
        } else {
            Err(DsmlError::security(format!(
                "rate limit exceeded for `{client}`"
            )))
        }
    }
}

/// Per-tenant quotas (e.g. predictions per day, training jobs, storage bytes).
#[derive(Default)]
pub struct TenantQuotas {
    limits: HashMap<(String, String), u64>,
    used: Mutex<HashMap<(String, String), u64>>,
}

impl TenantQuotas {
    pub fn set_limit(&mut self, tenant: &str, resource: &str, limit: u64) {
        self.limits.insert((tenant.into(), resource.into()), limit);
    }
    pub fn consume(&self, tenant: &str, resource: &str, amount: u64) -> Result<u64> {
        let key = (tenant.to_string(), resource.to_string());
        let limit = *self.limits.get(&key).ok_or_else(|| {
            DsmlError::security(format!(
                "no quota configured for {tenant}/{resource} (deny by default)"
            ))
        })?;
        let mut used = self.used.lock().expect("quota lock");
        let u = used.entry(key).or_insert(0);
        if amount > limit.saturating_sub(*u) {
            return Err(DsmlError::resource(format!(
                "tenant `{tenant}` exceeded its `{resource}` quota of {limit}"
            )));
        }
        *u += amount;
        Ok(limit - *u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn rbac_keys_rate_quota() {
        let mut ac = AccessControl::new();
        ac.add_principal("alice", "acme", &["data_scientist"])
            .unwrap();
        ac.add_principal("eve", "evil", &["admin"]).unwrap();
        assert!(ac
            .authorize("alice", Permission::TrainModel, "acme")
            .is_ok());
        assert!(ac
            .authorize("alice", Permission::DeleteModel, "acme")
            .is_err());
        assert!(
            ac.authorize("eve", Permission::ReadModel, "acme").is_err(),
            "tenant isolation"
        );
        let old = ac.issue_api_key("alice").unwrap();
        let key = ac.issue_api_key("alice").unwrap();
        assert!(old != key && ac.authenticate("alice", &old).is_err());
        assert!(ac.authenticate("alice", &key).is_ok());
        assert!(ac.authenticate("alice", "dsml_wrong").is_err());
        assert!(ac.revoke_api_key("alice") && !ac.revoke_api_key("alice"));
        assert!(ac.authenticate("alice", &key).is_err());

        let rl = RateLimiter::new(2.0, 1.0);
        let t0 = Instant::now();
        assert!(rl.check_at("c", 1.0, t0).is_ok());
        assert!(rl.check_at("c", 1.0, t0).is_ok());
        assert!(rl.check_at("c", 1.0, t0).is_err());
        assert!(rl.check_at("c", 1.0, t0 + Duration::from_secs(1)).is_ok());

        assert!(rl.check_at("c", -5.0, t0).is_err(), "no refunds");

        let mut q = TenantQuotas::default();
        q.set_limit("acme", "predictions", 10);
        assert_eq!(q.consume("acme", "predictions", 7).unwrap(), 3);
        assert!(q.consume("acme", "predictions", 4).is_err());
        assert!(q.consume("other", "predictions", 1).is_err());
    }
}
