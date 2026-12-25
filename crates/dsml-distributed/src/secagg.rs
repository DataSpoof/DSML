//! Secure aggregation: the server learns the sum of the clients' vectors and nothing else about any one
//! of them (Bonawitz et al., 2017).
//!
//! One round:
//!
//! 1. Every client makes fresh keys and sends an [`Advert`], signed with its long-term identity key.
//! 2. The server forwards all adverts. Every client checks the signatures and returns
//!    [encrypted shares](SecAggClient::share_keys) of its secrets for the other clients.
//! 3. The server forwards the shares. Every client sends its [masked vector](SecAggClient::mask): one
//!    mask per partner, which cancel in the sum, plus a mask of its own.
//! 4. The server tells everyone who answered. The clients [reveal](SecAggClient::reveal) shares of the
//!    pairwise keys of those who dropped out, and of the own masks of those who did not.
//! 5. The server [unmasks the sum](unmask).
//!
//! Every client refuses to reveal both secrets of one partner, because together they would uncover that
//! partner's vector. The threshold must be more than half of the clients, so the server cannot obtain
//! the two from different halves of the group either. If up to `c` clients may work with a
//! dishonest server, choose a threshold above `(n + c) / 2`.
//!
//! Values are added as 64-bit integers modulo 2^64, so the masks are perfectly uniform. Floating-point
//! masks would leak: a sum of large random numbers and a small value is not uniform.
//!
//! What this does **not** provide: the sum itself can reveal a lot when there are few clients (add
//! differential privacy), and a malicious client can send a wrong vector (the server cannot check it).

use dsml_core::{DsmlError, Result};
use dsml_security::aead;
use dsml_security::ed25519::{sign, verify, x25519_public, x25519_shared};
use dsml_security::{hmac_sha256, SecureRng};
use std::collections::{BTreeMap, BTreeSet};

/// A client's number within a round, from 1 to 255.
pub type Id = u8;

/// Fixed-point scale: values are resolved to 2^-24 (about 6e-8).
const SCALE: f64 = (1u64 << 24) as f64;

/// Largest magnitude of a value that may be aggregated; 255 of them cannot overflow.
pub const MAX_VALUE: f64 = (1u64 << 30) as f64;

/// Step 1: a client's fresh public keys.
#[derive(Clone, Debug, PartialEq)]
pub struct Advert {
    pub id: Id,
    mask_key: [u8; 32],
    share_key: [u8; 32],
    signature: [u8; 64],
}

fn advert_message(round: &[u8], id: Id, a: &[u8; 32], b: &[u8; 32]) -> Vec<u8> {
    let len = (round.len() as u64).to_le_bytes();
    [b"dsml-secagg/1\0", &len[..], round, &[id], a, b].concat()
}

/// Step 2: shares of one client's secrets, encrypted for one other client.
#[derive(Clone, Debug, PartialEq)]
pub struct SealedShare {
    pub from: Id,
    pub to: Id,
    data: Vec<u8>,
}

/// Step 4: which secret of a partner is being revealed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Secret {
    /// The key of the pairwise masks, for a client that dropped out.
    PairKey,
    /// The seed of the client's own mask, for a client that answered.
    OwnMask,
}

/// Step 4: one client's shares.
#[derive(Clone, Debug, PartialEq)]
pub struct Reveal {
    pub from: Id,
    shares: Vec<(Id, Secret, [u8; 32])>,
}

/// One participant in one round. Make a new one for every round.
pub struct SecAggClient {
    id: Id,
    round: Vec<u8>,
    threshold: usize,
    mask_secret: [u8; 32],
    share_secret: [u8; 32],
    own_mask: [u8; 32],
    partners: BTreeMap<Id, Advert>,
    /// Shares received from the partners: (pair key, own mask).
    held: BTreeMap<Id, ([u8; 32], [u8; 32])>,
    masked: bool,
    revealed: bool,
}

fn refuse<T>(m: impl std::fmt::Display) -> Result<T> {
    Err(DsmlError::security(format!("secure aggregation: {m}")))
}

fn pair_seed(secret: &[u8; 32], public: &[u8; 32], round: &[u8], label: &[u8]) -> Result<[u8; 32]> {
    let shared = x25519_shared(secret, public)?;
    let len = (round.len() as u64).to_le_bytes();
    Ok(hmac_sha256(&shared, &[label, &len, round].concat()))
}

fn add_mask(v: &mut [u64], seed: [u8; 32], negative: bool) {
    let mut r = SecureRng::from_key(seed);
    for x in v {
        let m = r.next_u64();
        *x = if negative {
            x.wrapping_sub(m)
        } else {
            x.wrapping_add(m)
        };
    }
}

impl SecAggClient {
    /// `round` must be unique for every round; `threshold` clients must stay until the end.
    pub fn new(id: Id, round: &[u8], threshold: usize) -> Result<Self> {
        if id == 0 || threshold < 2 {
            return Err(DsmlError::invalid(
                "client ids start at 1 and the threshold is at least 2",
            ));
        }
        let mut r = SecureRng::new();
        Ok(SecAggClient {
            id,
            round: round.to_vec(),
            threshold,
            mask_secret: r.bytes(),
            share_secret: r.bytes(),
            own_mask: r.bytes(),
            partners: BTreeMap::new(),
            held: BTreeMap::new(),
            masked: false,
            revealed: false,
        })
    }
    /// Step 1. `identity` is the seed of this client's long-term Ed25519 key.
    pub fn advertise(&self, identity: &[u8; 32]) -> Advert {
        let mask_key = x25519_public(&self.mask_secret);
        let share_key = x25519_public(&self.share_secret);
        let msg = advert_message(&self.round, self.id, &mask_key, &share_key);
        Advert {
            id: self.id,
            mask_key,
            share_key,
            signature: sign(identity, &msg),
        }
    }
    /// Step 2. `roster` holds everyone's long-term public key, obtained independently of the
    /// server: without it the server could pose as all the other clients.
    pub fn share_keys(
        &mut self,
        adverts: &[Advert],
        roster: &BTreeMap<Id, [u8; 32]>,
    ) -> Result<Vec<SealedShare>> {
        if !self.partners.is_empty() {
            return refuse("keys were already shared in this round");
        }
        let mut all = BTreeMap::new();
        for a in adverts {
            let msg = advert_message(&self.round, a.id, &a.mask_key, &a.share_key);
            let known = roster.get(&a.id);
            if !known.is_some_and(|k| verify(k, &msg, &a.signature).is_ok()) {
                return refuse(format!("the keys of client {} are not genuine", a.id));
            }
            if all.insert(a.id, a.clone()).is_some() {
                return refuse(format!("client {} appears twice", a.id));
            }
        }
        match all.remove(&self.id) {
            Some(me) if me.mask_key == x25519_public(&self.mask_secret) => {}
            _ => return refuse("this client's own keys are missing"),
        }
        let n = all.len() + 1;
        if self.threshold > n || 2 * self.threshold <= n {
            return refuse(format!(
                "a threshold of {} does not suit {n} clients: it must be more than half",
                self.threshold
            ));
        }
        let ids: Vec<Id> = all.keys().copied().chain([self.id]).collect();
        let pair = split(&self.mask_secret, self.threshold, &ids);
        let own = split(&self.own_mask, self.threshold, &ids);
        self.held.insert(self.id, (pair[&self.id], own[&self.id]));
        self.partners = all;
        self.partners
            .values()
            .map(|p| {
                let key = self.share_channel(p, self.id, p.id)?;
                let text = [pair[&p.id], own[&p.id]].concat();
                Ok(SealedShare {
                    from: self.id,
                    to: p.id,
                    data: aead::seal(&key, &[0; 12], &[self.id, p.id], &text),
                })
            })
            .collect()
    }
    /// A key for exactly one message: shares of `from` for `to` in this round.
    fn share_channel(&self, partner: &Advert, from: Id, to: Id) -> Result<[u8; 32]> {
        let label = [b"share\0", &[from, to][..]].concat();
        pair_seed(&self.share_secret, &partner.share_key, &self.round, &label)
    }
    /// Step 3. `shares` are the ones addressed to this client. Clients whose shares are missing are
    /// treated as absent from the start, by everyone, so the server must forward the same set to all.
    pub fn mask(&mut self, shares: &[SealedShare], values: &[f64]) -> Result<Vec<u64>> {
        if self.masked || self.partners.is_empty() {
            return refuse("masking happens once, after the keys were shared");
        }
        for s in shares.iter().filter(|s| s.to == self.id) {
            let Some(p) = self.partners.get(&s.from) else {
                return refuse(format!("a share from the unknown client {}", s.from));
            };
            let key = self.share_channel(p, s.from, s.to)?;
            let text = aead::open(&key, &[0; 12], &[s.from, s.to], &s.data)?;
            let (a, b) = text.split_at(text.len() / 2);
            match (a.try_into(), b.try_into()) {
                (Ok(a), Ok(b)) => self.held.insert(s.from, (a, b)),
                _ => return refuse("a malformed share"),
            };
        }
        let held = &self.held;
        self.partners.retain(|id, _| held.contains_key(id));
        if self.held.len() < self.threshold {
            return refuse("too few clients are left");
        }
        let mut v = values
            .iter()
            .map(|&x| {
                if x.abs() < MAX_VALUE {
                    Ok((x * SCALE).round() as i64 as u64)
                } else {
                    Err(DsmlError::invalid(format!(
                        "value {x} is not finite or too large to aggregate"
                    )))
                }
            })
            .collect::<Result<Vec<u64>>>()?;
        for p in self.partners.values() {
            let seed = pair_seed(&self.mask_secret, &p.mask_key, &self.round, b"mask\0")?;
            add_mask(&mut v, seed, self.id > p.id);
        }
        add_mask(&mut v, self.own_mask, false);
        self.masked = true;
        Ok(v)
    }
    /// Step 4. `answered` lists the clients whose masked vector arrived. This works once: a second
    /// list could be used to collect both secrets of someone.
    pub fn reveal(&mut self, answered: &BTreeSet<Id>) -> Result<Reveal> {
        if !self.masked || self.revealed {
            return refuse("shares are revealed once, after masking");
        }
        if answered.len() < self.threshold || !answered.contains(&self.id) {
            return refuse("too few clients answered, or this one was left out");
        }
        if let Some(x) = answered.iter().find(|i| !self.held.contains_key(i)) {
            return refuse(format!("client {x} is not part of this round"));
        }
        self.revealed = true;
        let shares = self
            .held
            .iter()
            .map(|(&id, &(pair, own))| match answered.contains(&id) {
                true => (id, Secret::OwnMask, own),
                false => (id, Secret::PairKey, pair),
            })
            .collect();
        Ok(Reveal {
            from: self.id,
            shares,
        })
    }
}

/// Step 5, on the server: the sum of the vectors in `masked`. `adverts` must contain exactly the
/// clients whose shares were forwarded in step 3.
pub fn unmask(
    round: &[u8],
    threshold: usize,
    adverts: &[Advert],
    masked: &BTreeMap<Id, Vec<u64>>,
    reveals: &[Reveal],
) -> Result<Vec<f64>> {
    let dim = masked.values().next().map_or(0, Vec::len);
    if masked.len() < threshold || masked.values().any(|v| v.len() != dim) {
        return refuse("too few vectors, or vectors of different lengths");
    }
    let mut points: BTreeMap<(Id, Secret), BTreeMap<Id, [u8; 32]>> = BTreeMap::new();
    for r in reveals {
        for (of, what, share) in &r.shares {
            points
                .entry((*of, *what))
                .or_default()
                .insert(r.from, *share);
        }
    }
    let recover = |id: Id, what: Secret| match points.get(&(id, what)) {
        Some(p) if p.len() >= threshold => Ok(join(p)),
        _ => refuse(format!("too few shares to finish without client {id}")),
    };
    let mut sum = vec![0u64; dim];
    for v in masked.values() {
        for (s, x) in sum.iter_mut().zip(v) {
            *s = s.wrapping_add(*x);
        }
    }
    let keys: BTreeMap<Id, [u8; 32]> = adverts.iter().map(|a| (a.id, a.mask_key)).collect();
    for (&id, key) in &keys {
        if masked.contains_key(&id) {
            add_mask(&mut sum, recover(id, Secret::OwnMask)?, true);
            continue;
        }
        // remove the masks that the others added for the missing client
        let secret = recover(id, Secret::PairKey)?;
        if x25519_public(&secret) != *key {
            return refuse(format!("the shares of client {id} do not fit together"));
        }
        for other in masked.keys() {
            let Some(public) = keys.get(other) else {
                return refuse(format!("no keys for client {other}"));
            };
            let seed = pair_seed(&secret, public, round, b"mask\0")?;
            add_mask(&mut sum, seed, *other < id);
        }
    }
    Ok(sum.iter().map(|&s| s as i64 as f64 / SCALE).collect())
}

/// Run a whole round in one process: the sum of the vectors, or an error. For simulations and tests;
/// in a deployment every client runs its own steps.
pub fn simulate(round: &[u8], vectors: &[Vec<f64>]) -> Result<Vec<f64>> {
    let n = u8::try_from(vectors.len())
        .map_err(|_| DsmlError::invalid("secure aggregation takes at most 255 clients"))?;
    let threshold = usize::from(n) / 2 + 1;
    let mut rng = SecureRng::new();
    let identities: Vec<[u8; 32]> = (0..n).map(|_| rng.bytes()).collect();
    let mut clients = (1..=n)
        .map(|i| SecAggClient::new(i, round, threshold))
        .collect::<Result<Vec<_>>>()?;
    let roster = (1..=n)
        .zip(&identities)
        .map(|(i, s)| (i, dsml_security::ed25519::public_key(s)))
        .collect();
    let adverts: Vec<Advert> = clients
        .iter()
        .zip(&identities)
        .map(|(c, s)| c.advertise(s))
        .collect();
    let mut shares = vec![];
    for c in &mut clients {
        shares.extend(c.share_keys(&adverts, &roster)?);
    }
    let mut masked = BTreeMap::new();
    for (c, v) in clients.iter_mut().zip(vectors) {
        masked.insert(c.id, c.mask(&shares, v)?);
    }
    let answered = masked.keys().copied().collect();
    let reveals = clients
        .iter_mut()
        .map(|c| c.reveal(&answered))
        .collect::<Result<Vec<_>>>()?;
    unmask(round, threshold, &adverts, &masked, &reveals)
}

// ---------------------------------------------------------------- Shamir secret sharing over GF(256)

/// Multiply in GF(2^8) with the AES polynomial, without secret-dependent branches.
fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut r = 0;
    for _ in 0..8 {
        r ^= a & (b & 1).wrapping_neg();
        a = (a << 1) ^ (0x1b & (a >> 7).wrapping_neg());
        b >>= 1;
    }
    r
}
/// a^254 = a^-1.
fn gf_inv(a: u8) -> u8 {
    let (mut r, mut p) = (1, a);
    for _ in 0..7 {
        p = gf_mul(p, p);
        r = gf_mul(r, p);
    }
    r
}

/// Any `t` of the shares recover the secret; fewer say nothing about it.
fn split(secret: &[u8; 32], t: usize, ids: &[Id]) -> BTreeMap<Id, [u8; 32]> {
    let mut rng = SecureRng::new();
    let coefficients: Vec<[u8; 32]> = (1..t).map(|_| rng.bytes()).collect();
    ids.iter()
        .map(|&x| {
            let share = std::array::from_fn(|i| {
                let high = coefficients
                    .iter()
                    .rev()
                    .fold(0, |acc, c| gf_mul(acc ^ c[i], x));
                high ^ secret[i]
            });
            (x, share)
        })
        .collect()
}
fn join(points: &BTreeMap<Id, [u8; 32]>) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (&x, share) in points {
        // Lagrange basis at zero; subtraction is xor
        let l = points
            .keys()
            .filter(|&&o| o != x)
            .fold(1, |l, &o| gf_mul(l, gf_mul(o, gf_inv(o ^ x))));
        for (o, s) in out.iter_mut().zip(share) {
            *o ^= gf_mul(*s, l);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Round {
        clients: Vec<SecAggClient>,
        adverts: Vec<Advert>,
        shares: Vec<SealedShare>,
        roster: BTreeMap<Id, [u8; 32]>,
    }
    fn start(n: u8, t: usize) -> Round {
        let mut clients: Vec<_> = (1..=n)
            .map(|i| SecAggClient::new(i, b"r1", t).unwrap())
            .collect();
        let roster = (1..=n)
            .map(|i| (i, dsml_security::ed25519::public_key(&[i; 32])))
            .collect();
        let adverts: Vec<_> = clients.iter().map(|c| c.advertise(&[c.id; 32])).collect();
        let shares = clients
            .iter_mut()
            .flat_map(|c| c.share_keys(&adverts, &roster).unwrap())
            .collect();
        Round {
            clients,
            adverts,
            shares,
            roster,
        }
    }

    #[test]
    fn shamir() {
        assert!((1..=255u8).all(|a| gf_mul(a, gf_inv(a)) == 1));
        let s = split(&[42; 32], 3, &[1, 2, 3, 4, 9]);
        let pick = |ids: &[Id]| join(&ids.iter().map(|i| (*i, s[i])).collect());
        assert_eq!(pick(&[1, 2, 3]), [42; 32]);
        assert_eq!(pick(&[9, 4, 2, 1]), [42; 32]);
        assert_ne!(pick(&[1, 2]), [42; 32]);
    }

    #[test]
    fn sum_is_exact_with_and_without_dropouts() {
        let v = |i: u8| vec![f64::from(i) + 0.5, -1.25 * f64::from(i), 1e-3];
        for gone in [vec![], vec![2], vec![1, 5]] {
            let mut r = start(5, 3);
            let mut masked = BTreeMap::new();
            for c in &mut r.clients {
                let m = c.mask(&r.shares, &v(c.id)).unwrap();
                assert_ne!(m[0], ((f64::from(c.id) + 0.5) * SCALE) as u64);
                if !gone.contains(&c.id) {
                    masked.insert(c.id, m);
                }
            }
            let answered: BTreeSet<Id> = masked.keys().copied().collect();
            let reveals: Vec<_> = r
                .clients
                .iter_mut()
                .filter(|c| answered.contains(&c.id))
                .map(|c| c.reveal(&answered).unwrap())
                .collect();
            let sum = unmask(b"r1", 3, &r.adverts, &masked, &reveals).unwrap();
            for d in 0..3 {
                let want: f64 = answered.iter().map(|&i| v(i)[d]).sum();
                assert!((sum[d] - want).abs() < 1e-6, "{sum:?}");
            }
            if gone.len() < 2 {
                assert!(unmask(b"r1", 3, &r.adverts, &masked, &reveals[..2]).is_err());
            }
        }
    }

    #[test]
    fn a_dishonest_server_gets_nowhere() {
        let mut r = start(5, 3);
        // replace a client's keys with its own
        let fake = SecAggClient::new(2, b"r1", 3).unwrap().advertise(&[99; 32]);
        let mut adverts = r.adverts.clone();
        adverts[1] = fake;
        let mut c = SecAggClient::new(1, b"r1", 3).unwrap();
        adverts[0] = c.advertise(&[1; 32]);
        assert!(c.share_keys(&adverts, &r.roster).is_err());
        // a threshold that two disjoint groups could reach
        let mut c = SecAggClient::new(1, b"r1", 2).unwrap();
        adverts = r.adverts.clone();
        adverts[0] = c.advertise(&[1; 32]);
        assert!(c.share_keys(&adverts, &r.roster).is_err());
        // replayed adverts from another round
        let mut c = SecAggClient::new(1, b"r2", 3).unwrap();
        adverts[0] = c.advertise(&[1; 32]);
        assert!(c.share_keys(&adverts, &r.roster).is_err());
        // changed shares
        let mut bad = r.shares.clone();
        bad.iter_mut().for_each(|s| s.data[0] ^= 1);
        assert!(r.clients[0].mask(&bad, &[1.0]).is_err());
        // asking twice, to get both secrets of client 5
        let c = &mut r.clients[1];
        assert!(c.reveal(&(1..=5).collect()).is_err(), "not before masking");
        c.mask(&r.shares, &[1.0]).unwrap();
        c.reveal(&(1..=5).collect()).unwrap();
        assert!(c.reveal(&(1..=4).collect()).is_err());
        assert!(r.clients[2].mask(&r.shares, &[f64::NAN]).is_err());
    }
}
