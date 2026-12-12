//! Per-tile results kept across queries, grouped into layers by query signature.
use rg_core::{SourceId, TileCoord};
use rg_expr::Program;
use rg_plan::InputBinding;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct LayerId(u64);

/// One interned query signature. `P` holds whatever else, beyond the inputs
/// and expression, changes the cached values.
pub(super) struct Layer<P> {
    pub inputs: Vec<InputBinding>,
    pub program: Program,
    params: P,
    /// Clock tick of the last tile hit or insert.
    used: u64,
    tiles: usize,
    /// Summed weight of those tiles.
    weight: usize,
}

/// Interns `(inputs, program, params)` signatures. IDs are never reused.
pub(super) struct LayerRegistry<P> {
    layers: BTreeMap<LayerId, Layer<P>>,
    last_id: LayerId,
}

impl<P> Default for LayerRegistry<P> {
    fn default() -> Self {
        Self {
            layers: BTreeMap::new(),
            last_id: LayerId::default(),
        }
    }
}

impl<P: PartialEq> LayerRegistry<P> {
    fn find(&self, inputs: &[InputBinding], program: &Program, params: &P) -> Option<LayerId> {
        self.layers
            .iter()
            .find(|(_, l)| {
                l.params == *params && l.inputs == inputs && l.program.same_bytecode(program)
            })
            .map(|(&id, _)| id)
    }

    #[cfg(test)]
    pub fn contains_key(&self, id: &LayerId) -> bool {
        self.layers.contains_key(id)
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

/// What a cache's weight budget bounds.
#[derive(Clone, Copy)]
pub(super) enum Budget {
    /// All tiles and layer records together.
    Total(usize),
    /// The tiles of each layer separately.
    PerLayer(usize),
}

#[derive(Clone, Copy)]
pub(super) struct Limits<V, P> {
    pub budget: Budget,
    /// The least recently used unleased layer makes room for a new one.
    pub max_layers: usize,
    pub tile_weight: fn(&V) -> usize,
    pub layer_weight: fn(&Layer<P>) -> usize,
}

type Key = (LayerId, TileCoord);

/// Immutable forecast shared by the validity, histogram and page caches.
pub(super) type TilePriority = std::sync::Arc<dyn Fn(SourceId, TileCoord) -> i8 + Send + Sync>;

/// Tiles are evicted least recently used first. A layer goes with its last
/// tile unless a query holds a lease on it.
pub(super) struct TileCache<V, P = ()> {
    pub layers: LayerRegistry<P>,
    /// Layers selected by the active query. Their records outlive their tiles
    /// until `release_leases`, so the query can still fill them.
    pub leased: BTreeSet<LayerId>,
    pub tiles: BTreeMap<Key, (V, u64)>,
    /// Tiles by budget scope, then by the tick of their last use.
    pub lru: BTreeMap<(LayerId, u64), Key>,
    clock: u64,
    /// Weight of all tiles and layer records.
    pub bytes: usize,
    limits: Limits<V, P>,
    pub priority: Option<TilePriority>,
}

impl<V: Clone, P: PartialEq> TileCache<V, P> {
    pub fn new(limits: Limits<V, P>) -> Self {
        Self {
            layers: LayerRegistry::default(),
            leased: BTreeSet::new(),
            tiles: BTreeMap::new(),
            lru: BTreeMap::new(),
            clock: 0,
            bytes: 0,
            limits,
            priority: None,
        }
    }

    pub fn find(&self, inputs: &[InputBinding], program: &Program, params: &P) -> Option<LayerId> {
        self.layers.find(inputs, program, params)
    }

    /// Find or create the layer for a signature. A record too heavy for a
    /// total budget is not kept, so inserts under its ID are ignored.
    pub fn intern(&mut self, inputs: &[InputBinding], program: &Program, params: P) -> LayerId {
        if let Some(id) = self.find(inputs, program, &params) {
            return id;
        }
        self.layers.last_id.0 += 1;
        let id = self.layers.last_id;
        let layer = Layer {
            inputs: inputs.to_vec(),
            program: program.clone(),
            params,
            used: self.clock,
            tiles: 0,
            weight: 0,
        };
        let weight = (self.limits.layer_weight)(&layer);
        if let Budget::Total(max) = self.limits.budget {
            // Trimming can evict every tile, but no leased layer. Decline
            // this new signature if even the bare leases cannot coexist.
            if weight >= max || !self.fits_with_leases(weight, max) {
                return id;
            }
        }
        while self.layers.layers.len() >= self.limits.max_layers {
            let Some(oldest) = self
                .layers
                .layers
                .iter()
                .filter(|(id, _)| !self.leased.contains(id))
                .min_by_key(|(_, l)| l.used)
                .map(|(&id, _)| id)
            else {
                break;
            };
            self.drop_layers(&BTreeSet::from([oldest]));
        }
        self.bytes += weight;
        self.layers.layers.insert(id, layer);
        id
    }

    /// Under a total budget, leased signatures survive even if every tile is evicted.
    pub fn fits_with_leases(&self, weight: usize, max: usize) -> bool {
        weight <= max
            && (self.bytes <= max - weight
                || self
                    .leased
                    .iter()
                    .map(|id| (self.limits.layer_weight)(&self.layers.layers[id]))
                    .sum::<usize>()
                    <= max - weight)
    }

    /// Keep a registered layer until `release_leases`, then evict down to budget.
    pub fn lease(&mut self, id: LayerId) {
        if self.layers.layers.contains_key(&id) {
            self.leased.insert(id);
            self.trim(self.scope(id));
        }
    }

    /// End the active query's leases, dropping signatures it left empty
    /// (cancelled, wholly clipped, or evicted while leased).
    pub fn release_leases(&mut self) {
        let released = std::mem::take(&mut self.leased);
        // Free every empty record before any tile has to make room.
        for &id in &released {
            self.drop_if_unused(id);
        }
        for id in released {
            self.trim(self.scope(id));
        }
    }

    pub fn lookup(&mut self, key: Key) -> Option<V> {
        let scope = self.scope(key.0);
        let (value, used) = self.tiles.get_mut(&key)?;
        self.clock += 1;
        self.lru.remove(&(scope, *used));
        self.lru.insert((scope, self.clock), key);
        *used = self.clock;
        let value = value.clone();
        if let Some(layer) = self.layers.layers.get_mut(&key.0) {
            layer.used = self.clock;
        }
        Some(value)
    }

    pub fn insert(&mut self, key: Key, value: V) {
        let weight = (self.limits.tile_weight)(&value);
        let (Budget::Total(max) | Budget::PerLayer(max)) = self.limits.budget;
        let scope = self.scope(key.0);
        let Some(layer) = self.layers.layers.get_mut(&key.0) else {
            return;
        };
        if weight > max {
            return;
        }
        self.clock += 1;
        layer.used = self.clock;
        layer.weight += weight;
        self.bytes += weight;
        if let Some((old, used)) = self.tiles.insert(key, (value, self.clock)) {
            let old = (self.limits.tile_weight)(&old);
            layer.weight -= old;
            self.bytes -= old;
            self.lru.remove(&(scope, used));
        } else {
            layer.tiles += 1;
        }
        self.lru.insert((scope, self.clock), key);
        self.trim(scope);
    }

    /// Forget every layer which reads `source`, leased or not.
    pub fn invalidate(&mut self, source: SourceId) {
        let stale = self
            .layers
            .layers
            .iter()
            .filter(|(_, l)| l.inputs.iter().any(|i| i.source == source))
            .map(|(&id, _)| id)
            .collect();
        self.drop_layers(&stale);
    }

    /// Eviction order is shared by all layers under a total budget.
    fn scope(&self, id: LayerId) -> LayerId {
        match self.limits.budget {
            Budget::Total(_) => LayerId::default(),
            Budget::PerLayer(_) => id,
        }
    }

    fn over_budget(&self, scope: LayerId) -> bool {
        match self.limits.budget {
            Budget::Total(max) => self.bytes > max,
            Budget::PerLayer(max) => self
                .layers
                .layers
                .get(&scope)
                .is_some_and(|l| l.weight > max),
        }
    }

    fn trim(&mut self, scope: LayerId) {
        while self.over_budget(scope) {
            // Only leased layer records may remain: they are never evicted.
            let mut candidates = self.lru.range((scope, 0)..=(scope, u64::MAX));
            let victim = if let Some(score) = &self.priority {
                let mut best: Option<((i8, u64, LayerId, TileCoord), (&(LayerId, u64), &Key))> =
                    None;
                for entry @ (&(_, tick), &(layer, coord)) in candidates {
                    let bucket = self.layers.layers[&layer]
                        .inputs
                        .first()
                        .map_or(i8::MIN, |b| score(b.source, coord));
                    let rank = (bucket, tick, layer, coord);
                    if bucket == i8::MIN {
                        best = Some((rank, entry));
                        break;
                    }
                    if best.is_none_or(|(b, _)| rank < b) {
                        best = Some((rank, entry));
                    }
                }
                best.map(|(_, entry)| entry)
            } else {
                candidates.next()
            };
            let Some((&oldest, &key)) = victim else {
                break;
            };
            self.lru.remove(&oldest);
            let (value, _) = self.tiles.remove(&key).unwrap();
            let weight = (self.limits.tile_weight)(&value);
            let layer = self.layers.layers.get_mut(&key.0).unwrap();
            layer.tiles -= 1;
            layer.weight -= weight;
            self.bytes -= weight;
            self.drop_if_unused(key.0);
        }
    }

    fn drop_if_unused(&mut self, id: LayerId) {
        if !self.leased.contains(&id) && self.layers.layers.get(&id).is_some_and(|l| l.tiles == 0) {
            let layer = self.layers.layers.remove(&id).unwrap();
            self.bytes -= (self.limits.layer_weight)(&layer);
        }
    }

    fn drop_layers(&mut self, ids: &BTreeSet<LayerId>) {
        if ids.is_empty() {
            return;
        }
        for id in ids {
            if let Some(layer) = self.layers.layers.remove(id) {
                self.bytes -= (self.limits.layer_weight)(&layer) + layer.weight;
            }
            self.leased.remove(id);
        }
        self.tiles.retain(|(id, _), _| !ids.contains(id));
        self.lru.retain(|_, (id, _)| !ids.contains(id));
    }
}
