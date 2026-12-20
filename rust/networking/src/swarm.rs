use std::collections::{BTreeMap, VecDeque};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

pub(crate) use crate::swarm::transport::data_plane_trust;
#[cfg(test)]
pub(crate) use crate::swarm::transport::preshared_key_for;
use crate::swarm::transport::tcp_transport;
use crate::{alias, discovery};
pub use behaviour::{Behaviour, BehaviourEvent};
use futures_lite::{Stream, StreamExt};
use libp2p::{PeerId, SwarmBuilder, identity, swarm::SwarmEvent};
use libp2p_gossipsub as gossipsub;
use tokio::sync::{Notify, mpsc, oneshot};

/// The current version of the network: this prevents devices running different versions of the
/// software from interacting with each other.
///
/// THE RULE (#659): any change to wire behavior in this crate — protocol ids,
/// topics, message framing, behaviour composition — bumps this constant IN
/// THE SAME COMMIT and adds an entry to `rust/networking/WIRE_COMPAT.md`
/// (CI enforces the pairing). The pnet pre-shared key derives from this
/// value, so a bump makes wire-incompatible builds fail loudly at connect
/// instead of half-working: the telemetry-isolation change (31e3f333)
/// shipped without a bump, and a fresh build against a stale fleet
/// produced a fully-synced node that was invisible to membership because
/// its telemetry protocol had no peers while events flowed fine.
pub const NETWORK_VERSION: &[u8] = b"v0.0.3";
pub const OVERRIDE_VERSION_ENV_VAR: &str = "SKULK_LIBP2P_NAMESPACE";
const ELECTION_TOPIC: &str = "election_messages";
const ELECTION_PROTOCOL_PREFIX: &str = "/skulk/election/meshsub";
const TELEMETRY_TOPIC: &str = "telemetry";
const TELEMETRY_PROTOCOL_PREFIX: &str = "/skulk/telemetry/meshsub";
const TELEMETRY_NO_PEER_GRACE: Duration = Duration::from_secs(30);
const TELEMETRY_NO_PEER_REPORT_INTERVAL: Duration = Duration::from_secs(60);

#[derive(Default)]
struct TelemetryNoPeerReporter {
    first_failure_at: Option<Instant>,
    previous_report_at: Option<Instant>,
    consecutive_failures: u64,
}

struct TelemetryNoPeerReport {
    elapsed: Duration,
    failures: u64,
}

impl TelemetryNoPeerReporter {
    fn observe(
        &mut self,
        connected_no_peer_failure: bool,
        observed_at: Instant,
    ) -> Option<TelemetryNoPeerReport> {
        // A standalone node normally has no remote subscribers. Only diagnose
        // repeated failures while another authenticated connection is present.
        if !connected_no_peer_failure {
            *self = Self::default();
            return None;
        }
        let first_failure_at = *self.first_failure_at.get_or_insert(observed_at);
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        let elapsed = observed_at.saturating_duration_since(first_failure_at);
        if elapsed < TELEMETRY_NO_PEER_GRACE
            || self.previous_report_at.is_some_and(|previous| {
                observed_at.saturating_duration_since(previous)
                    < TELEMETRY_NO_PEER_REPORT_INTERVAL
            })
        {
            return None;
        }
        self.previous_report_at = Some(observed_at);
        Some(TelemetryNoPeerReport {
            elapsed,
            failures: self.consecutive_failures,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
struct TelemetrySubscriberSnapshot {
    known_peers: usize,
    protocol_peers: BTreeMap<&'static str, usize>,
    topic_subscribers: usize,
    mesh_peers: usize,
    locally_subscribed: bool,
}

fn telemetry_subscriber_snapshot(
    behaviour: &gossipsub::Behaviour,
    topic: &gossipsub::TopicHash,
) -> TelemetrySubscriberSnapshot {
    // Upstream exposes protocol values without re-exporting their enum. Its
    // public static labels preserve every kind without parsing Debug output or
    // depending on private variants. Counts never contain peer identities.
    let mut protocol_peers = BTreeMap::new();
    for (_, kind) in behaviour.peer_protocol() {
        *protocol_peers.entry(kind.as_static_ref()).or_insert(0) += 1;
    }
    TelemetrySubscriberSnapshot {
        known_peers: behaviour.all_peers().count(),
        protocol_peers,
        topic_subscribers: behaviour
            .all_peers()
            .filter(|(_, topics)| topics.iter().any(|subscribed| *subscribed == topic))
            .count(),
        mesh_peers: behaviour.mesh_peers(topic).count(),
        locally_subscribed: behaviour.topics().any(|subscribed| subscribed == topic),
    }
}

// Uses oneshot senders to emulate function calling apis while avoiding requiring unique ownership
// of the Swarm.
pub enum ToSwarm {
    ListenAddresses {
        result_sender: oneshot::Sender<Vec<String>>,
    },
    Unsubscribe {
        topic: String,
        result_sender: oneshot::Sender<bool>,
    },
    Subscribe {
        topic: String,
        result_sender: oneshot::Sender<Result<bool, gossipsub::SubscriptionError>>,
    },
    Publish {
        topic: String,
        data: Vec<u8>,
        result_sender: oneshot::Sender<Result<gossipsub::MessageId, gossipsub::PublishError>>,
    },
}
pub enum FromSwarm {
    Message {
        from: PeerId,
        topic: String,
        data: Vec<u8>,
    },
    Discovered {
        peer_id: PeerId,
        // The connection's observed remote endpoint (#662): the Python side
        // records the authenticated session as a first-class topology path,
        // so a member whose advertised addresses are all unreachable (a
        // NAT'd/proxied remote node) still gets a truthful topology edge.
        remote_ip: String,
        remote_tcp_port: u16,
    },
    Expired {
        peer_id: PeerId,
    },
}

pub struct Swarm {
    swarm: libp2p::Swarm<Behaviour>,
    from_client: mpsc::Receiver<ToSwarm>,
}

struct QueueState {
    events: VecDeque<FromSwarm>,
    queued_bytes: usize,
    closed: bool,
    dropped_non_telemetry: u64,
    last_drop_log: Option<Instant>,
}

/// Non-blocking bounded handoff queue from the dedicated Swarm driver to its
/// consumer, enforcing both an event-count ceiling and an aggregate payload
/// byte ceiling so the Swarm driver never stalls on a slow consumer and
/// retained payloads stay strictly bounded.
struct SwarmEventQueue {
    state: StdMutex<QueueState>,
    max_events: usize,
    max_bytes: usize,
    receiver_dropped: AtomicBool,
    notify: Notify,
}

impl FromSwarm {
    fn payload_bytes(&self) -> usize {
        match self {
            Self::Message { data, .. } => data.len(),
            Self::Discovered { .. } | Self::Expired { .. } => 0,
        }
    }

    fn is_telemetry(&self) -> bool {
        matches!(self, Self::Message { topic, .. } if topic == TELEMETRY_TOPIC)
    }

    fn is_election(&self) -> bool {
        matches!(self, Self::Message { topic, .. } if topic == ELECTION_TOPIC)
    }

    fn is_ordinary_message(&self) -> bool {
        matches!(self, Self::Message { .. }) && !self.is_telemetry() && !self.is_election()
    }
}

impl SwarmEventQueue {
    fn new(max_events: usize, max_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            state: StdMutex::new(QueueState {
                events: VecDeque::new(),
                queued_bytes: 0,
                closed: false,
                dropped_non_telemetry: 0,
                last_drop_log: None,
            }),
            max_events: max_events.max(1),
            max_bytes: max_bytes.max(1),
            receiver_dropped: AtomicBool::new(false),
            notify: Notify::new(),
        })
    }

    fn evict_first_matching(
        state: &mut QueueState,
        predicate: impl Fn(&FromSwarm) -> bool,
    ) -> Option<FromSwarm> {
        let pos = state.events.iter().position(predicate)?;
        let removed = state.events.remove(pos)?;
        state.queued_bytes = state.queued_bytes.saturating_sub(removed.payload_bytes());
        Some(removed)
    }

    fn fits(&self, state: &QueueState, item_bytes: usize) -> bool {
        state.events.len() < self.max_events
            && (state.events.is_empty()
                || state.queued_bytes.saturating_add(item_bytes) <= self.max_bytes)
    }

    /// Enqueue `item` without blocking. Returns `false` if the receiver has
    /// already been dropped.
    fn push(&self, item: FromSwarm) -> bool {
        if self.receiver_dropped.load(Ordering::Acquire) {
            return false;
        }
        let item_bytes = item.payload_bytes();
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.closed {
            return false;
        }

        if !self.fits(&state, item_bytes) {
            // Shed lossy telemetry first: prefer evicting older queued
            // telemetry so the latest telemetry or higher-priority control /
            // election / connection events fit within the budget.
            while !self.fits(&state, item_bytes)
                && Self::evict_first_matching(&mut state, FromSwarm::is_telemetry).is_some()
            {}
        }

        let mut keep_item = true;
        if !self.fits(&state, item_bytes) {
            if item.is_telemetry() {
                // Queue is saturated with higher-priority work; drop incoming
                // lossy telemetry rather than displacing control/election/connection events.
                keep_item = false;
            } else if item.is_ordinary_message() {
                // Ordinary control traffic may evict older ordinary messages,
                // but MUST NEVER evict election or connection events.
                while !self.fits(&state, item_bytes)
                    && Self::evict_first_matching(&mut state, FromSwarm::is_ordinary_message)
                        .is_some()
                {
                    state.dropped_non_telemetry = state.dropped_non_telemetry.saturating_add(1);
                }
                if !self.fits(&state, item_bytes) {
                    // Only election/connection events remain; drop the incoming
                    // ordinary message instead of starving election or topology.
                    state.dropped_non_telemetry = state.dropped_non_telemetry.saturating_add(1);
                    keep_item = false;
                }
            } else {
                // Protected event (election or connection state): evict oldest
                // ordinary messages first, then oldest election message, and
                // only fall back to front eviction if saturated with connections.
                while !self.fits(&state, item_bytes) {
                    let evicted =
                        Self::evict_first_matching(&mut state, FromSwarm::is_ordinary_message)
                            .or_else(|| {
                                Self::evict_first_matching(&mut state, FromSwarm::is_election)
                            })
                            .or_else(|| {
                                let front = state.events.pop_front()?;
                                state.queued_bytes =
                                    state.queued_bytes.saturating_sub(front.payload_bytes());
                                Some(front)
                            });
                    if evicted.is_none() {
                        break;
                    }
                    state.dropped_non_telemetry = state.dropped_non_telemetry.saturating_add(1);
                }
            }
        }

        if keep_item {
            state.queued_bytes = state.queued_bytes.saturating_add(item_bytes);
            state.events.push_back(item);
        }
        drop(state);
        if keep_item {
            self.notify.notify_one();
        }
        true
    }

    fn take_drop_log_snapshot(&self, state: &mut QueueState) -> Option<(usize, usize, u64)> {
        if state.dropped_non_telemetry == 0 {
            return None;
        }
        let now = Instant::now();
        let should_log = state
            .last_drop_log
            .is_none_or(|prev| now.saturating_duration_since(prev) >= Duration::from_secs(10));
        if !should_log {
            return None;
        }
        let snapshot = (
            state.events.len(),
            state.queued_bytes,
            state.dropped_non_telemetry,
        );
        state.dropped_non_telemetry = 0;
        state.last_drop_log = Some(now);
        Some(snapshot)
    }

    fn emit_drop_warning(&self, snapshot: Option<(usize, usize, u64)>) {
        if let Some((events_len, queued_bytes, dropped)) = snapshot {
            log::warn!(
                "libp2p swarm inbound queue saturated (events={}, bytes={}, max_events={}, max_bytes={}); shed {} non-telemetry event(s) to keep swarm driver responsive",
                events_len,
                queued_bytes,
                self.max_events,
                self.max_bytes,
                dropped,
            );
        }
    }

    fn close(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.closed = true;
        drop(state);
        self.notify.notify_waiters();
    }
}

/// Ensures the queue is closed and waiting receivers are woken even if the
/// spawned driver task is aborted before it starts or mid-poll.
struct QueueCloseGuard(Arc<SwarmEventQueue>);

impl Drop for QueueCloseGuard {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Consumer half of the bounded non-blocking Swarm event queue.
pub struct SwarmEventReceiver {
    queue: Arc<SwarmEventQueue>,
}

impl SwarmEventReceiver {
    /// Synchronously drain up to `limit` already-queued events without
    /// suspending or entering Tokio.
    #[must_use]
    pub fn try_recv_many(&mut self, limit: usize) -> Vec<FromSwarm> {
        let limit = limit.max(1);
        let (batch, drop_snapshot) = {
            let mut state = self
                .queue
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let take = state.events.len().min(limit);
            let mut batch = Vec::with_capacity(take);
            for _ in 0..take {
                if let Some(ev) = state.events.pop_front() {
                    state.queued_bytes = state.queued_bytes.saturating_sub(ev.payload_bytes());
                    batch.push(ev);
                }
            }
            let snapshot = self.queue.take_drop_log_snapshot(&mut state);
            (batch, snapshot)
        };
        // Emit saturation warnings on the consumer path after releasing the
        // mutex so the Swarm driver never waits on the Python log bridge / GIL.
        self.queue.emit_drop_warning(drop_snapshot);
        batch
    }

    /// Await the next queued event, or `None` once the driver has stopped and
    /// all queued events have been drained.
    pub async fn recv(&mut self) -> Option<FromSwarm> {
        self.recv_many(1).await.into_iter().next()
    }

    /// Await at least one queued event and drain up to `limit` ready events in
    /// one lock acquisition. Returns an empty vector once the driver closes.
    pub async fn recv_many(&mut self, limit: usize) -> Vec<FromSwarm> {
        let limit = limit.max(1);
        loop {
            // Register the notification future BEFORE checking the queue so a
            // concurrent push between lock release and `.await` cannot be lost.
            let notified = self.queue.notify.notified();
            let ready = {
                let mut state = self
                    .queue
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if !state.events.is_empty() {
                    let take = state.events.len().min(limit);
                    let mut batch = Vec::with_capacity(take);
                    for _ in 0..take {
                        if let Some(ev) = state.events.pop_front() {
                            state.queued_bytes =
                                state.queued_bytes.saturating_sub(ev.payload_bytes());
                            batch.push(ev);
                        }
                    }
                    let snapshot = self.queue.take_drop_log_snapshot(&mut state);
                    Some((batch, snapshot))
                } else if state.closed {
                    let snapshot = self.queue.take_drop_log_snapshot(&mut state);
                    Some((Vec::new(), snapshot))
                } else {
                    None
                }
            };
            if let Some((batch, drop_snapshot)) = ready {
                self.queue.emit_drop_warning(drop_snapshot);
                return batch;
            }
            notified.await;
        }
    }
}

impl Drop for SwarmEventReceiver {
    fn drop(&mut self) {
        self.queue.receiver_dropped.store(true, Ordering::Release);
        self.queue.close();
    }
}

impl Swarm {
    pub fn into_stream(self) -> Pin<Box<dyn Stream<Item = FromSwarm> + Send>> {
        self.into_stream_with_peer_count(Arc::new(AtomicUsize::new(0)))
    }

    /// Drive the swarm as a stream while keeping `connected_peers` updated with
    /// the live count of connected libp2p peers for lock-free caller checks.
    pub fn into_stream_with_peer_count(
        self,
        connected_peers: Arc<AtomicUsize>,
    ) -> Pin<Box<dyn Stream<Item = FromSwarm> + Send>> {
        let Swarm {
            mut swarm,
            mut from_client,
        } = self;
        let mut telemetry_no_peer_reporter = TelemetryNoPeerReporter::default();
        let stream = async_stream::stream! {
            loop {
                tokio::select! {
                    msg = from_client.recv() => {
                        let Some(msg) = msg else { break };
                        on_message(&mut swarm, msg, &mut telemetry_no_peer_reporter);
                    }
                    event = swarm.next() => {
                        let Some(event) = event else { break };
                        if matches!(
                            &event,
                            SwarmEvent::ConnectionEstablished { .. }
                                | SwarmEvent::ConnectionClosed { .. }
                                | SwarmEvent::Behaviour(BehaviourEvent::Discovery(
                                    discovery::Event::ConnectionEstablished { .. }
                                        | discovery::Event::ConnectionClosed { .. }
                                ))
                        ) {
                            connected_peers.store(swarm.connected_peers().count(), Ordering::Release);
                        }
                        if let Some(item) = filter_swarm_event(event) {
                            yield item;
                        }
                    }
                }
            }
        };
        Box::pin(stream)
    }

    /// Spawn a dedicated Tokio driver task that continuously polls the libp2p
    /// swarm and forwards filtered events through a non-blocking queue bounded
    /// by both event count (`max_events`) and aggregate payload bytes (`max_bytes`).
    ///
    /// Because enqueuing never awaits on the consumer, Python GIL/GC pauses or
    /// receive stalls cannot block libp2p pings, gossipsub heartbeats, Yamux
    /// keepalives, mDNS discovery, or `ToSwarm` commands.
    #[must_use]
    pub fn spawn_with_peer_count(
        self,
        connected_peers: Arc<AtomicUsize>,
        max_events: usize,
        max_bytes: usize,
    ) -> (SwarmEventReceiver, tokio::task::JoinHandle<()>) {
        let Self {
            mut swarm,
            mut from_client,
        } = self;
        let queue = SwarmEventQueue::new(max_events, max_bytes);
        let close_guard = QueueCloseGuard(Arc::clone(&queue));
        let handle = tokio::spawn(async move {
            let close_guard = close_guard;
            let driver_queue = &close_guard.0;
            let mut telemetry_no_peer_reporter = TelemetryNoPeerReporter::default();
            loop {
                tokio::select! {
                    msg = from_client.recv() => {
                        let Some(msg) = msg else { break };
                        on_message(&mut swarm, msg, &mut telemetry_no_peer_reporter);
                    }
                    event = swarm.next() => {
                        let Some(event) = event else { break };
                        if matches!(
                            &event,
                            SwarmEvent::ConnectionEstablished { .. }
                                | SwarmEvent::ConnectionClosed { .. }
                                | SwarmEvent::Behaviour(BehaviourEvent::Discovery(
                                    discovery::Event::ConnectionEstablished { .. }
                                        | discovery::Event::ConnectionClosed { .. }
                                ))
                        ) {
                            connected_peers.store(swarm.connected_peers().count(), Ordering::Release);
                        }
                        if let Some(item) = filter_swarm_event(event)
                            && !driver_queue.push(item)
                        {
                            break;
                        }
                    }
                }
            }
        });
        (SwarmEventReceiver { queue }, handle)
    }
}

fn on_message(
    swarm: &mut libp2p::Swarm<Behaviour>,
    message: ToSwarm,
    telemetry_no_peer_reporter: &mut TelemetryNoPeerReporter,
) {
    match message {
        ToSwarm::ListenAddresses { result_sender } => {
            // Query the running swarm: the requested port may have been zero.
            _ = result_sender.send(swarm.listeners().map(ToString::to_string).collect());
        }
        ToSwarm::Subscribe {
            topic,
            result_sender,
        } => {
            let topic_id = gossipsub::IdentTopic::new(topic.clone());
            let result = if topic == ELECTION_TOPIC {
                // Keep the default-protocol subscription during the migration
                // window so old and new binaries can still elect while nodes
                // are restarted one at a time. New peers also use the isolated
                // protocol, whose independent handler queue preserves liveness.
                let isolated = swarm
                    .behaviour_mut()
                    .election_gossipsub
                    .subscribe(&topic_id);
                let legacy = swarm.behaviour_mut().gossipsub.subscribe(&topic_id);
                // Registration succeeds if EITHER protocol subscribes; only a
                // double failure is a real error. `isolated.and_then(..)` would
                // abort election registration whenever the isolated subscribe
                // failed even though the legacy subscription worked, defeating
                // the rolling-upgrade guarantee this dual subscription exists
                // for.
                match (isolated, legacy) {
                    (Ok(isolated_subscribed), Ok(legacy_subscribed)) => {
                        Ok(isolated_subscribed || legacy_subscribed)
                    }
                    (Ok(isolated_subscribed), Err(_)) => Ok(isolated_subscribed),
                    (Err(_), Ok(legacy_subscribed)) => Ok(legacy_subscribed),
                    (Err(isolated_err), Err(_)) => Err(isolated_err),
                }
            } else if topic == TELEMETRY_TOPIC {
                swarm
                    .behaviour_mut()
                    .telemetry_gossipsub
                    .subscribe(&topic_id)
            } else {
                swarm.behaviour_mut().gossipsub.subscribe(&topic_id)
            };
            _ = result_sender.send(result);
        }
        ToSwarm::Unsubscribe {
            topic,
            result_sender,
        } => {
            let topic_id = gossipsub::IdentTopic::new(topic.clone());
            let result = if topic == ELECTION_TOPIC {
                let isolated = swarm
                    .behaviour_mut()
                    .election_gossipsub
                    .unsubscribe(&topic_id);
                let legacy = swarm.behaviour_mut().gossipsub.unsubscribe(&topic_id);
                isolated || legacy
            } else if topic == TELEMETRY_TOPIC {
                swarm
                    .behaviour_mut()
                    .telemetry_gossipsub
                    .unsubscribe(&topic_id)
            } else {
                swarm.behaviour_mut().gossipsub.unsubscribe(&topic_id)
            };
            _ = result_sender.send(result);
        }
        ToSwarm::Publish {
            topic,
            data,
            result_sender,
        } => {
            let topic_id = gossipsub::IdentTopic::new(topic.clone());
            let result = if topic == ELECTION_TOPIC {
                let isolated = swarm
                    .behaviour_mut()
                    .election_gossipsub
                    .publish(topic_id.clone(), data.clone());
                let legacy = swarm.behaviour_mut().gossipsub.publish(topic_id, data);
                combine_election_publish_results(isolated, legacy)
            } else if topic == TELEMETRY_TOPIC {
                let topic_hash = topic_id.hash();
                let result = swarm
                    .behaviour_mut()
                    .telemetry_gossipsub
                    .publish(topic_id, data);
                let connected_peers = swarm.connected_peers().count();
                let connected_no_peer_failure = connected_peers > 0
                    && matches!(
                        &result,
                        Err(gossipsub::PublishError::NoPeersSubscribedToTopic)
                    );
                if let Some(report) =
                    telemetry_no_peer_reporter.observe(connected_no_peer_failure, Instant::now())
                {
                    let snapshot = telemetry_subscriber_snapshot(
                        &swarm.behaviour().telemetry_gossipsub,
                        &topic_hash,
                    );
                    // PyO3 logging suppresses raw gossipsub behaviour dumps.
                    // Keep this separate target at warning level, with counts
                    // only: operators need evidence without payloads/peer IDs.
                    log::warn!(
                        "Telemetry publication repeatedly had no subscribed peers: \
                         elapsed_seconds={}, consecutive_failures={}, connected_peers={}, \
                         telemetry_known_peers={}, telemetry_protocol_peers={:?}, \
                         topic_subscribers={}, mesh_peers={}, \
                         locally_subscribed={}; inspect the telemetry protocol/subscriptions",
                        report.elapsed.as_secs(),
                        report.failures,
                        connected_peers,
                        snapshot.known_peers,
                        snapshot.protocol_peers,
                        snapshot.topic_subscribers,
                        snapshot.mesh_peers,
                        snapshot.locally_subscribed,
                    );
                }
                result
            } else {
                swarm.behaviour_mut().gossipsub.publish(topic_id, data)
            };
            _ = result_sender.send(result);
        }
    }
}

fn combine_election_publish_results(
    isolated: Result<gossipsub::MessageId, gossipsub::PublishError>,
    legacy: Result<gossipsub::MessageId, gossipsub::PublishError>,
) -> Result<gossipsub::MessageId, gossipsub::PublishError> {
    match (isolated, legacy) {
        (Ok(message_id), _) | (_, Ok(message_id)) => Ok(message_id),
        (Err(isolated_error), Err(legacy_error)) => {
            if matches!(
                isolated_error,
                gossipsub::PublishError::NoPeersSubscribedToTopic
            ) {
                Err(legacy_error)
            } else {
                Err(isolated_error)
            }
        }
    }
}

fn filter_swarm_event(event: SwarmEvent<BehaviourEvent>) -> Option<FromSwarm> {
    match event {
        SwarmEvent::Behaviour(
            BehaviourEvent::Gossipsub(gossipsub::Event::Message {
                message:
                    gossipsub::Message {
                        source: Some(peer_id),
                        topic,
                        data,
                        ..
                    },
                ..
            })
            | BehaviourEvent::ElectionGossipsub(gossipsub::Event::Message {
                message:
                    gossipsub::Message {
                        source: Some(peer_id),
                        topic,
                        data,
                        ..
                    },
                ..
            })
            | BehaviourEvent::TelemetryGossipsub(gossipsub::Event::Message {
                message:
                    gossipsub::Message {
                        source: Some(peer_id),
                        topic,
                        data,
                        ..
                    },
                ..
            }),
        ) => Some(FromSwarm::Message {
            from: peer_id,
            topic: topic.into_string(),
            data,
        }),
        SwarmEvent::Behaviour(BehaviourEvent::Discovery(
            discovery::Event::ConnectionEstablished {
                peer_id,
                remote_ip,
                remote_tcp_port,
                ..
            },
        )) => Some(FromSwarm::Discovered {
            peer_id,
            remote_ip: remote_ip.to_string(),
            remote_tcp_port,
        }),
        SwarmEvent::Behaviour(BehaviourEvent::Discovery(discovery::Event::ConnectionClosed {
            peer_id,
            ..
        })) => Some(FromSwarm::Expired { peer_id }),
        _ => None,
    }
}

/// Create and configure a swarm.
///
/// - `listen_port`: TCP port to listen on. `0` lets the OS assign one.
/// - `bootstrap_peers`: multiaddrs to dial for environments without mDNS.
pub fn create_swarm(
    keypair: identity::Keypair,
    from_client: mpsc::Receiver<ToSwarm>,
    bootstrap_peers: Vec<String>,
    listen_port: u16,
) -> alias::AnyResult<Swarm> {
    let parsed_bootstrap_peers: Vec<libp2p::Multiaddr> = bootstrap_peers
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse().ok())
        .collect();

    let mut swarm = SwarmBuilder::with_existing_identity(keypair)
        .with_tokio()
        .with_other_transport(tcp_transport)?
        .with_behaviour(|keypair| Behaviour::new(keypair, parsed_bootstrap_peers))?
        .build();

    swarm
        .listen_on(format!("/ip4/0.0.0.0/tcp/{listen_port}").parse()?)
        .map_err(|error| listen_failure(listen_port, &error))?;
    Ok(Swarm { swarm, from_client })
}

/// How every [`listen_failure`] message begins. The Python side recognises
/// a refused listener by it, so the two change together.
const LISTEN_FAILURE_PREFIX: &str = "could not listen for peers on ";

/// Say which port the swarm could not listen on, and why.
///
/// libp2p reports a port it could not take as `TransportError::Other`,
/// which prints as nothing at all: the reason is the error's source. Passed
/// on as it was, a node that found its peer port in use ended with an error
/// that had no message. The reasons along the source chain are joined here,
/// and the port is named.
fn listen_failure(listen_port: u16, error: &(dyn std::error::Error + 'static)) -> alias::AnyError {
    let mut reasons: Vec<String> = Vec::new();
    let mut link = Some(error);
    while let Some(current) = link {
        let said = current.to_string();
        // A wrapper commonly repeats its source's words; say them once.
        if !said.is_empty() && reasons.last() != Some(&said) {
            reasons.push(said);
        }
        link = current.source();
    }
    let port = if listen_port == 0 {
        "a TCP port of the system's choosing".to_owned()
    } else {
        format!("TCP port {listen_port}")
    };
    let reason = if reasons.is_empty() {
        "the network layer gave no reason".to_owned()
    } else {
        reasons.join(": ")
    };
    format!("{LISTEN_FAILURE_PREFIX}{port}: {reason}").into()
}

mod transport {
    use crate::alias;
    use crate::data_plane_trust::DataPlaneTrust;
    use crate::swarm::{NETWORK_VERSION, OVERRIDE_VERSION_ENV_VAR};
    use futures_lite::{AsyncRead, AsyncWrite};
    use keccak_const::Sha3_256;
    use libp2p::core::muxing;
    use libp2p::core::transport::Boxed;
    use libp2p::pnet::{PnetError, PnetOutput};
    use libp2p::{PeerId, Transport, identity, noise, pnet, yamux};
    use std::{env, sync::LazyLock};

    /// Key used for networking's private network; parametrized on the [`NETWORK_VERSION`].
    /// See [`pnet_upgrade`] for more.
    static PNET_PRESHARED_KEY: LazyLock<[u8; 32]> = LazyLock::new(|| {
        // Seed for the libp2p private-network pre-shared key. Changing this is a
        // wire-compatibility break (nodes with a different seed cannot form a
        // cluster), so it lands only as a coordinated whole-fleet upgrade (#324).
        //
        // NETWORK_VERSION ALWAYS contributes to the key; a configured
        // namespace layers cluster isolation on top rather than replacing
        // it. The previous either/or derivation silently disabled the wire
        // version gate on every deployment that sets a namespace — which
        // the installed service template does by default — so a version
        // bump changed nothing exactly where the loud-connect-failure
        // guarantee was needed (#659 review, P1).
        // The NUL delimiter keeps (version, namespace) pairs injective in
        // the hashed byte stream: without it ("v0.0.21", "x") and
        // ("v0.0.2", "1x") hash identically (#659 review). NUL cannot
        // appear in either field (a version literal here; env vars are
        // NUL-free on POSIX). The delimiter lives INSIDE the namespace arm
        // so unset and set-to-empty stay distinct streams, matching the
        // Python token mirror exactly: a pair of nodes disagreeing there
        // would share a pnet key while splitting Zenoh namespaces (the #312
        // silent-DATA-drop shape; second review round).
        preshared_key_for(env::var(OVERRIDE_VERSION_ENV_VAR).ok().as_deref())
    });

    /// The pre-shared key for an optional namespace (the derivation behind
    /// [`PNET_PRESHARED_KEY`], factored out so tests can derive the keys of
    /// distinct clusters inside one process).
    pub(crate) fn preshared_key_for(namespace: Option<&str>) -> [u8; 32] {
        let builder = Sha3_256::new()
            .update(b"skulk_discovery_network")
            .update(NETWORK_VERSION);

        if let Some(namespace) = namespace {
            builder.update(b"\0").update(namespace.as_bytes())
        } else {
            builder
        }
        .finalize()
    }

    /// Derive this process's Zenoh data-plane trust from the cluster key.
    ///
    /// The data plane must be gated by the same secret as this control plane,
    /// so its discovery scope and mutual-TLS authority derive one-way from
    /// [`PNET_PRESHARED_KEY`] (see `data_plane_trust.rs`). The key itself never
    /// leaves this module.
    pub(crate) fn data_plane_trust() -> alias::AnyResult<DataPlaneTrust> {
        DataPlaneTrust::derive(&PNET_PRESHARED_KEY)
    }

    /// Make the Swarm run on a private network, as to not clash with public libp2p nodes and
    /// also different-versioned instances of this same network.
    /// This is implemented as an additional "upgrade" ontop of existing [`libp2p::Transport`] layers.
    async fn pnet_upgrade<TSocket>(
        socket: TSocket,
        _: impl Sized,
    ) -> Result<PnetOutput<TSocket>, PnetError>
    where
        TSocket: AsyncRead + AsyncWrite + Send + Unpin + 'static,
    {
        use pnet::{PnetConfig, PreSharedKey};
        PnetConfig::new(PreSharedKey::new(*PNET_PRESHARED_KEY))
            .handshake(socket)
            .await
    }

    /// TCP/IP transport layer configuration.
    pub fn tcp_transport(
        keypair: &identity::Keypair,
    ) -> alias::AnyResult<Boxed<(PeerId, muxing::StreamMuxerBox)>> {
        use libp2p::{
            core::upgrade::Version,
            tcp::{Config, tokio},
        };

        // `TCP_NODELAY` enabled => avoid latency
        let tcp_config = Config::default().nodelay(true);

        // V1 + lazy flushing => 0-RTT negotiation
        let upgrade_version = Version::V1Lazy;

        // Noise is faster than TLS + we don't care much for security
        let noise_config = noise::Config::new(keypair)?;

        // Use default Yamux config for multiplexing
        let yamux_config = yamux::Config::default();

        // Create new Tokio-driven TCP/IP transport layer
        let base_transport = tokio::Transport::new(tcp_config)
            .and_then(pnet_upgrade)
            .upgrade(upgrade_version)
            .authenticate(noise_config)
            .multiplex(yamux_config);

        // Return boxed transport (to flatten complex type)
        Ok(base_transport.boxed())
    }
}

mod behaviour {
    use crate::{
        alias, discovery,
        swarm::{ELECTION_PROTOCOL_PREFIX, TELEMETRY_PROTOCOL_PREFIX},
    };
    use libp2p::swarm::NetworkBehaviour;
    use libp2p::{gossipsub, identity};

    /// Behavior of the Swarm which composes all desired behaviors:
    /// Right now its just [`discovery::Behaviour`] and [`gossipsub::Behaviour`].
    #[derive(NetworkBehaviour)]
    pub struct Behaviour {
        pub discovery: discovery::Behaviour,
        pub gossipsub: gossipsub::Behaviour,
        pub election_gossipsub: gossipsub::Behaviour,
        pub telemetry_gossipsub: gossipsub::Behaviour,
    }

    impl Behaviour {
        pub fn new(
            keypair: &identity::Keypair,
            bootstrap_peers: Vec<libp2p::Multiaddr>,
        ) -> alias::AnyResult<Self> {
            Ok(Self {
                discovery: discovery::Behaviour::new(keypair, bootstrap_peers)?,
                gossipsub: gossipsub_behaviour(keypair, None),
                // Election traffic negotiates a separate protocol and therefore
                // owns a distinct connection-handler queue. Bulk control or
                // telemetry fan-out can no longer consume its liveness capacity.
                election_gossipsub: gossipsub_behaviour(keypair, Some(ELECTION_PROTOCOL_PREFIX)),
                // Telemetry is lossy and independently capacity-bounded. Giving
                // it a distinct negotiated protocol prevents its handler queues
                // from consuming command, event, or event-log repair capacity.
                telemetry_gossipsub: gossipsub_behaviour(keypair, Some(TELEMETRY_PROTOCOL_PREFIX)),
            })
        }
    }

    fn gossipsub_behaviour(
        keypair: &identity::Keypair,
        protocol_prefix: Option<&'static str>,
    ) -> gossipsub::Behaviour {
        use gossipsub::{ConfigBuilder, MessageAuthenticity, ValidationMode};

        let mut config = ConfigBuilder::default();
        config
            .max_transmit_size(8 * 1024 * 1024)
            .validation_mode(ValidationMode::Strict);
        if let Some(prefix) = protocol_prefix {
            config.protocol_id_prefix(prefix);
        }

        // build a gossipsub network behaviour
        //  => signed message authenticity + strict validation mode means the message-ID is
        //     automatically provided by gossipsub w/out needing to provide custom message-ID function
        gossipsub::Behaviour::new(
            MessageAuthenticity::Signed(keypair.clone()),
            config
                .build()
                .expect("the configuration should always be valid"),
        )
        .expect("creating gossipsub behavior should always work")
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ELECTION_TOPIC, FromSwarm, LISTEN_FAILURE_PREFIX, SwarmEventQueue, SwarmEventReceiver,
        TELEMETRY_TOPIC, TelemetryNoPeerReporter, TelemetrySubscriberSnapshot, ToSwarm,
        behaviour::Behaviour, create_swarm, listen_failure, telemetry_subscriber_snapshot,
    };
    use libp2p::{gossipsub, identity};
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};
    use tokio::sync::{mpsc, oneshot};

    #[tokio::test]
    async fn a_held_port_is_named_with_the_systems_reason() {
        // Another program on the port: a plain listener on every interface.
        let holder = std::net::TcpListener::bind("0.0.0.0:0").expect("a free port");
        let port = holder.local_addr().expect("a bound listener").port();
        let (_to_swarm, from_client) = tokio::sync::mpsc::channel(1);
        let Err(error) = create_swarm(
            identity::Keypair::generate_ed25519(),
            from_client,
            Vec::new(),
            port,
        ) else {
            panic!("the swarm listened on a port another listener holds");
        };
        let message = error.to_string();
        let named = format!("{LISTEN_FAILURE_PREFIX}TCP port {port}: ");
        let reason = message
            .strip_prefix(named.as_str())
            .expect("the port is named first");
        // The operating system's own error, in whatever words it uses. Which
        // error is the platform's business: Windows refuses libp2p's bind
        // with 10013 where it refuses a plain bind with 10048.
        assert!(reason.contains("(os error "), "{message}");
        drop(holder);
    }

    #[test]
    fn a_failure_that_says_nothing_still_names_the_port() {
        #[derive(Debug)]
        struct Silent;
        impl std::fmt::Display for Silent {
            fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                Ok(())
            }
        }
        impl std::error::Error for Silent {}

        assert_eq!(
            listen_failure(52416, &Silent).to_string(),
            "could not listen for peers on TCP port 52416: the network layer gave no reason"
        );
        assert_eq!(
            listen_failure(0, &Silent).to_string(),
            "could not listen for peers on a TCP port of the system's choosing: \
             the network layer gave no reason"
        );
    }

    #[test]
    fn connected_no_peer_warning_waits_for_startup_grace() {
        let mut reporter = TelemetryNoPeerReporter::default();
        let start = Instant::now();
        assert!(reporter.observe(true, start).is_none());
        assert!(
            reporter
                .observe(true, start + Duration::from_secs(29))
                .is_none()
        );
        let report = reporter
            .observe(true, start + Duration::from_secs(30))
            .expect("persistent connected failure is diagnostic");
        assert_eq!(report.elapsed, Duration::from_secs(30));
        assert_eq!(report.failures, 3);
    }

    #[test]
    fn sustained_no_peer_warnings_are_rate_limited() {
        let mut reporter = TelemetryNoPeerReporter::default();
        let start = Instant::now();
        assert!(reporter.observe(true, start).is_none());
        assert!(
            reporter
                .observe(true, start + Duration::from_secs(30))
                .is_some()
        );
        for seconds in [31, 60, 89] {
            assert!(
                reporter
                    .observe(true, start + Duration::from_secs(seconds))
                    .is_none()
            );
        }
        assert!(
            reporter
                .observe(true, start + Duration::from_secs(90))
                .is_some()
        );
    }

    #[test]
    fn success_or_loss_of_connections_resets_the_warning_interval() {
        let mut reporter = TelemetryNoPeerReporter::default();
        let start = Instant::now();
        assert!(reporter.observe(true, start).is_none());
        assert!(
            reporter
                .observe(true, start + Duration::from_secs(30))
                .is_some()
        );
        assert!(
            reporter
                .observe(false, start + Duration::from_secs(31))
                .is_none()
        );
        assert!(
            reporter
                .observe(true, start + Duration::from_secs(120))
                .is_none()
        );
        let report = reporter
            .observe(true, start + Duration::from_secs(150))
            .expect("new failure interval must earn its own grace");
        assert_eq!(report.elapsed, Duration::from_secs(30));
        assert_eq!(report.failures, 2);
    }

    #[test]
    fn standalone_node_does_not_accumulate_a_remote_subscriber_warning() {
        let mut reporter = TelemetryNoPeerReporter::default();
        let start = Instant::now();
        for seconds in [0, 30, 90, 180] {
            assert!(
                reporter
                    .observe(false, start + Duration::from_secs(seconds))
                    .is_none()
            );
        }
        assert!(reporter.first_failure_at.is_none());
        assert_eq!(reporter.consecutive_failures, 0);
    }

    #[test]
    fn subscriber_snapshot_uses_the_actual_isolated_topic_state() {
        let keypair = identity::Keypair::generate_ed25519();
        let mut behaviour = Behaviour::new(&keypair, Vec::new()).expect("valid behaviour");
        let topic = gossipsub::IdentTopic::new(TELEMETRY_TOPIC);
        let hash = topic.hash();
        let expected = TelemetrySubscriberSnapshot {
            known_peers: 0,
            protocol_peers: Default::default(),
            topic_subscribers: 0,
            mesh_peers: 0,
            locally_subscribed: false,
        };
        assert_eq!(
            telemetry_subscriber_snapshot(&behaviour.telemetry_gossipsub, &hash),
            expected
        );
        behaviour
            .gossipsub
            .subscribe(&topic)
            .expect("separate control behaviour");
        assert_eq!(
            telemetry_subscriber_snapshot(&behaviour.telemetry_gossipsub, &hash),
            expected
        );
        behaviour
            .telemetry_gossipsub
            .subscribe(&topic)
            .expect("isolated telemetry subscription");
        assert_eq!(
            telemetry_subscriber_snapshot(&behaviour.telemetry_gossipsub, &hash),
            TelemetrySubscriberSnapshot {
                locally_subscribed: true,
                ..expected
            }
        );
    }

    #[test]
    fn election_topic_can_subscribe_on_both_gossipsub_behaviours() {
        let keypair = identity::Keypair::generate_ed25519();
        let mut behaviour = Behaviour::new(&keypair, Vec::new()).expect("valid behaviour");
        let election_topic = gossipsub::IdentTopic::new(ELECTION_TOPIC);

        assert!(
            behaviour
                .election_gossipsub
                .subscribe(&election_topic)
                .expect("valid subscription")
        );
        assert!(
            behaviour
                .gossipsub
                .subscribe(&election_topic)
                .expect("valid legacy subscription")
        );
        assert!(
            behaviour
                .election_gossipsub
                .topics()
                .any(|topic| topic == &election_topic.hash())
        );
        assert!(
            behaviour
                .gossipsub
                .topics()
                .any(|topic| topic == &election_topic.hash())
        );
    }

    #[test]
    fn ordinary_topics_remain_on_the_shared_gossipsub_behaviour() {
        let keypair = identity::Keypair::generate_ed25519();
        let mut behaviour = Behaviour::new(&keypair, Vec::new()).expect("valid behaviour");
        let control_topic = gossipsub::IdentTopic::new("global_events");

        assert!(
            behaviour
                .gossipsub
                .subscribe(&control_topic)
                .expect("valid subscription")
        );
        assert!(
            behaviour
                .gossipsub
                .topics()
                .any(|topic| topic == &control_topic.hash())
        );
        assert!(
            !behaviour
                .election_gossipsub
                .topics()
                .any(|topic| topic == &control_topic.hash())
        );
        assert!(
            !behaviour
                .telemetry_gossipsub
                .topics()
                .any(|topic| topic == &control_topic.hash())
        );
    }

    #[test]
    fn telemetry_topic_uses_only_the_isolated_gossipsub_behaviour() {
        let keypair = identity::Keypair::generate_ed25519();
        let mut behaviour = Behaviour::new(&keypair, Vec::new()).expect("valid behaviour");
        let telemetry_topic = gossipsub::IdentTopic::new(TELEMETRY_TOPIC);

        assert!(
            behaviour
                .telemetry_gossipsub
                .subscribe(&telemetry_topic)
                .expect("valid telemetry subscription")
        );
        assert!(
            behaviour
                .telemetry_gossipsub
                .topics()
                .any(|topic| topic == &telemetry_topic.hash())
        );
        assert!(
            !behaviour
                .gossipsub
                .topics()
                .any(|topic| topic == &telemetry_topic.hash())
        );
        assert!(
            !behaviour
                .election_gossipsub
                .topics()
                .any(|topic| topic == &telemetry_topic.hash())
        );
    }

    #[test]
    fn event_queue_enforces_byte_budget_and_sheds_telemetry_first() {
        let queue = SwarmEventQueue::new(4, 100);
        let peer = identity::Keypair::generate_ed25519().public().to_peer_id();

        assert!(queue.push(FromSwarm::Discovered {
            peer_id: peer,
            remote_ip: "127.0.0.1".to_string(),
            remote_tcp_port: 1234,
        }));
        assert!(queue.push(FromSwarm::Message {
            from: peer,
            topic: TELEMETRY_TOPIC.to_string(),
            data: vec![1u8; 60],
        }));
        // A 50-byte control message exceeds the 100-byte budget alongside the
        // 60-byte telemetry frame, so the telemetry frame is shed while the
        // Discovered event and new control message are preserved.
        assert!(queue.push(FromSwarm::Message {
            from: peer,
            topic: "global_events".to_string(),
            data: vec![2u8; 50],
        }));
        // Another 60-byte telemetry message does not fit alongside the 50-byte
        // control message and must be dropped instead of displacing control.
        assert!(queue.push(FromSwarm::Message {
            from: peer,
            topic: TELEMETRY_TOPIC.to_string(),
            data: vec![3u8; 60],
        }));

        let mut rx = SwarmEventReceiver {
            queue: Arc::clone(&queue),
        };
        let drained = rx.try_recv_many(10);
        assert_eq!(drained.len(), 2);
        assert!(matches!(drained[0], FromSwarm::Discovered { .. }));
        assert!(
            matches!(&drained[1], FromSwarm::Message { topic, data, .. } if topic == "global_events" && data.len() == 50)
        );
    }

    #[test]
    fn event_queue_protects_election_messages_from_ordinary_control_eviction() {
        let queue = SwarmEventQueue::new(3, 200);
        let peer = identity::Keypair::generate_ed25519().public().to_peer_id();

        assert!(queue.push(FromSwarm::Message {
            from: peer,
            topic: ELECTION_TOPIC.to_string(),
            data: vec![7_u8; 40],
        }));
        assert!(queue.push(FromSwarm::Message {
            from: peer,
            topic: "global_events".to_string(),
            data: vec![1_u8; 40],
        }));
        assert!(queue.push(FromSwarm::Message {
            from: peer,
            topic: "global_events".to_string(),
            data: vec![2_u8; 40],
        }));
        // Flood with ordinary control frames: older ordinary control frames
        // may be shed, but the queued election vote must survive intact.
        for i in 0..5_u8 {
            assert!(queue.push(FromSwarm::Message {
                from: peer,
                topic: "commands".to_string(),
                data: vec![i; 40],
            }));
        }

        let mut rx = SwarmEventReceiver {
            queue: Arc::clone(&queue),
        };
        let drained = rx.try_recv_many(10);
        assert!(
            drained
                .iter()
                .any(|ev| matches!(ev, FromSwarm::Message { topic, .. } if topic == ELECTION_TOPIC))
        );
    }

    #[tokio::test]
    async fn driver_handles_commands_when_receive_queue_is_saturated() {
        let key_a = identity::Keypair::generate_ed25519();
        let (to_a, from_client_a) = mpsc::channel(32);
        let connected_a = Arc::new(AtomicUsize::new(0));
        let (rx_a, handle_a) = create_swarm(key_a, from_client_a, Vec::new(), 0)
            .expect("swarm a")
            .spawn_with_peer_count(Arc::clone(&connected_a), 2, 128);

        // Pre-saturate the consumer queue directly without ever calling recv().
        let peer = identity::Keypair::generate_ed25519().public().to_peer_id();
        for _ in 0..8 {
            assert!(rx_a.queue.push(FromSwarm::Message {
                from: peer,
                topic: TELEMETRY_TOPIC.to_string(),
                data: vec![0u8; 64],
            }));
        }

        // Commands sent to the swarm must still complete promptly even while
        // the inbound queue is completely full and unread.
        let (addr_tx, addr_rx) = oneshot::channel();
        to_a.send(ToSwarm::ListenAddresses {
            result_sender: addr_tx,
        })
        .await
        .expect("send listen_addresses");
        let _addrs = tokio::time::timeout(Duration::from_secs(2), addr_rx)
            .await
            .expect("listen_addresses should not stall on saturated receive queue")
            .expect("listen_addresses oneshot");

        let (sub_tx, sub_rx) = oneshot::channel();
        to_a.send(ToSwarm::Subscribe {
            topic: "global_events".to_string(),
            result_sender: sub_tx,
        })
        .await
        .expect("send subscribe");
        let sub_res = tokio::time::timeout(Duration::from_secs(2), sub_rx)
            .await
            .expect("subscribe should not stall on saturated receive queue")
            .expect("subscribe oneshot")
            .expect("subscribe ok");
        assert!(sub_res);

        drop(to_a);
        drop(rx_a);
        let _ = tokio::time::timeout(Duration::from_secs(2), handle_a).await;
    }

    #[tokio::test]
    async fn aborting_driver_closes_queue_and_wakes_pending_recv() {
        let key = identity::Keypair::generate_ed25519();
        let (_to_swarm, from_client) = mpsc::channel(8);
        let connected = Arc::new(AtomicUsize::new(0));
        let (mut rx, handle) = create_swarm(key, from_client, Vec::new(), 0)
            .expect("swarm")
            .spawn_with_peer_count(connected, 8, 1024);

        let waiter = tokio::spawn(async move { rx.recv().await });
        tokio::task::yield_now().await;
        handle.abort();

        let outcome = tokio::time::timeout(Duration::from_secs(2), waiter)
            .await
            .expect("pending recv should wake promptly when driver is aborted")
            .expect("waiter task ok");
        assert!(outcome.is_none());
    }
}
