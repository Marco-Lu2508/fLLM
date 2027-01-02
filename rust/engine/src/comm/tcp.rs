//! Multi-node rendezvous and the socket transport.
//!
//! `TcpStore` is a tiny key-value server (rank 0's node runs it on `--master-addr:--master-port`): ranks publish small values (their
//! listening address, an `ncclUniqueId`) and read the values of the others, blocking until they exist. `SocketFabric` connects all
//! ranks in a full mesh of TCP connections and carries the control traffic and the host collectives between nodes.
use super::fabric::{default_timeout, Fabric, Inbox};
use super::CommResult;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const OP_SET: u8 = 1;
const OP_GET: u8 = 2;
const OP_DEL: u8 = 3;

/// The mesh handshake: 8 bytes of rank, then a 24-byte tail (a magic word,
/// the attempt's epoch and number, the group protocol). The magic marks the
/// connection as a member's hello; the attempt ties it to this start, so a
/// rank of a dead attempt (or a stranger) cannot join the mesh being built.
/// Both sides answer: the connector writes its hello and then waits at most
/// `HELLO_WAIT` for the acceptor's tail, the acceptor writes its own after
/// reading the connector's. A wrong magic or attempt on an accepted socket
/// closes only that connection (the accept goes on) — every socket this
/// process opens gets visitors: port scans, monitoring checks, load
/// balancers; one of them must never end the cluster. Only an answered
/// hello (right magic, right attempt) with another protocol is permanent:
/// a real member of this attempt running a different build.
///
/// What an older build (no tail at all) does, byte for byte: its `adopt()`
/// reader reads a 12-byte head per frame (channel u32 + length u64) and
/// then that many payload bytes. Our tail's first 8 bytes become the first
/// 8 bytes of that head — channel = our magic, and the length's low 4 bytes
/// are our epoch — so its reader blocks in `read_exact_vec` waiting for a
/// payload that never arrives. Nothing is answered and nothing is closed;
/// the dialler sees the silence and retries (see `hello_retry`), and only
/// the start exchange with such a peer names the build difference.
const HELLO_MAGIC: u32 = 0x464c_4c4d; // "FLLM"
const HELLO_WAIT: Duration = Duration::from_secs(5);
/// The tail after the 8 rank bytes.
const HELLO_TAIL_LEN: usize = 24;

fn hello_tail(attempt: AttemptId) -> [u8; HELLO_TAIL_LEN] {
    let mut out = [0u8; HELLO_TAIL_LEN];
    out[0..4].copy_from_slice(&HELLO_MAGIC.to_le_bytes());
    out[4..12].copy_from_slice(&attempt.epoch.to_le_bytes());
    out[12..20].copy_from_slice(&attempt.number.to_le_bytes());
    out[20..24].copy_from_slice(&crate::parallel::ctx::PROTOCOL.to_le_bytes());
    out
}

/// What an accepted socket (or a dialled one) answered in its hello tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HelloReply {
    /// Right magic, right attempt: carries the peer's group protocol.
    Member(u32),
    /// Right magic, another attempt: the peer belongs to another start, so
    /// it is not waited for here (the published attempt moves the wait on).
    OtherAttempt,
    /// No usable tail: silence past the hello wait, a closed connection or
    /// a wrong magic. A stranger, a member killed mid-handshake, or an
    /// older build; the caller decides by who it expected.
    NoAnswer,
}

/// Read the hello tail from `stream`, bounded by [`HELLO_WAIT`]: a member
/// tail for this attempt, another attempt's tail, or no answer.
fn read_hello_tail(stream: &mut TcpStream, mine: AttemptId) -> HelloReply {
    let _ = stream.set_read_timeout(Some(HELLO_WAIT));
    let mut tail = [0u8; HELLO_TAIL_LEN];
    let got = stream.read_exact(&mut tail).is_ok();
    let _ = stream.set_read_timeout(None);
    if !got || u32::from_le_bytes(tail[0..4].try_into().unwrap()) != HELLO_MAGIC {
        return HelloReply::NoAnswer;
    }
    let theirs = AttemptId {
        epoch: u64::from_le_bytes(tail[4..12].try_into().unwrap()),
        number: u64::from_le_bytes(tail[12..20].try_into().unwrap()),
    };
    if theirs != mine {
        return HelloReply::OtherAttempt;
    }
    HelloReply::Member(u32::from_le_bytes(tail[20..24].try_into().unwrap()))
}

/// One refused incoming connection, logged at most once a second (a scan
/// must neither silence the log nor flood it).
struct HelloLog {
    last: Mutex<Instant>,
}

impl HelloLog {
    fn new() -> Self {
        Self { last: Mutex::new(Instant::now() - Duration::from_secs(2)) }
    }

    fn note(&self, what: &str) {
        let mut last = self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if last.elapsed() >= Duration::from_secs(1) {
            *last = Instant::now();
            eprintln!("[fllm-rs] mesh listener: closed one incoming connection ({what}); the rendezvous goes on");
        }
    }
}

/// How a group start ended, by construction (never by searching an error text):
/// the mesh never completed (a peer is missing, on another attempt, or its
/// published address is stale), the mesh completed and the group then died,
/// or the start is refused for good (a different model file, layout or build,
/// skewed clocks) and no retry can fix it. The supervisors count and follow
/// by this class: only a completed group that died spends the restart budget.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartOutcome {
    /// No complete group rendezvoused: follow the leader's current attempt.
    NeverJoined(String),
    /// The group joined and then ended badly (a rank died or failed).
    JoinedThenDied(String),
    /// A retry cannot fix this start; it ends at once with the named cause.
    Permanent(String),
}

impl StartOutcome {
    pub fn message(&self) -> &str {
        match self {
            StartOutcome::NeverJoined(m) | StartOutcome::JoinedThenDied(m) | StartOutcome::Permanent(m) => m,
        }
    }
}

/// One group-start attempt's identity: an epoch (drawn once per leader process
/// and persisted in the rendezvous store, so a restarted leader never repeats
/// a predecessor's numbers either) and a counter that only grows for the life
/// of the leader process. The store holds the current one plus a `closed`
/// mark: closing an attempt before its successor is published tells every
/// rank still waiting in it that its attempt is over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttemptId {
    pub epoch: u64,
    pub number: u64,
}

impl AttemptId {
    /// The published value: epoch, number and the closed flag, each 8 bytes.
    pub fn encode(self, closed: bool) -> [u8; 24] {
        let mut out = [0u8; 24];
        out[0..8].copy_from_slice(&self.epoch.to_le_bytes());
        out[8..16].copy_from_slice(&self.number.to_le_bytes());
        out[16..24].copy_from_slice(&(closed as u64).to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<(AttemptId, bool)> {
        (bytes.len() == 24)
            .then(|| {
                let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
                (AttemptId { epoch: word(0), number: word(8) }, word(16) != 0)
            })
    }

    /// The fabric group name of this attempt (`control` for the first,
    /// `control-<epoch>-<number>` afterwards, so two attempts of two leader
    /// processes can never share a name).
    pub fn group(&self, base: &str) -> String {
        if self.number == 0 {
            base.to_owned()
        } else {
            format!("{base}-{:x}-{number}", self.epoch, number = self.number)
        }
    }
}

fn io_error(context: &str, error: std::io::Error) -> String {
    format!("{context}: {error}")
}

fn read_exact_vec(stream: &mut TcpStream, len: usize) -> std::io::Result<Vec<u8>> {
    // never trust a length field with an allocation: grow while reading
    let mut out = Vec::new();
    let mut limited = stream.take(len as u64);
    limited.read_to_end(&mut out)?;
    if out.len() != len {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    Ok(out)
}

#[derive(Default)]
struct StoreState {
    values: HashMap<String, Vec<u8>>,
}

struct StoreShared {
    state: Mutex<StoreState>,
    changed: Condvar,
    stop: AtomicBool,
}

/// The server half. Dropping it stops accepting connections.
pub struct TcpStore {
    addr: SocketAddr,
    shared: Arc<StoreShared>,
}

impl TcpStore {
    /// Listen on `bind` (`"0.0.0.0:29500"`, port 0 picks a free one).
    pub fn serve(bind: &str) -> CommResult<Self> {
        let listener = TcpListener::bind(bind).map_err(|e| io_error(&format!("cannot listen on {bind}"), e))?;
        let addr = listener.local_addr().map_err(|e| io_error("local address", e))?;
        let shared = Arc::new(StoreShared { state: Mutex::new(StoreState::default()), changed: Condvar::new(), stop: AtomicBool::new(false) });
        let accept_shared = shared.clone();
        std::thread::Builder::new()
            .name("fllm-store".into())
            .spawn(move || {
                for stream in listener.incoming() {
                    if accept_shared.stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let Ok(stream) = stream else { continue };
                    let shared = accept_shared.clone();
                    let _ = std::thread::Builder::new().name("fllm-store-conn".into()).spawn(move || serve_connection(stream, shared));
                }
            })
            .map_err(|e| io_error("cannot start the store thread", e))?;
        Ok(Self { addr, shared })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }
}

impl Drop for TcpStore {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        // wake the accept loop
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(200));
    }
}

fn serve_connection(mut stream: TcpStream, shared: Arc<StoreShared>) {
    let _ = stream.set_nodelay(true);
    // Every visitor closes only its own connection: a read that stalls
    // (silence) ends after the read timeout, an unknown operation, a
    // length past the limits or a value that never arrives ends the loop
    // here. The accept thread and the other connections go on serving.
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    loop {
        let mut op = [0u8; 1];
        if stream.read_exact(&mut op).is_err() {
            return;
        }
        let mut len = [0u8; 4];
        if stream.read_exact(&mut len).is_err() {
            return;
        }
        let key_len = u32::from_le_bytes(len) as usize;
        if key_len > 4096 {
            return;
        }
        let Ok(key) = read_exact_vec(&mut stream, key_len) else { return };
        let key = String::from_utf8_lossy(&key).into_owned();
        match op[0] {
            OP_SET => {
                let mut len = [0u8; 8];
                if stream.read_exact(&mut len).is_err() {
                    return;
                }
                let value_len = u64::from_le_bytes(len) as usize;
                if value_len > 64 << 20 {
                    return;
                }
                let Ok(value) = read_exact_vec(&mut stream, value_len) else { return };
                shared.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).values.insert(key, value);
                shared.changed.notify_all();
                if stream.write_all(&[0]).is_err() {
                    return;
                }
            }
            OP_DEL => {
                let mut state = shared.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                state.values.remove(&key);
                drop(state);
                shared.changed.notify_all();
                if stream.write_all(&[0]).is_err() {
                    return;
                }
            }
            OP_GET => {
                let mut ms = [0u8; 8];
                if stream.read_exact(&mut ms).is_err() {
                    return;
                }
                // a wait past a day is not a wait any client makes; cap it
                // so a visitor cannot hold a connection (and its thread)
                // for 2^64 milliseconds
                let requested = Duration::from_millis(u64::from_le_bytes(ms).min(86_400_000));
                let deadline = Instant::now() + requested;
                let mut state = shared.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let found = loop {
                    if let Some(value) = state.values.get(&key) {
                        break Some(value.clone());
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        break None;
                    }
                    state = shared.changed.wait_timeout(state, deadline - now).unwrap_or_else(std::sync::PoisonError::into_inner).0;
                };
                drop(state);
                let reply = match found {
                    Some(value) => {
                        let mut reply = vec![0u8];
                        reply.extend_from_slice(&(value.len() as u64).to_le_bytes());
                        reply.extend_from_slice(&value);
                        reply
                    }
                    None => vec![1u8],
                };
                if stream.write_all(&reply).is_err() {
                    return;
                }
            }
            4 => {
                // set-if-absent (see StoreClient::set_if_absent): ack 0 stored, 1 already there
                let mut len = [0u8; 8];
                if stream.read_exact(&mut len).is_err() {
                    return;
                }
                let value_len = u64::from_le_bytes(len) as usize;
                if value_len > 64 << 20 {
                    return;
                }
                let Ok(value) = read_exact_vec(&mut stream, value_len) else { return };
                let mut state = shared.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let stored = if let std::collections::hash_map::Entry::Vacant(entry) = state.values.entry(key) {
                    entry.insert(value);
                    0u8
                } else {
                    1u8
                };
                drop(state);
                if stored == 0 {
                    shared.changed.notify_all();
                }
                if stream.write_all(&[stored]).is_err() {
                    return;
                }
            }
            _ => return,
        }
    }
}

/// The client half: one connection, used by one thread at a time. Every
/// call has a time limit and repairs a broken connection (see
/// [`StoreClient::call`]): a long-lived leader shares one client between all
/// relaunches, which lie days apart.
pub struct StoreClient {
    stream: Mutex<TcpStream>,
    addr: String,
    timeout: Duration,
}

impl StoreClient {
    /// Connect to the store at `addr`, retrying until it is up (the other nodes start in any order).
    pub fn connect(addr: &str, timeout: Duration) -> CommResult<Self> {
        Self::connect_with_deadline(addr, Some(timeout))
    }

    /// As [`Self::connect`], with an optional deadline (`None` = retry until the store answers).
    /// The leader's rendezvous store lives as long as the leader's process, so a follower that
    /// starts later (killed and started again by hand) must reach it whenever it comes, not only
    /// within a first window.
    pub fn connect_with_deadline(addr: &str, timeout: Option<Duration>) -> CommResult<Self> {
        let deadline = timeout.map(|wait| Instant::now() + wait);
        let mut last = String::new();
        loop {
            let resolved: Vec<SocketAddr> = addr.to_socket_addrs().map_err(|e| io_error(&format!("cannot resolve {addr}"), e))?.collect();
            for candidate in &resolved {
                match TcpStream::connect_timeout(candidate, Duration::from_secs(2)) {
                    Ok(stream) => {
                        let _ = stream.set_nodelay(true);
                        let wait_timeout = timeout.unwrap_or_else(default_timeout);
                        let _ = stream.set_read_timeout(Some(wait_timeout + Duration::from_secs(30)));
                        return Ok(Self { stream: Mutex::new(stream), addr: addr.to_owned(), timeout: wait_timeout });
                    }
                    Err(e) => last = e.to_string(),
                }
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Err(format!("cannot reach the rendezvous store at {addr} within {} s ({last})", timeout.unwrap_or_default().as_secs()));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// The address of this machine on the interface that reaches the store (what the other nodes should connect to).
    pub fn local_ip(&self) -> String {
        let stream = self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        stream.local_addr().map_or_else(|_| "127.0.0.1".to_owned(), |a| a.ip().to_string())
    }

    /// One request and its answer, at most `limit` for each read. The store closes a connection that says
    /// nothing for 30 s, and a failed call leaves the rest of its answer in the stream, so a failure opens a
    /// fresh connection and asks once more; the store's operations may all be repeated. A store that cannot
    /// be reached within two seconds answers the first error.
    fn call<T>(&self, what: &str, request: &[u8], limit: Duration, answer: impl Fn(&mut TcpStream) -> std::io::Result<T>) -> CommResult<T> {
        let mut stream = self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let ask = |stream: &mut TcpStream| {
            stream.set_read_timeout(Some(limit))?;
            stream.write_all(request)?;
            answer(stream)
        };
        let first = match ask(&mut stream) {
            Ok(value) => return Ok(value),
            Err(e) => e,
        };
        let fresh = self.addr.to_socket_addrs().ok().and_then(|mut all| all.find_map(|a| TcpStream::connect_timeout(&a, Duration::from_secs(2)).ok()));
        let Some(fresh) = fresh else { return Err(io_error(what, first)) };
        let _ = fresh.set_nodelay(true);
        *stream = fresh;
        ask(&mut stream).map_err(|e| io_error(what, e))
    }

    fn request(op: u8, key: &str) -> Vec<u8> {
        let mut request = vec![op];
        request.extend_from_slice(&(key.len() as u32).to_le_bytes());
        request.extend_from_slice(key.as_bytes());
        request
    }

    fn ack(stream: &mut TcpStream) -> std::io::Result<u8> {
        let mut ack = [0u8; 1];
        stream.read_exact(&mut ack)?;
        Ok(ack[0])
    }

    pub fn set(&self, key: &str, value: &[u8]) -> CommResult<()> {
        let mut request = Self::request(OP_SET, key);
        request.extend_from_slice(&(value.len() as u64).to_le_bytes());
        request.extend_from_slice(value);
        self.call("store set", &request, self.timeout + Duration::from_secs(30), Self::ack).map(|_| ())
    }

    /// Remove `key` (answered at once; a missing key is not an error).
    pub fn delete(&self, key: &str) -> CommResult<()> {
        self.call("store delete", &Self::request(OP_DEL, key), Duration::from_secs(5), Self::ack).map(|_| ())
    }

    /// Set `key` to `value` only when it is absent, answering whether this
    /// call stored it. The leader's epoch election is one such claim: two
    /// leaders of the same store (a restarted one and its predecessor's
    /// lingering threads) can never both win it. When the answer to the first
    /// try was lost, the repeated one may find this caller's own value and
    /// answer `false`; the leader then reads the epoch that stands.
    pub fn set_if_absent(&self, key: &str, value: &[u8]) -> CommResult<bool> {
        const OP_SET_IF_ABSENT: u8 = 4;
        let mut request = Self::request(OP_SET_IF_ABSENT, key);
        request.extend_from_slice(&(value.len() as u64).to_le_bytes());
        request.extend_from_slice(value);
        self.call("store set-if-absent", &request, Duration::from_secs(5), Self::ack).map(|stored| stored == 0)
    }

    /// Block until `key` exists (at most the client's timeout).
    pub fn get(&self, key: &str) -> CommResult<Vec<u8>> {
        match self.get_timeout(key, self.timeout)? {
            Some(value) => Ok(value),
            None => Err(format!("timed out after {} s waiting for '{key}' in the rendezvous store (is every node started?)", self.timeout.as_secs())),
        }
    }

    /// Block until `key` exists, at most `wait` (the store waits server-side for that long and
    /// answers `None` on timeout). A wait of zero answers at once with what is there now. Unlike
    /// [`Self::get`] this never waits longer than the caller asked: the supervised follower polls
    /// the leader's current attempt this way, so a leader restart that changes the attempt while
    /// the follower waits is followed instead of waited out.
    pub fn get_timeout(&self, key: &str, wait: Duration) -> CommResult<Option<Vec<u8>>> {
        let mut request = Self::request(OP_GET, key);
        request.extend_from_slice(&(wait.as_millis() as u64).to_le_bytes());
        self.call("store get", &request, wait + Duration::from_secs(5), |stream| {
            if Self::ack(stream)? != 0 {
                return Ok(None);
            }
            let mut len = [0u8; 8];
            stream.read_exact(&mut len)?;
            read_exact_vec(stream, u64::from_le_bytes(len) as usize).map(Some)
        })
    }
}

/// Where the rendezvous happens (`--nnodes --node-rank --master-addr --master-port`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RendezvousConfig {
    pub nnodes: usize,
    pub node_rank: usize,
    pub master_addr: String,
    pub master_port: u16,
    /// Per-attempt suffix of every fabric group name: the plain names for
    /// attempt 0, otherwise the attempt's epoch and number (see
    /// [`AttemptId::group`]). A restarted group must not rendezvous with
    /// zombies of the attempt that died, so the supervisor mints a fresh
    /// attempt per start and never reuses one.
    pub attempt: AttemptId,
}

impl RendezvousConfig {
    pub fn single_node() -> Self {
        Self { nnodes: 1, node_rank: 0, master_addr: "127.0.0.1".into(), master_port: 29500, attempt: AttemptId { epoch: 0, number: 0 } }
    }

    /// The fabric group name for `base` under this start's attempt.
    pub fn fabric_group(&self, base: &str) -> String {
        self.attempt.group(base)
    }

    pub fn validate(&self) -> CommResult<()> {
        if self.nnodes == 0 || self.node_rank >= self.nnodes {
            return Err(format!("--node-rank {} is not valid for --nnodes {}", self.node_rank, self.nnodes));
        }
        if self.nnodes > 1 && self.master_addr.trim().is_empty() {
            return Err("--master-addr is required when --nnodes is larger than 1".into());
        }
        Ok(())
    }
}

/// Node 0 starts the store; every node (node 0 included) returns a client.
pub struct Rendezvous {
    _server: Option<TcpStore>,
    pub client: Arc<StoreClient>,
}

impl Rendezvous {
    pub fn start(config: &RendezvousConfig) -> CommResult<Self> {
        Self::start_wait(config, rendezvous_timeout_opt())
    }

    /// As [`Self::start`], but the store connection itself waits at most `wait` (`None` = until the
    /// store answers; the leader's store lives as long as its process, and a follower that starts
    /// later must reach it whenever it comes).
    pub fn start_wait(config: &RendezvousConfig, wait: Option<Duration>) -> CommResult<Self> {
        config.validate()?;
        // node 0 listens on one address only when both settings name it, so that followers that dial
        // another address of this machine are never shut out by accident
        let own = std::env::var("FLLM_NODE_ADDR").ok().filter(|a| a.trim() == config.master_addr.trim());
        let listen = own.as_deref().map_or("0.0.0.0", str::trim);
        let server = if config.node_rank == 0 { Some(TcpStore::serve(&format!("{listen}:{}", config.master_port))?) } else { None };
        let target = match &server {
            Some(server) if own.is_some() => server.addr().to_string(),
            Some(server) => format!("127.0.0.1:{}", server.addr().port()),
            None => format!("{}:{}", config.master_addr, config.master_port),
        };
        let client = Arc::new(StoreClient::connect_with_deadline(&target, wait)?);
        Ok(Self { _server: server, client })
    }

    /// The store key under one fixed name where the leader publishes its
    /// current attempt (epoch, number, closed mark). A follower reads it
    /// (with a bounded wait) and joins exactly that attempt; the store of
    /// the leader lives as long as the leader's process, so the name is
    /// stable across relaunches. A restarted leader starts a fresh store
    /// and a fresh epoch, so its first attempt after the restart is a
    /// different identity from every attempt of its predecessor.
    pub fn attempt_key() -> &'static str {
        "fabric/attempt"
    }

    /// The store key of the leader epoch (persisted across leader
    /// restarts): its value is the last attempt number issued under the
    /// current epoch, so a restarted leader continues the counter instead
    /// of repeating numbers its predecessor already used.
    pub fn epoch_key() -> &'static str {
        "fabric/epoch"
    }

    /// The current leader epoch from the store, waiting at most `wait` for
    /// the first claim (`None` answer = no leader has claimed one yet).
    pub fn current_epoch(&self, wait: Duration) -> CommResult<Option<u64>> {
        match self.client.get_timeout(Self::epoch_key(), wait)? {
            Some(bytes) if bytes.len() == 16 => Ok(Some(u64::from_le_bytes(bytes[0..8].try_into().unwrap()))),
            Some(_) => Err("the leader published a malformed epoch in the rendezvous store".into()),
            None => Ok(None),
        }
    }

    /// One published attempt read, at once (a malformed value is an error,
    /// never a silent default: it would join the wrong group).
    fn read_attempt(&self, wait: Duration) -> CommResult<Option<(AttemptId, bool)>> {
        match self.client.get_timeout(Self::attempt_key(), wait)? {
            Some(bytes) => AttemptId::decode(&bytes).ok_or_else(|| "the leader published a malformed attempt in the rendezvous store".into()).map(Some),
            None => Ok(None),
        }
    }

    /// Publish `attempt` as the leader's current group attempt (node 0
    /// only; called by the supervisor before every launch). `closed`
    /// marks the attempt over: ranks still waiting in it follow at once.
    pub fn publish_attempt(&self, attempt: AttemptId, closed: bool) -> CommResult<()> {
        self.client.set(Self::attempt_key(), &attempt.encode(closed))
    }

    /// Read the leader's current attempt, waiting at most `wait` for the
    /// first publication (`None` answer = the leader has not published
    /// yet). `wait` of zero answers at once. A closed attempt is answered
    /// as its identity with the flag set, so a waiter can tell "over"
    /// from "current".
    pub fn current_attempt(&self, wait: Duration) -> CommResult<Option<(AttemptId, bool)>> {
        self.read_attempt(wait)
    }
}

struct SocketShared {
    rank: usize,
    size: usize,
    inbox: Inbox,
    writers: Vec<Mutex<Option<TcpStream>>>,
    aborted: Arc<AtomicBool>,
    /// The named abort cause of this node's fabric (first one wins).
    cause: Arc<Mutex<Option<String>>>,
}

/// Full mesh of TCP connections between all ranks of the world. Frame: `chan: u32, len: u64, bytes`.
pub struct SocketFabric {
    shared: Arc<SocketShared>,
}

/// The attempt this node's waits guard and whether the leader closed it:
/// `Some((attempt, closed))` answers the current published attempt — a
/// mover is an attempt that is not this node's own any more, and a
/// closed own attempt is over too. `None` answers nothing published yet
/// (or no guard at all).
pub type AttemptWatch = Arc<dyn Fn() -> Option<(AttemptId, bool)> + Send + Sync>;

/// Whether the attempt `mine` is still the leader's current, open one.
pub fn attempt_superseded(watch: &Option<AttemptWatch>, mine: AttemptId) -> Option<String> {
    let (current, closed) = watch.as_ref().and_then(|w| w())?;
    (closed || current != mine).then(|| {
        if closed && current == mine {
            format!("attempt {} was closed by the leader: following its current attempt", mine.number)
        } else {
            format!("the leader moved from attempt {} to attempt {}: following", mine.number, current.number)
        }
    })
}

impl SocketFabric {

    /// Join the mesh as `rank` of `size`. `host` is the address the other ranks reach this rank on. The ranks find each other
    /// through `store` (`fabric/<group>/addr/<rank>`); `group` separates several meshes that share one store.
    pub fn connect(store: &StoreClient, group: &str, rank: usize, size: usize, host: &str) -> CommResult<Arc<dyn Fabric>> {
        Self::connect_classified(store, group, rank, size, host, Some(rendezvous_timeout()), None, AttemptId { epoch: 0, number: 0 }).map(|(fabric, _)| fabric).map_err(|outcome| outcome.message().to_owned())
    }

    /// Join the mesh waiting at most `wait` for the peers (per peer, both directions). The supervised
    /// leader passes an unbounded wait when `FLLM_PAR_RENDEZVOUS_SECS` is unset: a node that is
    /// started again after its death must join the group that is already waiting for it, however
    /// long that takes (the server answers 503 meanwhile). The follower passes the rendezvous
    /// setting, so a wait that expires without a complete group is retried under the leader's
    /// current attempt instead of blocking on names nobody publishes to.
    ///
    /// `watch`, when given, is asked at least once a second by every wait
    /// below (address wait, connect retry, accept poll): the attempt it
    /// names moving on, or closing, ends this join as never-joined at once,
    /// so a start never outlives the attempt it joined for. A dial refusal to
    /// a stale address is likewise never-joined: only a completed mesh whose
    /// group then dies counts against the restart budget, and only a refusal
    /// by name (above, in the handshake) is permanent.
    pub fn connect_wait(store: &StoreClient, group: &str, rank: usize, size: usize, host: &str, wait: Option<Duration>) -> CommResult<Arc<dyn Fabric>> {
        Self::connect_classified(store, group, rank, size, host, wait, None, AttemptId { epoch: 0, number: 0 }).map(|(fabric, _)| fabric).map_err(|outcome| outcome.message().to_owned())
    }

    /// [`Self::connect_wait`] with the outcome typed by construction and an
    /// optional attempt watch (see there). The group launcher uses this one:
    /// whether the mesh completed is answered by the `Ok` itself.
    #[allow(clippy::too_many_arguments)]
    pub fn connect_classified(
        store: &StoreClient,
        group: &str,
        rank: usize,
        size: usize,
        host: &str,
        wait: Option<Duration>,
        watch: Option<AttemptWatch>,
        mine: AttemptId,
    ) -> Result<(Arc<dyn Fabric>, usize), StartOutcome> {
        Self::connect_inner(store, group, rank, size, host, wait, watch, mine)
    }

    #[allow(clippy::too_many_arguments)]
    fn connect_inner(
        store: &StoreClient,
        group: &str,
        rank: usize,
        size: usize,
        host: &str,
        wait: Option<Duration>,
        watch: Option<AttemptWatch>,
        mine: AttemptId,
    ) -> Result<(Arc<dyn Fabric>, usize), StartOutcome> {
        // the mesh outcome is typed at the raise sites: a refused handshake is permanent,
        // every rendezvous wait that expires (or whose attempt moves on) is never-joined
        let watch_for_accept = watch.clone();
        let step_timeout = default_timeout();
        let accepted_wait = wait.unwrap_or(step_timeout);
        let listener = TcpListener::bind("0.0.0.0:0").map_err(|e| StartOutcome::Permanent(io_error("cannot open a listening socket", e)))?;
        let port = listener.local_addr().map_err(|e| StartOutcome::Permanent(io_error("local address", e)))?.port();
        store.set(&format!("fabric/{group}/addr/{rank}"), format!("{host}:{port}").as_bytes()).map_err(StartOutcome::NeverJoined)?;
        let aborted = Arc::new(AtomicBool::new(false));
        let cause = Arc::new(Mutex::new(None));
        let shared = Arc::new(SocketShared {
            rank,
            size,
            inbox: Inbox::with_cause(aborted.clone(), cause.clone(), accepted_wait),
            writers: (0..size).map(|_| Mutex::new(None)).collect(),
            aborted,
            cause,
        });
        // higher ranks connect to lower ranks; this rank accepts from the
        // higher ones. Every accepted connection is read side by side with
        // the others (one thread per connection, at most the hello wait):
        // a stranger that connects and says nothing closes after its hello
        // wait without holding up a real rank, and a fault of one incoming
        // connection closes only that connection — the accept goes on until
        // the expected members have joined or the attempt itself ends. Only
        // a member of this attempt (right magic, right attempt) speaking
        // another protocol ends the join as permanent.
        let incoming = size - 1 - rank;
        let accept_shared = shared.clone();
        let accept_deadline = wait.map(|w| Instant::now() + w);
        let hello_log = Arc::new(HelloLog::new());
        let (accepted_tx, accepted_rx) = std::sync::mpsc::channel::<Result<usize, StartOutcome>>();
        let accept = std::thread::Builder::new()
            .name("fllm-accept".into())
            .spawn(move || -> Result<(), StartOutcome> {
                let _ = listener.set_nonblocking(true);
                let mut adopted: std::collections::HashSet<usize> = std::collections::HashSet::new();
                let mut last_watch = Instant::now();
                while adopted.len() < incoming {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let shared = accept_shared.clone();
                            let tx = accepted_tx.clone();
                            let log = hello_log.clone();
                            let _ = std::thread::Builder::new().name("fllm-hello".into()).spawn(move || {
                                // some systems hand the listener's non-blocking mode on
                                let _ = stream.set_nonblocking(false);
                                let _ = stream.set_nodelay(true);
                                let _ = stream.set_read_timeout(Some(HELLO_WAIT));
                                let mut head = [0u8; 8];
                                if stream.read_exact(&mut head).is_err() {
                                    log.note("it closed before its hello");
                                    return;
                                }
                                let peer = u64::from_le_bytes(head) as usize;
                                if peer >= shared.size || peer <= shared.rank {
                                    log.note(&format!("rank {peer} is not a rank above this one"));
                                    return;
                                }
                                match read_hello_tail(&mut stream, mine) {
                                    HelloReply::Member(protocol) if protocol == crate::parallel::ctx::PROTOCOL => {
                                        let _ = stream.write_all(&hello_tail(mine));
                                        match adopt(&shared, peer, stream) {
                                            Ok(()) => {
                                                let _ = tx.send(Ok(peer));
                                            }
                                            Err(e) => log.note(&format!("rank {peer}: {e}")),
                                        }
                                    }
                                    HelloReply::Member(protocol) => {
                                        let _ = tx.send(Err(StartOutcome::Permanent(format!(
                                            "rank {peer} speaks protocol {protocol}, this rank speaks protocol {}: start every rank from the same binary",
                                            crate::parallel::ctx::PROTOCOL
                                        ))));
                                    }
                                    HelloReply::OtherAttempt => log.note(&format!("rank {peer} belongs to another attempt")),
                                    HelloReply::NoAnswer => log.note(&format!("rank {peer} did not answer the hello in time")),
                                }
                            });
                        }
                        Err(e) => {
                            // a visitor that left before it was accepted, or a moment without free
                            // file handles, passes: only the wait itself ends the accept
                            if e.kind() != std::io::ErrorKind::WouldBlock {
                                hello_log.note(&format!("accept: {e}"));
                            }
                            // a shutdown requested while the leader waits for a missing node
                            // ends the rendezvous within a poll slice instead of after the wait;
                            // the published attempt is asked at least once a second too, so a
                            // leader that moved on (or closed this attempt) ends this wait at once
                            if crate::server::restart_aborted() {
                                return Err(StartOutcome::NeverJoined("rendezvous aborted by shutdown".into()));
                            }
                            if last_watch.elapsed() >= Duration::from_secs(1) {
                                last_watch = Instant::now();
                                if let Some(moved) = attempt_superseded(&watch_for_accept, mine) {
                                    return Err(StartOutcome::NeverJoined(moved));
                                }
                            }
                            if accept_deadline.is_some_and(|d| Instant::now() >= d) {
                                return Err(StartOutcome::NeverJoined(format!(
                                    "rendezvous timed out after {} s waiting for {} more rank(s) to connect (a peer is on a different restart attempt, started too late, or never started; FLLM_PAR_RENDEZVOUS_SECS changes the limit)",
                                    accepted_wait.as_secs(),
                                    incoming
                                )));
                            }
                            std::thread::sleep(Duration::from_millis(50));
                        }
                    }
                    // adopted members arrive over the channel: a permanent
                    // refusal by name (above) ends the join at once, an
                    // adopted rank counts toward the expected incoming set
                    while let Ok(result) = accepted_rx.try_recv() {
                        let peer = result?;
                        adopted.insert(peer);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Ok(())
            })
            .map_err(|e| StartOutcome::Permanent(io_error("cannot start the accept thread", e)))?;
        for peer in 0..rank {
            // Wait at most `wait` for the peer's address (unbounded when `None`), in slices of
            // at most a second: the shutdown flag and the published attempt are asked in every
            // slice, so a leader that moved on ends this wait at once, and a bounded wait that
            // expires is this attempt's rendezvous timeout (never-joined). A refused dial to a
            // stale address is never-joined too, and the address is re-read after each refusal:
            // the peer may have republished under this attempt's names in the meantime.
            let key = format!("fabric/{group}/addr/{peer}");
            let deadline = wait.map(|w| Instant::now() + w);
            let mut address: Option<String> = None;
            while address.is_none() {
                if crate::server::restart_aborted() {
                    return Err(StartOutcome::NeverJoined("rendezvous aborted by shutdown".into()));
                }
                if let Some(moved) = attempt_superseded(&watch, mine) {
                    return Err(StartOutcome::NeverJoined(moved));
                }
                let slice = match deadline {
                    Some(d) => {
                        let left = d.saturating_duration_since(Instant::now());
                        if left.is_zero() {
                            return Err(StartOutcome::NeverJoined(format!(
                                "rendezvous timed out after {} s waiting for '{key}' in the rendezvous store (a peer is on a different restart attempt, started too late, or never started; FLLM_PAR_RENDEZVOUS_SECS changes the limit)",
                                wait.unwrap().as_secs()
                            )));
                        }
                        left.min(Duration::from_secs(1))
                    }
                    None => Duration::from_secs(1),
                };
                if let Some(bytes) = store.get_timeout(&key, slice).map_err(StartOutcome::NeverJoined)? {
                    address = Some(String::from_utf8_lossy(&bytes).into_owned());
                }
            }
            let address = address.unwrap();
            // One dial and hello, retried under the watch and the rendezvous
            // limit: a dial that is refused, or a hello that nobody answers
            // in time (a stranger on the stale address, a member that died
            // mid-handshake, an older build), is never-joined — the next
            // round re-reads the address, which a peer that comes back
            // republishes. Only an answered hello that names another
            // protocol is permanent: the peer really answered.
            let hello_deadline = wait.map(|w| Instant::now() + w);
            let stream = loop {
                let mut candidate = connect_retry(&address, wait.unwrap_or_else(|| Duration::from_secs(30)), &watch, mine).map_err(StartOutcome::NeverJoined)?;
                let _ = candidate.set_nodelay(true);
                let mut hello = (rank as u64).to_le_bytes().to_vec();
                hello.extend_from_slice(&hello_tail(mine));
                if candidate.write_all(&hello).is_err() {
                    // the peer went away between the dial and the hello: retry
                    if hello_deadline.is_some_and(|d| Instant::now() >= d) {
                        return Err(StartOutcome::NeverJoined(format!("cannot complete the handshake with rank {peer} at {address} within the rendezvous limit")));
                    }
                    std::thread::sleep(Duration::from_millis(100));
                    continue;
                }
                match read_hello_tail(&mut candidate, mine) {
                    HelloReply::Member(protocol) if protocol == crate::parallel::ctx::PROTOCOL => break candidate,
                    HelloReply::Member(protocol) => {
                        return Err(StartOutcome::Permanent(format!(
                            "rank {peer} speaks protocol {protocol}, this rank speaks protocol {}: start every rank from the same binary",
                            crate::parallel::ctx::PROTOCOL
                        )));
                    }
                    // silence, a closed socket, a wrong magic or another
                    // attempt's tail: not this peer answering for this
                    // attempt — retry under the watch instead of refusing
                    // the member that is started again after this try
                    HelloReply::NoAnswer | HelloReply::OtherAttempt => {}
                }
                if let Some(moved) = attempt_superseded(&watch, mine) {
                    return Err(StartOutcome::NeverJoined(moved));
                }
                if crate::server::restart_aborted() {
                    return Err(StartOutcome::NeverJoined("rendezvous aborted by shutdown".into()));
                }
                if hello_deadline.is_some_and(|d| Instant::now() >= d) {
                    return Err(StartOutcome::NeverJoined(format!(
                        "rank {peer} did not answer the handshake at {address} within {} s (it is not answering for this attempt; a peer on an older build answers nothing and is named by the start exchange)",
                        wait.map(|w| w.as_secs()).unwrap_or(0)
                    )));
                }
                drop(candidate);
                std::thread::sleep(Duration::from_millis(100));
            };
            adopt(&shared, peer, stream).map_err(StartOutcome::Permanent)?;
        }
        accept.join().map_err(|_| StartOutcome::Permanent("the accept thread panicked".to_owned()))??;
        Ok((Arc::new(SocketFabric { shared }), size))
    }
}

/// How long a rank waits at rendezvous for the others (`FLLM_PAR_RENDEZVOUS_SECS`, default: the step
/// timeout). The supervised follower polls the leader's published attempt with it (the leader publishes
/// the current attempt under one fixed store key, so the two sides meet by name, never by counting):
/// a wait that expires without a complete group advances the follower to the leader's current attempt
/// without counting against the restart limit. The leader's own wait for a missing node is bounded by
/// the same setting only when it is set explicitly; unset, the leader waits without a limit in state
/// 503 — a node that is started later must still join the group that is already waiting for it.
pub fn rendezvous_timeout() -> Duration {
    rendezvous_timeout_opt().unwrap_or_else(super::fabric::default_timeout)
}

/// The rendezvous wait only when `FLLM_PAR_RENDEZVOUS_SECS` is set (it may be 0, which means "do not
/// wait"); `None` when it is unset (see [`rendezvous_timeout`]).
pub fn rendezvous_timeout_opt() -> Option<Duration> {
    std::env::var("FLLM_PAR_RENDEZVOUS_SECS").ok().and_then(|v| v.trim().parse::<u64>().ok()).map(Duration::from_secs)
}

/// Dial `address`, retrying refusals until `timeout` expires, the shutdown
/// flag is set, or the watched attempt moves on — each checked between tries
/// (at most a hundred milliseconds apart), so a refusal to a stale address
/// of a superseded attempt ends within a second instead of after the whole
/// rendezvous limit.
fn connect_retry(address: &str, timeout: Duration, watch: &Option<AttemptWatch>, mine: AttemptId) -> CommResult<TcpStream> {
    let deadline = Instant::now() + timeout;
    loop {
        match TcpStream::connect(address) {
            Ok(stream) => return Ok(stream),
            Err(e) => {
                if let Some(moved) = attempt_superseded(watch, mine) {
                    return Err(format!("cannot connect to {address} ({e}); {moved}"));
                }
                if crate::server::restart_aborted() {
                    return Err(format!("cannot connect to {address} ({e}); rendezvous aborted by shutdown"));
                }
                if Instant::now() >= deadline {
                    return Err(format!("cannot connect to {address}: {e}"));
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

/// A machine that dies without closing its connections (power loss, frozen node) sends nothing. Keepalive probes notice it
/// after about a minute; the receive thread then closes the inbox, which ends the waits that have no deadline.
fn watch_peer(stream: &TcpStream) -> std::io::Result<()> {
    let probes = socket2::TcpKeepalive::new().with_time(Duration::from_secs(30)).with_interval(Duration::from_secs(10)).with_retries(3);
    socket2::SockRef::from(stream).set_tcp_keepalive(&probes)
}

/// Start the reader thread for `peer` and remember the write half.
fn adopt(shared: &Arc<SocketShared>, peer: usize, stream: TcpStream) -> CommResult<()> {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(None);
    watch_peer(&stream).map_err(|e| io_error("keepalive", e))?;
    let mut reader = stream.try_clone().map_err(|e| io_error("clone socket", e))?;
    *shared.writers[peer].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(stream);
    let shared = shared.clone();
    std::thread::Builder::new()
        .name(format!("fllm-recv-{peer}"))
        .spawn(move || loop {
            let mut head = [0u8; 12];
            if reader.read_exact(&mut head).is_err() {
                shared.inbox.close(peer);
                return;
            }
            let chan = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
            let len = u64::from_le_bytes([head[4], head[5], head[6], head[7], head[8], head[9], head[10], head[11]]) as usize;
            match read_exact_vec(&mut reader, len) {
                Ok(data) => {
                    if chan == ABORT_CHAN {
                        // the peer's named abort cause crossed the machine: record it (first wins), abort this
                        // fabric and wake every waiter so their error names the cause, not a bare disconnect
                        let cause = String::from_utf8_lossy(&data).into_owned();
                        {
                            let mut slot = shared.cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            if slot.is_none() {
                                *slot = Some(cause);
                            }
                        }
                        shared.aborted.store(true, Ordering::Relaxed);
                        shared.inbox.wake_all();
                        shared.inbox.close(peer);
                        return;
                    }
                    shared.inbox.push(peer, chan, data)
                }
                Err(_) => {
                    shared.inbox.close(peer);
                    return;
                }
            }
        })
        .map_err(|e| io_error("cannot start the receive thread", e))?;
    Ok(())
}

/// Reserved channel carrying an abort cause as its payload: `abort_with` sends it as the last frame on every
/// peer socket before closing, so the cause crosses machines instead of dying with the sender's process.
const ABORT_CHAN: u32 = u32::MAX;

impl Fabric for SocketFabric {
    fn world_size(&self) -> usize {
        self.shared.size
    }
    fn world_rank(&self) -> usize {
        self.shared.rank
    }
    fn send(&self, dst: usize, chan: u32, data: Vec<u8>) -> CommResult<()> {
        if self.aborted() {
            return Err(super::fabric::ABORTED.into());
        }
        if dst == self.shared.rank {
            self.shared.inbox.push(dst, chan, data);
            return Ok(());
        }
        let writer = self.shared.writers.get(dst).ok_or_else(|| format!("rank {dst} is outside the world of {}", self.shared.size))?;
        let mut guard = writer.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let stream = guard.as_mut().ok_or_else(|| format!("no connection to rank {dst}"))?;
        let mut frame = Vec::with_capacity(12 + data.len());
        frame.extend_from_slice(&chan.to_le_bytes());
        frame.extend_from_slice(&(data.len() as u64).to_le_bytes());
        frame.extend_from_slice(&data);
        stream.write_all(&frame).map_err(|e| format!("send to rank {dst}: {e}"))
    }
    fn recv(&self, src: usize, chan: u32) -> CommResult<Vec<u8>> {
        self.shared.inbox.pop(src, chan)
    }
    fn recv_unbounded(&self, src: usize, chan: u32) -> CommResult<Vec<u8>> {
        self.shared.inbox.pop_unbounded(src, chan)
    }
    fn recv_timeout(&self, src: usize, chan: u32, wait: Duration) -> CommResult<Option<Vec<u8>>> {
        self.shared.inbox.pop_timeout(src, chan, wait)
    }
    fn aborted(&self) -> bool {
        self.shared.aborted.load(Ordering::Relaxed)
    }
    fn abort_cause(&self) -> Option<String> {
        self.shared.cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }
    fn abort(&self) {
        self.shared.aborted.store(true, Ordering::Relaxed);
        self.shared.inbox.wake_all();
        for writer in &self.shared.writers {
            if let Some(stream) = writer.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref() {
                let _ = stream.shutdown(std::net::Shutdown::Both);
            }
        }
    }
    fn abort_with(&self, cause: &str) {
        {
            let mut slot = self.shared.cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if slot.is_none() {
                *slot = Some(cause.to_owned());
            }
        }
        // the cause crosses the machine as the last frame on every peer socket, before the close below
        let mut frame = Vec::with_capacity(12 + cause.len());
        frame.extend_from_slice(&ABORT_CHAN.to_le_bytes());
        frame.extend_from_slice(&(cause.len() as u64).to_le_bytes());
        frame.extend_from_slice(cause.as_bytes());
        for writer in &self.shared.writers {
            if let Some(stream) = writer.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() {
                let _ = stream.write_all(&frame);
            }
        }
        self.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comm::mesh::MeshComm;
    use crate::comm::Communicator;

    #[test]
    fn the_store_hands_values_to_waiting_clients() {
        let store = TcpStore::serve("127.0.0.1:0").unwrap();
        let address = store.addr().to_string();
        let reader_address = address.clone();
        let reader = std::thread::spawn(move || {
            let client = StoreClient::connect(&reader_address, Duration::from_secs(10)).unwrap();
            client.get("late/key").unwrap()
        });
        std::thread::sleep(Duration::from_millis(100));
        let writer = StoreClient::connect(&address, Duration::from_secs(10)).unwrap();
        writer.set("late/key", b"unique-id-bytes").unwrap();
        assert_eq!(reader.join().unwrap(), b"unique-id-bytes");
        let short = StoreClient::connect(&address, Duration::from_millis(300)).unwrap();
        assert!(short.get("never").unwrap_err().contains("timed out"));
    }

    /// The store deletes keys and claims them set-if-absent: the leader's
    /// attempt bookkeeping (clearing a dead attempt's addresses, electing
    /// one epoch) rests on both, and a delete must wake a waiter with
    /// "gone", never leave it waiting for a value that was removed.
    #[test]
    fn the_store_deletes_keys_and_claims_them_once() {
        let store = TcpStore::serve("127.0.0.1:0").unwrap();
        let address = store.addr().to_string();
        let client = StoreClient::connect(&address, Duration::from_secs(10)).unwrap();
        client.set("ephemeral", b"value").unwrap();
        assert_eq!(client.get_timeout("ephemeral", Duration::ZERO).unwrap().as_deref(), Some(&b"value"[..]));
        client.delete("ephemeral").unwrap();
        assert!(client.get_timeout("ephemeral", Duration::ZERO).unwrap().is_none(), "a deleted key must read as absent");
        client.delete("ephemeral").unwrap(); // deleting an absent key is not an error
        assert!(client.set_if_absent("claim", b"one").unwrap(), "the first claim stores");
        assert!(!client.set_if_absent("claim", b"two").unwrap(), "the second claim is refused");
        assert_eq!(client.get_timeout("claim", Duration::ZERO).unwrap().as_deref(), Some(&b"one"[..]), "the first claim stands");
    }

    /// The store closes a connection that was silent for a while: every operation of the client then goes on
    /// over a fresh connection, and an unreachable store is an error within seconds.
    #[test]
    fn a_store_client_goes_on_after_its_connection_was_closed() {
        let store = TcpStore::serve("127.0.0.1:0").unwrap();
        let client = StoreClient::connect(&store.addr().to_string(), Duration::from_secs(10)).unwrap();
        let cut = || client.stream.lock().unwrap().shutdown(std::net::Shutdown::Both).unwrap();
        cut();
        client.set("a", b"1").unwrap();
        cut();
        assert_eq!(client.get_timeout("a", Duration::ZERO).unwrap().as_deref(), Some(&b"1"[..]));
        cut();
        assert!(!client.set_if_absent("a", b"2").unwrap());
        cut();
        client.delete("a").unwrap();
        assert!(client.get_timeout("a", Duration::ZERO).unwrap().is_none());
        // nobody listens on the old address any more; closing the listener may have reset the connection already
        let gone = TcpListener::bind("127.0.0.1:0").unwrap();
        let orphan = StoreClient::connect(&gone.local_addr().unwrap().to_string(), Duration::from_secs(10)).unwrap();
        drop(gone);
        let _ = orphan.stream.lock().unwrap().shutdown(std::net::Shutdown::Both);
        let asked = Instant::now();
        assert!(orphan.get_timeout("a", Duration::ZERO).is_err());
        assert!(asked.elapsed() < Duration::from_secs(20));
    }

    /// Strangers on the rendezvous store port: connect and hang up,
    /// silence, random bytes, a length field of 2^60 and an unknown
    /// operation. Each closes only its own connection; the store keeps
    /// serving real clients afterwards.
    #[test]
    fn strangers_on_the_store_port_do_not_stop_it() {
        let store = TcpStore::serve("127.0.0.1:0").unwrap();
        let addr = store.addr();
        // connect and hang up
        TcpStream::connect(addr).unwrap();
        // silence
        let _silent = TcpStream::connect(addr).unwrap();
        // random bytes
        TcpStream::connect(addr).unwrap().write_all(&[9u8; 64]).unwrap();
        // a set whose value length is 2^60
        {
            let mut s = TcpStream::connect(addr).unwrap();
            let mut req = vec![OP_SET];
            req.extend_from_slice(&3u32.to_le_bytes());
            req.extend_from_slice(b"key");
            req.extend_from_slice(&(1u64 << 60).to_le_bytes());
            req.extend_from_slice(&[0u8; 16]);
            s.write_all(&req).unwrap();
        }
        // an unknown operation with a plausible key
        {
            let mut s = TcpStream::connect(addr).unwrap();
            let mut req = vec![200u8];
            req.extend_from_slice(&3u32.to_le_bytes());
            req.extend_from_slice(b"key");
            s.write_all(&req).unwrap();
        }
        std::thread::sleep(Duration::from_millis(300));
        let client = StoreClient::connect(&addr.to_string(), Duration::from_secs(10)).unwrap();
        client.set("after/stranger", b"value").unwrap();
        assert_eq!(client.get_timeout("after/stranger", Duration::ZERO).unwrap().as_deref(), Some(&b"value"[..]));
        client.delete("after/stranger").unwrap();
        assert!(client.get_timeout("after/stranger", Duration::ZERO).unwrap().is_none());
    }

    /// A real member killed in the middle of its handshake takes the same
    /// path as a stranger: its connection closes, the join of the survivors
    /// goes on, and the member started again joins the same attempt. Driven
    /// at the fabric level: rank 2 of 3 connects to ranks 0 and 1 with half
    /// a hello and vanishes; the ranks then complete a three-rank mesh once
    /// a full rank 2 connects.
    #[test]
    fn a_member_killed_mid_handshake_closes_only_its_connection() {
        let store = TcpStore::serve("127.0.0.1:0").unwrap();
        let address = store.addr().to_string();
        let mine = AttemptId { epoch: 5, number: 2 };
        let group = mine.group("midhello");
        let spawn_rank = |rank: usize, group: String| {
            let a = address.clone();
            std::thread::spawn(move || {
                let client = StoreClient::connect(&a, Duration::from_secs(20)).unwrap();
                SocketFabric::connect_classified(&client, &group, rank, 3, "127.0.0.1", Some(Duration::from_secs(60)), None, mine)
            })
        };
        let h0 = spawn_rank(0, group.clone());
        let h1 = spawn_rank(1, group.clone());
        // rank 2 connects to rank 0 and rank 1 with half a hello, then dies
        let reader = StoreClient::connect(&address, Duration::from_secs(10)).unwrap();
        for peer in [0usize, 1] {
            let key = format!("fabric/{group}/addr/{peer}");
            let published = loop {
                if let Some(bytes) = reader.get_timeout(&key, Duration::from_secs(10)).unwrap() {
                    break String::from_utf8_lossy(&bytes).into_owned();
                }
            };
            let port: u16 = published.rsplit(':').next().unwrap().parse().unwrap();
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            s.write_all(&(2u64).to_le_bytes()).unwrap();
            s.write_all(&[1, 2, 3]).unwrap();
            drop(s);
        }
        // the real rank 2 starts (again) under the same attempt
        std::thread::sleep(Duration::from_millis(500));
        let h2 = spawn_rank(2, group.clone());
        let (f2, _) = h2.join().unwrap().unwrap();
        let (f0, _) = h0.join().unwrap().unwrap();
        let (f1, _) = h1.join().unwrap().unwrap();
        f2.send(0, 0, vec![5]).unwrap();
        assert_eq!(f0.recv(2, 0).unwrap(), vec![5u8]);
        f1.send(2, 0, vec![6]).unwrap();
        assert_eq!(f2.recv(1, 0).unwrap(), vec![6u8]);
    }

    /// Strangers on the mesh port, while the group is still rendezvousing:
    /// connect-and-hang-up, silence, 64 random bytes, a member-like hello
    /// with a wrong rank and one with the wrong attempt. Every stranger
    /// closes only its own connection (the silent one must not hold up the
    /// real rank), and the real ranks still join under the same attempt and
    /// exchange a message.
    #[test]
    fn strangers_on_the_mesh_port_do_not_end_the_join() {
        let store = TcpStore::serve("127.0.0.1:0").unwrap();
        let address = store.addr().to_string();
        let mine = AttemptId { epoch: 11, number: 3 };
        let group = mine.group("stranger");
        let group0 = group.clone();
        let client0 = {
            let a = address.clone();
            std::thread::spawn(move || {
                let client = StoreClient::connect(&a, Duration::from_secs(20)).unwrap();
                SocketFabric::connect_classified(&client, &group0, 0, 2, "127.0.0.1", Some(Duration::from_secs(60)), None, mine)
            })
        };
        // rank 0's mesh port, read where the mesh start publishes it
        let reader = StoreClient::connect(&address, Duration::from_secs(10)).unwrap();
        let key = format!("fabric/{group}/addr/0");
        let published = loop {
            if let Some(bytes) = reader.get_timeout(&key, Duration::from_secs(10)).unwrap() {
                break String::from_utf8_lossy(&bytes).into_owned();
            }
        };
        let port: u16 = published.rsplit(':').next().unwrap().parse().unwrap();
        // the strangers, in the shapes a port scan takes
        TcpStream::connect(("127.0.0.1", port)).unwrap();
        let silent = TcpStream::connect(("127.0.0.1", port)).unwrap();
        TcpStream::connect(("127.0.0.1", port)).unwrap().write_all(&[7u8; 64]).unwrap();
        let send_hello = |rank: u64, attempt: AttemptId| {
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            let mut bytes = rank.to_le_bytes().to_vec();
            bytes.extend_from_slice(&HELLO_MAGIC.to_le_bytes());
            bytes.extend_from_slice(&attempt.epoch.to_le_bytes());
            bytes.extend_from_slice(&attempt.number.to_le_bytes());
            bytes.extend_from_slice(&crate::parallel::ctx::PROTOCOL.to_le_bytes());
            s.write_all(&bytes).unwrap();
            let mut tail = [0u8; 20];
            let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
            let _ = s.read_exact(&mut tail);
        };
        send_hello(99, mine);
        send_hello(1, AttemptId { epoch: 11, number: 4 });
        send_hello(0, mine);
        // the real rank 1 joins under the same attempt
        let started = Instant::now();
        let client1 = {
            let a = address.clone();
            std::thread::spawn(move || {
                let client = StoreClient::connect(&a, Duration::from_secs(20)).unwrap();
                SocketFabric::connect_classified(&client, &group, 1, 2, "127.0.0.1", Some(Duration::from_secs(60)), None, mine)
            })
        };
        let (f1, _) = client1.join().unwrap().unwrap();
        let (f0, _) = client0.join().unwrap().unwrap();
        assert!(started.elapsed() < Duration::from_secs(20), "a silent stranger held up the real rank: {:?}", started.elapsed());
        f0.send(1, 0, vec![9]).unwrap();
        assert_eq!(f1.recv(0, 0).unwrap(), vec![9u8]);
        drop(silent);
    }

    /// A mesh wait follows the published attempt: while one rank dials a
    /// stale address (its listener closed, the port refused), publishing
    /// the next attempt ends the join as never-joined within about a
    /// second instead of after the whole rendezvous limit — the wait that
    /// used to hang the group.
    #[test]
    fn a_mesh_wait_follows_a_superseding_attempt_within_a_second() {
        let store = TcpStore::serve("127.0.0.1:0").unwrap();
        let address = store.addr().to_string();
        let leader = StoreClient::connect(&address, Duration::from_secs(10)).unwrap();
        let first = AttemptId { epoch: 7, number: 1 };
        leader.set(Rendezvous::attempt_key(), &first.encode(false)).unwrap();
        // a dead listener address for peer rank 0 under the first attempt's group
        let dead_port = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let p = l.local_addr().unwrap().port();
            drop(l);
            p
        };
        leader.set(&format!("fabric/{}/addr/0", first.group("control")), format!("127.0.0.1:{dead_port}").as_bytes()).unwrap();
        let dialler = {
            let a = address.clone();
            std::thread::spawn(move || {
                let client = StoreClient::connect(&a, Duration::from_secs(10)).unwrap();
                let watch_client = StoreClient::connect(&a, Duration::from_secs(10)).unwrap();
                let watch: AttemptWatch = Arc::new(move || match watch_client.get_timeout(Rendezvous::attempt_key(), Duration::ZERO) {
                    Ok(Some(bytes)) => AttemptId::decode(&bytes),
                    _ => None,
                });
                SocketFabric::connect_classified(&client, &first.group("control"), 1, 2, "127.0.0.1", Some(Duration::from_secs(600)), Some(watch), first)
            })
        };
        std::thread::sleep(Duration::from_millis(600));
        // the leader relaunches: close the first attempt, publish the second
        let second = AttemptId { epoch: 7, number: 2 };
        leader.set(Rendezvous::attempt_key(), &first.encode(true)).unwrap();
        leader.set(Rendezvous::attempt_key(), &second.encode(false)).unwrap();
        let started = Instant::now();
        let outcome = dialler.join().unwrap();
        let elapsed = started.elapsed();
        match outcome {
            Err(StartOutcome::NeverJoined(message)) => assert!(message.contains("moved") || message.contains("closed"), "{message}"),
            _ => panic!("expected never-joined after {elapsed:?}"),
        }
        assert!(elapsed < Duration::from_secs(5), "the superseded wait took {elapsed:?}, not about a second");
    }

    #[test]
    fn four_ranks_over_loopback_sockets_run_collectives() {
        let size = 4;
        let store = TcpStore::serve("127.0.0.1:0").unwrap();
        let address = store.addr().to_string();
        let handles: Vec<_> = (0..size)
            .map(|rank| {
                let address = address.clone();
                std::thread::spawn(move || -> CommResult<Vec<f32>> {
                    let client = StoreClient::connect(&address, Duration::from_secs(20))?;
                    let fabric = SocketFabric::connect(&client, "t", rank, size, "127.0.0.1")?;
                    let comm = MeshComm::world(fabric, "socket");
                    let mut v: Vec<f32> = (0..9).map(|i| (rank * 10 + i) as f32).collect();
                    comm.all_reduce(&mut v)?;
                    let mut id = if rank == 0 { b"nccl-unique-id".to_vec() } else { Vec::new() };
                    comm.broadcast_bytes(&mut id, 0)?;
                    assert_eq!(id, b"nccl-unique-id");
                    let pair = comm.split(rank / 2, rank)?;
                    let mut p = [1.0f32];
                    pair.all_reduce(&mut p)?;
                    assert_eq!(p[0], 2.0);
                    comm.barrier()?;
                    Ok(v)
                })
            })
            .collect();
        for handle in handles {
            let v = handle.join().unwrap().unwrap();
            let expected: Vec<f32> = (0..9).map(|i| (0..size).map(|r| (r * 10 + i) as f32).sum()).collect();
            assert_eq!(v, expected);
        }
    }

    /// A named abort cause sent by one socket fabric reaches the other fabric's blocked receivers by name
    /// (the cause frame crosses the socket before the close; a bare disconnect would only say "disconnected").
    #[test]
    fn an_abort_cause_crosses_the_socket() {
        let size = 2;
        let store = TcpStore::serve("127.0.0.1:0").unwrap();
        let address = store.addr().to_string();
        // each rank connects in its own thread: a rank connecting to a lower rank blocks until it accepts
        let handles: Vec<_> = (0..size)
            .map(|rank| {
                let address = address.clone();
                std::thread::spawn(move || -> CommResult<Arc<dyn Fabric>> {
                    let client = StoreClient::connect(&address, Duration::from_secs(20))?;
                    SocketFabric::connect(&client, "abort-cause", rank, size, "127.0.0.1")
                })
            })
            .collect();
        let mut fabrics = Vec::new();
        for h in handles {
            fabrics.push(h.join().unwrap().unwrap());
        }
        let waiting = fabrics[1].clone();
        let handle = std::thread::spawn(move || waiting.recv(0, 0));
        std::thread::sleep(Duration::from_millis(100));
        fabrics[0].abort_with("rank 0: step failed: device lost");
        let err = handle.join().unwrap().unwrap_err();
        assert!(err.contains("rank 0: step failed: device lost"), "{err}");
    }

    #[test]
    fn rendezvous_settings_are_validated() {
        assert!(RendezvousConfig::single_node().validate().is_ok());
        let bad = RendezvousConfig { nnodes: 2, node_rank: 2, master_addr: "a".into(), master_port: 1, attempt: AttemptId { epoch: 0, number: 0 } };
        assert!(bad.validate().is_err());
        let missing = RendezvousConfig { nnodes: 2, node_rank: 1, master_addr: String::new(), master_port: 1, attempt: AttemptId { epoch: 0, number: 0 } };
        assert!(missing.validate().unwrap_err().contains("--master-addr"));
    }

    #[test]
    fn a_connection_of_the_group_is_watched_by_keepalive() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        assert!(!socket2::SockRef::from(&stream).keepalive().unwrap());
        watch_peer(&stream).unwrap();
        assert!(socket2::SockRef::from(&stream).keepalive().unwrap());
    }

    /// A peer byte-for-byte like the build before the hello tail existed: writes
    /// only its 8-byte rank, then reads 12-byte frame heads (channel u32 + length
    /// u64) and the payload — so our tail becomes channel=2, length=magic, and its
    /// reader blocks waiting for ~1.18 GB. Nothing is answered, nothing closed.
    fn behave_like_the_older_build(stream: &mut TcpStream, rank: u64) {
        use std::io::Read as _;
        let mut got = [0u8; 8];
        if stream.read_exact(&mut got).is_err() {
            return;
        }
        let _ = rank;
        loop {
            let mut head = [0u8; 12];
            if stream.read_exact(&mut head).is_err() {
                return;
            }
            let len = u64::from_le_bytes(head[4..12].try_into().unwrap()) as usize;
            let mut buf = vec![0u8; len.min(1 << 20)];
            if stream.read_exact(&mut buf).is_err() {
                return;
            }
        }
    }

    #[test]
    fn hello_tail_distinguishes_an_older_build() {
        let mine = AttemptId { epoch: 9, number: 4 };
        // connector direction: we connect to an older build's acceptor. It reads
        // our rank, adopts the socket, and its reader takes our tail as a frame
        // head (channel = magic, length = epoch low word) and blocks for a
        // payload that never arrives: no tail ever comes back within the
        // hello wait, so the bounded read gives NoAnswer — the dialler
        // retries instead of refusing.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            behave_like_the_older_build(&mut s, 1);
        });
        let mut conn = TcpStream::connect(addr).unwrap();
        let mut hello = (0u64).to_le_bytes().to_vec();
        hello.extend_from_slice(&hello_tail(mine));
        conn.write_all(&hello).unwrap();
        let started = Instant::now();
        assert_eq!(read_hello_tail(&mut conn, mine), HelloReply::NoAnswer, "older acceptor must not answer");
        assert!(started.elapsed() >= HELLO_WAIT && started.elapsed() < HELLO_WAIT + Duration::from_secs(5));
        drop(conn); // the older build's reader now errors out of its frame head
        peer.join().unwrap();
        // member direction: a tail of this attempt answers with its protocol,
        // a tail of another attempt reads as another attempt (closed, never
        // joined), and silence past the hello wait reads as no answer.
        for (attempt, want) in [(mine, HelloReply::Member(crate::parallel::ctx::PROTOCOL)), (AttemptId { epoch: 9, number: 5 }, HelloReply::OtherAttempt)] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let client = std::thread::spawn(move || {
                let mut s = TcpStream::connect(addr).unwrap();
                let mut hello = (1u64).to_le_bytes().to_vec();
                hello.extend_from_slice(&hello_tail(attempt));
                s.write_all(&hello).unwrap();
                std::thread::sleep(Duration::from_millis(200));
            });
            let (mut accepted, _) = listener.accept().unwrap();
            let mut rank = [0u8; 8];
            accepted.read_exact(&mut rank).unwrap();
            assert_eq!(u64::from_le_bytes(rank), 1);
            assert_eq!(read_hello_tail(&mut accepted, mine), want);
            client.join().unwrap();
        }
        // an older build: only the 8 rank bytes, then frames much later (after its
        // load) — the tail read times out and the peer counts as no answer
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(&(1u64).to_le_bytes()).unwrap();
            std::thread::sleep(Duration::from_secs(7));
        });
        let (mut accepted, _) = listener.accept().unwrap();
        let mut rank = [0u8; 8];
        accepted.read_exact(&mut rank).unwrap();
        let started = Instant::now();
        assert_eq!(read_hello_tail(&mut accepted, mine), HelloReply::NoAnswer);
        assert!(started.elapsed() >= HELLO_WAIT, "older peer must be given the hello window");
        client.join().unwrap();
    }
}
