<!-- Copyright 2026 Foxlight Foundation -->

# TLS link flush backport

This is the crates.io `zenoh-link-tls` 1.9.0 source archive, SHA-256
`e6f6b308ae2599f9c1344fbcd3418b2c3a3a9fe287ec39501ba834168493ba37`, with one
upstream commit applied. `upstream-provenance.json` records the original member
hashes, the source commit of the release and the commit that was applied. The
workspace uses it through `[patch.crates-io]`; it is excluded from workspace
membership so upstream development targets do not become Skulk targets.

## What was wrong

Every data-plane link is TLS. The released link writes a batch with `write_all`
and returns without flushing. tokio-rustls encrypts what it is given and passes
the socket as much as the socket takes; when the socket is full, the rest stays
in its buffer until the stream is flushed or written again. Zenoh's transmit
loop then waits for the next batch, so on an otherwise idle link the next write
is its keep-alive, a quarter of the lease after the last batch: 2.5 s with the
defaults (10 s lease, four keep-alives). The peer receives the end of the
message only then.

It was measured between two machines with Zenoh alone: on a new connection the
first 574 KB messages arrived 2.5 s after they were sent, and a packet capture
showed the sender holding the last 15 KB for that time. A full socket is the
normal case for the first large transfers on a new connection; a slow path
should show it as well, which was not measured. Nothing is lost; the message
is late.

The released link also lets the receive task and the transmit task call into
one rustls connection at the same time, which rustls does not support.

## What is applied

Upstream commit `169d9182cb4d2b947741226370ab9b9ac5cc60d9` (eclipse-zenoh/zenoh
pull request 2910), as far as it touches this crate's source:

- the stream is split into a read half and a write half, each behind its own
  lock, so a read and a write never enter rustls together;
- `write_all` flushes before it returns;
- `close` sends `close_notify` before the TCP shutdown, and the destructor that
  shut the socket down is gone.

The commit's hunks applied to the 1.9.0 file with line offsets only: 1.9.0
predates the io_uring imports that surround the first hunk upstream. The
commit's test, `src/concurrent_io_tests.rs`, came with it.

No Zenoh release through 1.10.2 contains the commit. Remove this backport when
the workspace moves to a release that does: delete this directory, the
`[patch.crates-io]` entry, the workspace `exclude` entry and the direct
dependency in `rust/networking/Cargo.toml`, and keep `src/flush_tests.rs`'s
behavior covered by upstream's own tests or by a Skulk one.

## Local changes

- `src/flush_tests.rs` is ours. It writes while nobody reads until the socket is
  full, stops the writer, and requires that the peer can read every chunk whose
  `write_all` returned. It fails without the flush and passes with it.
- `src/concurrent_io_tests.rs` ends with three lines of ours that register that
  test as a child module, so it can use upstream's TLS configuration unchanged.
- `Cargo.toml` excludes the reserved provenance files from repackaging and
  names the tokio features the tests need, which upstream takes from its
  workspace. It keeps the `zenoh-runtime` dependency that the upstream commit
  removes. Nothing uses it any more; keeping it means the production lock
  changes only by this package's source.

Run the tests with:

```sh
cargo test --locked --manifest-path rust/vendor/zenoh-link-tls/Cargo.toml --lib
```

## Why it is a direct dependency

The networking crate declares this backport as a direct path dependency although
only zenoh uses it. Maturin does not discover registry overrides when collecting
source dependencies; the direct declaration makes the bindings' source archive
self-contained without changing resolved features or other dependency versions.
`Cargo.toml.orig` and `.cargo_vcs_info.json` remain in Git for provenance and
are excluded from repackaging because Cargo regenerates these reserved files.
CI extracts the real bindings source archive, resolves it with the production
lock, and compares this backport's Rust source and provenance files.

## Compatibility

The bytes of a Zenoh message on the link do not change. A closing link now sends
a TLS `close_notify` alert first; a peer on the released link reads that as an
orderly end of stream, where it used to see the connection end without one.
Original copyright and license notices remain in the upstream files.
