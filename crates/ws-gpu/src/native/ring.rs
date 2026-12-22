//! Host-to-device upload through a ring of pinned staging buffers (lever 84).
//!
//! Pageable memory cannot be copied asynchronously, so a large upload is cut into chunks, each chunk is copied
//! into a pinned staging slot and handed to the device with an asynchronous copy, and the host moves on to
//! fill the next slot while the previous chunk is in flight. A slot is only refilled after the copy that last used
//! it has completed. The scheduling is independent of any driver, so it is written against [`Engine`] and tested
//! with a model whose copies happen *late*, which exposes any slot reused too early.

use crate::Result;

pub trait Engine {
    /// Number of staging slots and their size in bytes.
    fn slots(&self) -> usize;
    fn slot_bytes(&self) -> usize;
    /// Copies `bytes` into the host side of `slot`.
    fn fill(&mut self, slot: usize, bytes: &[u8]);
    /// Starts an asynchronous copy of the first `len` bytes of `slot` to device offset `dst`.
    fn start(&mut self, slot: usize, dst: usize, len: usize) -> Result<()>;
    /// Blocks until the copy last started from `slot` has completed.
    fn wait(&mut self, slot: usize) -> Result<()>;
}

/// Uploads `data` to device offset 0 through the ring, returning once every copy has completed.
pub fn upload<E: Engine>(engine: &mut E, data: &[u8]) -> Result<()> {
    let (slots, size) = (engine.slots().max(1), engine.slot_bytes().max(1));
    let mut busy = vec![false; slots];
    let (mut off, mut n) = (0usize, 0usize);
    while off < data.len() {
        let slot = n % slots;
        if busy[slot] {
            engine.wait(slot)?;
            busy[slot] = false;
        }
        let len = size.min(data.len() - off);
        engine.fill(slot, &data[off..off + len]);
        engine.start(slot, off, len)?;
        busy[slot] = true;
        off += len;
        n += 1;
    }
    for (slot, b) in busy.iter().enumerate() {
        if *b {
            engine.wait(slot)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device whose copies complete only when waited on: the bytes are read from the slot at that moment, so a
    /// slot refilled before its wait corrupts the result.
    struct Model {
        slots: Vec<Vec<u8>>,
        pending: Vec<Option<(usize, usize)>>,
        device: Vec<u8>,
        starts: usize,
        max_in_flight: usize,
    }

    impl Model {
        fn new(slots: usize, size: usize, device: usize) -> Model {
            Model {
                slots: vec![vec![0; size]; slots],
                pending: vec![None; slots],
                device: vec![0; device],
                starts: 0,
                max_in_flight: 0,
            }
        }
    }

    impl Engine for Model {
        fn slots(&self) -> usize {
            self.slots.len()
        }
        fn slot_bytes(&self) -> usize {
            self.slots[0].len()
        }
        fn fill(&mut self, slot: usize, bytes: &[u8]) {
            assert!(
                self.pending[slot].is_none(),
                "slot {slot} refilled while its copy was still in flight"
            );
            self.slots[slot][..bytes.len()].copy_from_slice(bytes);
        }
        fn start(&mut self, slot: usize, dst: usize, len: usize) -> Result<()> {
            self.pending[slot] = Some((dst, len));
            self.starts += 1;
            self.max_in_flight = self
                .max_in_flight
                .max(self.pending.iter().flatten().count());
            Ok(())
        }
        fn wait(&mut self, slot: usize) -> Result<()> {
            if let Some((dst, len)) = self.pending[slot].take() {
                let src = self.slots[slot][..len].to_vec();
                self.device[dst..dst + len].copy_from_slice(&src);
            }
            Ok(())
        }
    }

    #[test]
    fn every_size_arrives_intact_and_slots_are_never_reused_early() {
        for slots in [1usize, 2, 3, 4] {
            for size in [1usize, 7, 64] {
                for len in [0usize, 1, 6, 7, 8, 63, 64, 65, 200, 1000] {
                    let data: Vec<u8> = (0..len).map(|i| (i * 31 + 5) as u8).collect();
                    let mut m = Model::new(slots, size, len);
                    upload(&mut m, &data).unwrap();
                    assert_eq!(m.device, data, "slots {slots} size {size} len {len}");
                    assert!(
                        m.pending.iter().all(|p| p.is_none()),
                        "a copy was left unfinished"
                    );
                    assert_eq!(m.starts, len.div_ceil(size));
                }
            }
        }
    }

    #[test]
    fn more_than_one_copy_is_in_flight_when_there_are_several_slots() {
        let data = vec![9u8; 640];
        let mut m = Model::new(3, 64, 640);
        upload(&mut m, &data).unwrap();
        assert_eq!(m.max_in_flight, 3);
        let mut one = Model::new(1, 64, 640);
        upload(&mut one, &data).unwrap();
        assert_eq!(one.max_in_flight, 1);
    }

    #[test]
    fn a_failing_start_is_reported() {
        struct Bad(Model);
        impl Engine for Bad {
            fn slots(&self) -> usize {
                2
            }
            fn slot_bytes(&self) -> usize {
                4
            }
            fn fill(&mut self, s: usize, b: &[u8]) {
                self.0.fill(s, b)
            }
            fn start(&mut self, _: usize, _: usize, _: usize) -> Result<()> {
                Err(crate::Error::Device("boom".into()))
            }
            fn wait(&mut self, s: usize) -> Result<()> {
                self.0.wait(s)
            }
        }
        assert!(upload(&mut Bad(Model::new(2, 4, 16)), &[1; 16]).is_err());
    }
}
