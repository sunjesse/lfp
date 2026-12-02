use std::cell::Cell;
use std::collections::VecDeque;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const N_BLOCKS: usize = 64;
const N_SLOTS: usize = N_BLOCKS * 64;

pub trait FreeListTrait: Send + Sync + 'static {
    fn claim(&self) -> Option<usize>;
    fn free(&self, slot: usize);
}

// first we implement the variation using a mutex.
// perhaps it may be even better to lock each individual block rather
// than the entire array. TODO: add a benchmark for that too.
struct FreeList {
    blocks: Mutex<[u64; N_BLOCKS]>,
}

impl FreeList {
    pub fn new() -> Self {
        Self {
            blocks: Mutex::new([0_u64; N_BLOCKS]),
        }
    }
}

impl FreeListTrait for FreeList {
    fn claim(&self) -> Option<usize> {
        if let Ok(mut blocks) = self.blocks.lock() {
            for (block_idx, block) in blocks.iter_mut().enumerate() {
                if *block != u64::MAX {
                    let i = block.trailing_ones() as usize;
                    *block |= 1 << i;
                    let slot: usize = block_idx * 64 + i;
                    return Some(slot);
                }
            }
        }
        None
    }

    fn free(&self, slot: usize) {
        let i: usize = slot & 63;
        let block_idx: usize = (slot / 64) as usize;

        if let Ok(mut blocks) = self.blocks.lock() {
            blocks[block_idx] &= !(1 << i);
        }
    }
}

// thread local offsets for which block to start
// looping through. to prevent the "thundering herd" problem
// of all threads storming on the first block and doing the CAS loop.

static THREAD_OFFSET: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static START_OFFSET: Cell<usize> = Cell::new(
        THREAD_OFFSET.fetch_add(1, Ordering::Relaxed)
    );
}

#[repr(align(128))]
struct Aligned(AtomicU64);

impl Deref for Aligned {
    type Target = AtomicU64;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

// the lock free variant of it
struct FreeListLockFree {
    blocks: [Aligned; N_BLOCKS],
}

impl FreeListLockFree {
    pub fn new() -> Self {
        Self {
            blocks: std::array::from_fn(|_| Aligned(AtomicU64::new(0))),
        }
    }
}

impl FreeListTrait for FreeListLockFree {
    fn claim(&self) -> Option<usize> {
        let start_offset = START_OFFSET.with(|x| x.get());

        for offset in 0..N_BLOCKS {
            let block_idx = (start_offset + offset) & (N_BLOCKS - 1);
            let ablock = &self.blocks[block_idx];
            let mut block = ablock.load(Ordering::Relaxed);
            loop {
                let i = block.trailing_ones() as usize;
                if i >= 64 {
                    break;
                }

                let new_block = (1 << i) | block;

                match ablock.compare_exchange_weak(
                    block,
                    new_block,
                    Ordering::Acquire, // synchronize with the thread that JUST released this block
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        START_OFFSET.with(|x| x.set(block_idx));
                        return Some(block_idx * 64 + i);
                    }
                    Err(seen) => {
                        block = seen;
                        std::hint::spin_loop();
                    }
                }
            }
        }
        None
    }

    fn free(&self, slot: usize) {
        let i: usize = slot & 63;
        let block_idx: usize = (slot / 64) as usize;
        self.blocks[block_idx].fetch_and(!(1 << i), Ordering::Release);
    }
}

fn profile<T: FreeListTrait>(fl: Arc<T>) {
    let running = Arc::new(AtomicBool::new(true));
    let nthreads: usize = 8;
    let duration = Duration::from_secs(5);

    let start = Instant::now();

    let threads: Vec<_> = (0..nthreads)
        .map(|tid| {
            let free_list = fl.clone();
            let running = running.clone();

            thread::spawn(move || {
                let mut slots: VecDeque<usize> = VecDeque::with_capacity(N_SLOTS / nthreads);
                let mut ops: u64 = 0;

                let mut rngs = (tid as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15);

                while running.load(Ordering::Relaxed) {
                    for _ in 0..1024 {
                        rngs ^= rngs << 13;
                        rngs ^= rngs >> 7;
                        rngs ^= rngs << 17;

                        if (rngs & 1) == 0 && !slots.is_empty() {
                            if let Some(slot) = slots.pop_front() {
                                free_list.free(slot);
                                ops += 1;
                            }
                        } else if let Some(slot) = free_list.claim() {
                            slots.push_back(slot);
                            ops += 1;
                        }
                    }
                }

                while let Some(slot) = slots.pop_front() {
                    free_list.free(slot);
                }

                ops
            })
        })
        .collect();

    thread::sleep(duration);
    running.store(false, Ordering::Relaxed);

    let total_ops: u64 = threads.into_iter().map(|t| t.join().unwrap()).sum();
    let elapsed = start.elapsed().as_secs_f64();

    let ops_per_sec = total_ops as f64 / elapsed;
    println!("total ops - {}", total_ops);
    println!("elapsed - {:?} s", elapsed);
    println!(
        "throughput - {:?} million ops/sec",
        ops_per_sec / 1_000_000.0
    );
}

fn main() {
    let mutex_backed = Arc::new(FreeList::new());
    let lock_free = Arc::new(FreeListLockFree::new());

    println!("[mutex backed stats]");
    profile(mutex_backed);
    println!("[lock free stats]");
    profile(lock_free);
}

/*
some interesting (?) results early on:
in dev mode, with no optimizations, we see:

[mutex backed stats] N = 64
total ops - 5389981
elapsed - 5.008142958 s
throughput - 1.076243438975729 million ops/sec
[lock free stats]
total ops - 36549632
elapsed - 5.006244834 s
throughput - 7.300807933278159 million ops/sec

however, in release mode with opt-level o3, we get:
[mutex backed stats] N = 64
total ops - 56713395
elapsed - 5.001570417 s
throughput - 11.339117571400175 million ops/sec
[lock free stats]
total ops - 47182016
elapsed - 5.00576075 s
throughput - 9.42554355998736 million ops/sec

the mutex implementation's throughput is 11x, and becomes
faster than the lock free.

TODO: look into why! feels kinda unexpected maybe?
- this is due to all threads starting at block 0 in the claim.
- each thread have it start on a different block.
- with o3, it greatly optimizes whats within the mutex scope, compared to the unoptimized
dev mode.


November 30, 2026

[mutex backed stats] N = 64
total ops - 57658395
elapsed - 5.004243667 s
throughput - 11.521899978656656 million ops/sec
[lock free stats]
total ops - 51784370
elapsed - 5.005384625 s
throughput - 10.34573242211132 million ops/sec

better results in lock free when the array of atomicU64 is cache aligned
to 128 bytes.
*/
