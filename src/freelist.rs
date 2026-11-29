use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

// the lock free variant of it
struct FreeListLockFree {
    blocks: [AtomicU64; N_BLOCKS],
}

impl FreeListLockFree {
    pub fn new() -> Self {
        Self {
            blocks: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

impl FreeListTrait for FreeListLockFree {
    fn claim(&self) -> Option<usize> {
        for (block_idx, ablock) in self.blocks.iter().enumerate() {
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
                        return Some(block_idx * 64 + i);
                    }
                    Err(seen) => block = seen,
                }
            }
        }
        None
    }

    fn free(&self, slot: usize) {
        let i: usize = slot & 63;
        let block_idx: usize = (slot / 64) as usize;
        self.blocks[block_idx].fetch_add(!(1 << i), Ordering::Release);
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

[mutex backed stats]
total ops - 5389981
elapsed - 5.008142958 s
throughput - 1.076243438975729 million ops/sec
[lock free stats]
total ops - 36549632
elapsed - 5.006244834 s
throughput - 7.300807933278159 million ops/sec

however, in release mode with opt-level o3, we get:
[mutex backed stats]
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
*/
