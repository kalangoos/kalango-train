//! Fila limitada que **nunca bloqueia quem produz**: se encher, descarta os itens mais antigos e conta o descarte.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

struct Inner<T> {
    q: VecDeque<(T, usize)>,
    weight: usize,
    closed: bool,
}

pub struct BoundedQueue<T> {
    inner: Mutex<Inner<T>>,
    cv: Condvar,
    cap: usize,
    dropped: AtomicU64,
    inflight: AtomicUsize,
    /// Items that came in, and items that left (dropped ones too).
    pushed: AtomicU64,
    left: AtomicU64,
}

impl<T> BoundedQueue<T> {
    pub fn new(cap: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                q: VecDeque::new(),
                weight: 0,
                closed: false,
            }),
            cv: Condvar::new(),
            cap: cap.max(1),
            dropped: AtomicU64::new(0),
            inflight: AtomicUsize::new(0),
            pushed: AtomicU64::new(0),
            left: AtomicU64::new(0),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner<T>> {
        // um pânico de outro thread não pode derrubar a ingestão
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Insere com o peso dado (nº de spans). Devolve o peso descartado para abrir espaço. Nunca bloqueia.
    pub fn push(&self, item: T, weight: usize) -> usize {
        self.push_evicting(item, weight).0
    }

    /// [`Self::push`] that also hands back what was dropped (looked at, and freed, outside the lock).
    pub fn push_evicting(&self, item: T, weight: usize) -> (usize, Vec<T>) {
        let mut g = self.lock();
        let mut dropped = 0;
        let mut evicted = Vec::new();
        while g.weight + weight > self.cap {
            match g.q.pop_front() {
                Some((old, w)) => {
                    evicted.push(old);
                    g.weight -= w;
                    dropped += w;
                }
                None => break,
            }
        }
        g.weight += weight;
        g.q.push_back((item, weight));
        self.pushed.fetch_add(1, Ordering::Relaxed);
        self.left.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        drop(g);
        if dropped > 0 {
            self.dropped.fetch_add(dropped as u64, Ordering::Relaxed);
        }
        self.cv.notify_one();
        (dropped, evicted)
    }

    /// Espera até `timeout` por itens e devolve até `max_weight` de peso (pelo menos um item se houver).
    pub fn pop_batch(&self, max_weight: usize, timeout: Duration) -> Vec<T> {
        let mut g = self.lock();
        if g.q.is_empty() && !g.closed {
            g = self
                .cv
                .wait_timeout(g, timeout)
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        }
        let mut out = Vec::new();
        let mut w = 0;
        while let Some((_, iw)) = g.q.front() {
            if !out.is_empty() && w + iw > max_weight {
                break;
            }
            let (item, iw) = g.q.pop_front().expect("front existe");
            g.weight -= iw;
            w += iw;
            out.push(item);
        }
        self.left.fetch_add(out.len() as u64, Ordering::Relaxed);
        if !out.is_empty() {
            // ainda sob o lock: não há instante em que o lote saiu da fila e não conta como em andamento
            self.inflight.fetch_add(1, Ordering::AcqRel);
        }
        out
    }

    /// Chamado pelo consumidor quando terminou de gravar o lote devolvido por `pop_batch`.
    pub fn finish(&self) {
        self.inflight.fetch_sub(1, Ordering::AcqRel);
    }

    /// Where the queue is now. Once [`Self::reached`] says so, everything that was in it at this moment has left.
    pub fn mark(&self) -> u64 {
        let _g = self.lock();
        self.pushed.load(Ordering::Relaxed)
    }

    pub fn reached(&self, mark: u64) -> bool {
        let _g = self.lock();
        self.left.load(Ordering::Relaxed) >= mark
    }

    /// Fila vazia e nenhum lote em gravação.
    pub fn is_idle(&self) -> bool {
        let g = self.lock();
        g.q.is_empty() && self.inflight.load(Ordering::Acquire) == 0
    }

    pub fn close(&self) {
        self.lock().closed = true;
        self.cv.notify_all();
    }

    pub fn is_closed(&self) -> bool {
        self.lock().closed
    }

    pub fn is_empty(&self) -> bool {
        self.lock().q.is_empty()
    }

    pub fn weight(&self) -> usize {
        self.lock().weight
    }

    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_oldest_and_counts_without_blocking() {
        let q = BoundedQueue::new(10);
        for i in 0..5 {
            assert_eq!(q.push(i, 4), if i >= 2 { 4 } else { 0 });
        }
        assert_eq!(q.dropped(), 12);
        let got = q.pop_batch(100, Duration::from_millis(1));
        assert_eq!(got, vec![3, 4]); // 0,1,2 foram descartados (os mais antigos)
        assert!(q.is_empty());
    }

    #[test]
    fn oversized_item_still_enters_alone() {
        let q = BoundedQueue::new(5);
        q.push("a", 3);
        assert_eq!(q.push("grande", 50), 3);
        assert_eq!(q.pop_batch(1, Duration::ZERO), vec!["grande"]);
    }

    #[test]
    fn pop_respects_weight_budget_and_times_out() {
        let q = BoundedQueue::new(100);
        for i in 0..6 {
            q.push(i, 10);
        }
        assert_eq!(q.pop_batch(25, Duration::ZERO), vec![0, 1]);
        assert_eq!(q.pop_batch(25, Duration::ZERO).len(), 2);
        let t = std::time::Instant::now();
        let e: BoundedQueue<u8> = BoundedQueue::new(1);
        assert!(e.pop_batch(1, Duration::from_millis(30)).is_empty());
        assert!(t.elapsed() >= Duration::from_millis(25));
    }
}
