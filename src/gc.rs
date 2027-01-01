//! Cycle collector for environments, closures, lists and maps (P0-3).
//!
//! Values are reference counted. A closure stored in the environment it captures
//! (any function defined inside a function), or a list that contains itself, forms a
//! cycle that `Rc` alone never frees. Every container is registered here through a
//! `Weak` handle, and [`collect`] runs CPython-style trial deletion:
//!
//! 1. for every live container, subtract the references held by *other* containers
//!    from its strong count;
//! 2. containers with references left over are held from outside the heap (Rust
//!    locals: the interpreter, the call stack, temporaries) and are roots;
//! 3. everything reachable from a root survives; the rest is garbage and is cleared,
//!    which breaks the cycles so `Rc` frees it.
//!
//! The scheme is conservative: a reference the collector can't see makes its target a
//! root, so it can miss garbage but never frees live data.

use crate::value::{Closure, Env, EnvRef, Key, ListRef, MapRef, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::{Rc, Weak};

const MIN_THRESHOLD: usize = 10_000;

enum Handle {
    Env(Weak<RefCell<Env>>),
    Closure(Weak<Closure>),
    List(Weak<RefCell<Vec<Value>>>),
    Map(Weak<RefCell<BTreeMap<Key, Value>>>),
}

enum Live {
    Env(EnvRef),
    Closure(Rc<Closure>),
    List(ListRef),
    Map(MapRef),
}

/// What a cleared container held; dropped only after the sweep finishes.
#[allow(dead_code)] // the fields are only held so they can be dropped later
enum Garbage {
    Env(Vec<Option<Value>>, Option<EnvRef>),
    List(Vec<Value>),
    Map(BTreeMap<Key, Value>),
}

struct Heap {
    handles: Vec<Handle>,
    /// Containers registered since the last collection.
    allocated: usize,
    threshold: usize,
}

thread_local! {
    static HEAP: RefCell<Heap> = const {
        RefCell::new(Heap {
            handles: Vec::new(),
            allocated: 0,
            threshold: MIN_THRESHOLD,
        })
    };
    /// Set once enough containers were allocated; lets `maybe_collect` (called at
    /// every loop iteration) skip the `HEAP` borrow in the common case.
    static DUE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn register(handle: Handle) {
    HEAP.with(|heap| {
        let mut heap = heap.borrow_mut();
        heap.handles.push(handle);
        heap.allocated += 1;
        if heap.allocated >= heap.threshold {
            DUE.with(|due| due.set(true));
        }
    });
}

pub fn track_env(env: &EnvRef) {
    register(Handle::Env(Rc::downgrade(env)));
}

pub fn track_closure(closure: &Rc<Closure>) {
    register(Handle::Closure(Rc::downgrade(closure)));
}

pub fn track_list(list: &ListRef) {
    register(Handle::List(Rc::downgrade(list)));
}

pub fn track_map(map: &MapRef) {
    register(Handle::Map(Rc::downgrade(map)));
}

/// Collect if enough containers were created since the last run. Called at safe
/// points: function calls and loop iterations.
#[inline]
pub fn maybe_collect() {
    if DUE.with(|due| due.get()) {
        collect();
    }
}

/// Number of registered containers that are still alive.
pub fn live_count() -> usize {
    HEAP.with(|heap| {
        heap.borrow()
            .handles
            .iter()
            .filter(|h| match h {
                Handle::Env(w) => w.strong_count() > 0,
                Handle::Closure(w) => w.strong_count() > 0,
                Handle::List(w) => w.strong_count() > 0,
                Handle::Map(w) => w.strong_count() > 0,
            })
            .count()
    })
}

fn addr<T>(rc: &Rc<T>) -> usize {
    Rc::as_ptr(rc) as *const () as usize
}

fn value_child(v: &Value, out: &mut Vec<usize>) {
    match v {
        Value::Func(c) => out.push(addr(c)),
        Value::List(l) => out.push(addr(l)),
        Value::Map(m) => out.push(addr(m)),
        _ => {}
    }
}

impl Handle {
    fn upgrade(&self) -> Option<Live> {
        Some(match self {
            Handle::Env(w) => Live::Env(w.upgrade()?),
            Handle::Closure(w) => Live::Closure(w.upgrade()?),
            Handle::List(w) => Live::List(w.upgrade()?),
            Handle::Map(w) => Live::Map(w.upgrade()?),
        })
    }
}

impl Live {
    fn addr(&self) -> usize {
        match self {
            Live::Env(r) => addr(r),
            Live::Closure(r) => addr(r),
            Live::List(r) => addr(r),
            Live::Map(r) => addr(r),
        }
    }

    /// Strong references, not counting the one `collect` itself holds.
    fn strong(&self) -> usize {
        let n = match self {
            Live::Env(r) => Rc::strong_count(r),
            Live::Closure(r) => Rc::strong_count(r),
            Live::List(r) => Rc::strong_count(r),
            Live::Map(r) => Rc::strong_count(r),
        };
        n - 1
    }

    fn downgrade(&self) -> Handle {
        match self {
            Live::Env(r) => Handle::Env(Rc::downgrade(r)),
            Live::Closure(r) => Handle::Closure(Rc::downgrade(r)),
            Live::List(r) => Handle::List(Rc::downgrade(r)),
            Live::Map(r) => Handle::Map(Rc::downgrade(r)),
        }
    }

    /// Push the addresses of the containers this one references. Returns `false` if
    /// the container is currently borrowed: then we are not at a safe point and the
    /// collection is abandoned. (`try_borrow_mut` also detects shared borrows.)
    fn children(&self, out: &mut Vec<usize>) -> bool {
        match self {
            Live::Env(r) => {
                let Ok(env) = r.try_borrow_mut() else { return false };
                if let Some(parent) = &env.parent {
                    out.push(addr(parent));
                }
                env.slots.iter().flatten().for_each(|v| value_child(v, out));
            }
            Live::Closure(c) => out.push(addr(&c.env)),
            Live::List(r) => {
                let Ok(items) = r.try_borrow_mut() else { return false };
                items.iter().for_each(|v| value_child(v, out));
            }
            Live::Map(r) => {
                let Ok(entries) = r.try_borrow_mut() else { return false };
                entries.values().for_each(|v| value_child(v, out));
            }
        }
        true
    }

    /// Empty the container, breaking any cycle through it.
    fn clear(&self) -> Option<Garbage> {
        match self {
            Live::Env(r) => {
                let mut env = r.borrow_mut();
                Some(Garbage::Env(std::mem::take(&mut env.slots), env.parent.take()))
            }
            Live::Closure(_) => None,
            Live::List(r) => Some(Garbage::List(std::mem::take(&mut *r.borrow_mut()))),
            Live::Map(r) => Some(Garbage::Map(std::mem::take(&mut *r.borrow_mut()))),
        }
    }
}

fn reregister(live: &[Live], keep: impl Fn(usize) -> bool) {
    let mut survivors: Vec<Handle> = live
        .iter()
        .enumerate()
        .filter(|(i, _)| keep(*i))
        .map(|(_, o)| o.downgrade())
        .collect();
    let count = survivors.len();
    HEAP.with(|heap| {
        let mut heap = heap.borrow_mut();
        survivors.append(&mut heap.handles);
        heap.handles = survivors;
        heap.allocated = 0;
        heap.threshold = MIN_THRESHOLD.max(count * 2);
    });
    DUE.with(|due| due.set(false));
}

/// Run a full collection; returns the number of containers freed.
pub fn collect() -> usize {
    let handles = HEAP.with(|heap| std::mem::take(&mut heap.borrow_mut().handles));
    let live: Vec<Live> = handles.iter().filter_map(Handle::upgrade).collect();
    drop(handles);

    let index: HashMap<usize, usize> = live.iter().enumerate().map(|(i, o)| (o.addr(), i)).collect();

    // 1. external references = strong count - references from other containers
    let mut external: Vec<usize> = live.iter().map(Live::strong).collect();
    let mut kids = Vec::new();
    for object in &live {
        kids.clear();
        if !object.children(&mut kids) {
            reregister(&live, |_| true);
            return 0;
        }
        for k in &kids {
            if let Some(&j) = index.get(k) {
                external[j] = external[j].saturating_sub(1);
            }
        }
    }

    // 2. mark everything reachable from the roots
    let mut marked: Vec<bool> = external.iter().map(|&n| n > 0).collect();
    let mut stack: Vec<usize> = (0..live.len()).filter(|&i| marked[i]).collect();
    while let Some(i) = stack.pop() {
        kids.clear();
        live[i].children(&mut kids);
        for k in &kids {
            if let Some(&j) = index.get(k) {
                if !marked[j] {
                    marked[j] = true;
                    stack.push(j);
                }
            }
        }
    }

    // 3. clear the unreachable containers
    let mut garbage = Vec::new();
    let mut freed = 0;
    for (i, object) in live.iter().enumerate() {
        if !marked[i] {
            freed += 1;
            garbage.extend(object.clear());
        }
    }
    reregister(&live, |i| marked[i]);
    // The cleared contents go first, then our handles: by then every garbage
    // container is empty, so freeing it does not recurse through long chains.
    drop(garbage);
    drop(live);
    freed
}
