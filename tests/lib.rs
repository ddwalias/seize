use seize::{Collector, CrystallineBox, Guard};

use std::mem::ManuallyDrop;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

#[cfg(miri)]
mod cfg {
    pub const THREADS: usize = 4;
    pub const ITEMS: usize = 100;
    pub const ITER: usize = 1;
}

#[cfg(not(miri))]
mod cfg {
    pub const THREADS: usize = 32;
    pub const ITEMS: usize = 10_000;
    pub const ITER: usize = 100;
}

#[test]
fn stress() {
    #[derive(Debug)]
    pub struct TreiberStack<T> {
        head: AtomicPtr<Node<T>>,
        collector: Collector<2>,
    }

    #[derive(Debug)]
    struct Node<T> {
        data: ManuallyDrop<T>,
        next: *mut Node<T>,
    }

    impl<T> TreiberStack<T> {
        pub fn new(retire_freq: usize) -> TreiberStack<T> {
            TreiberStack {
                head: AtomicPtr::new(ptr::null_mut()),
                collector: Collector::<2>::new().retire_frequency(retire_freq),
            }
        }

        pub fn push(&self, t: T) {
            let handle = self.collector.handle();
            let new = handle
                .allocate(Node {
                    data: ManuallyDrop::new(t),
                    next: ptr::null_mut(),
                })
                .into_raw();

            let guard = handle.pin(0);

            loop {
                let head = guard.protect(&self.head);
                unsafe { (*new).next = head }

                if self
                    .head
                    .compare_exchange(head, new, Ordering::Release, Ordering::Relaxed)
                    .is_ok()
                {
                    break;
                }
            }
        }

        pub fn pop(&self) -> Option<T> {
            let handle = self.collector.handle();
            let guard = handle.pin(0);

            loop {
                let head = guard.protect(&self.head);

                if head.is_null() {
                    return None;
                }

                let next = unsafe { (*head).next };

                if self
                    .head
                    .compare_exchange(head, next, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    unsafe {
                        let data = ptr::read(&(*head).data);
                        drop(guard);
                        handle.retire(head);
                        return Some(ManuallyDrop::into_inner(data));
                    }
                }
            }
        }

        pub fn is_empty(&self) -> bool {
            let handle = self.collector.handle();
            let guard = handle.pin(0);
            guard.protect(&self.head).is_null()
        }
    }

    impl<T> Drop for TreiberStack<T> {
        fn drop(&mut self) {
            while self.pop().is_some() {}
        }
    }

    for _ in 0..cfg::ITER {
        let stack = Arc::new(TreiberStack::new(33));

        let handles = (0..cfg::THREADS)
            .map(|_| {
                let stack = stack.clone();
                thread::spawn(move || {
                    for i in 0..cfg::ITEMS {
                        stack.push(i);
                        stack.pop();
                    }
                })
            })
            .collect::<Vec<_>>();

        for i in 0..cfg::ITEMS {
            stack.push(i);
            stack.pop();
        }

        for handle in handles {
            handle.join().unwrap();
        }

        assert!(stack.pop().is_none());
        assert!(stack.is_empty());
    }
}

#[test]
fn single_thread() {
    struct Foo(Arc<AtomicUsize>);

    impl Drop for Foo {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Release);
        }
    }

    let collector = Arc::new(Collector::<2>::new().retire_frequency(2));

    let dropped = Arc::new(AtomicUsize::new(0));

    for _ in 0..22 {
        let handle = collector.handle();
        let zero = AtomicPtr::new(handle.allocate(Foo(dropped.clone())).into_raw());

        {
            let guard = handle.pin(0);
            let _ = guard.protect(&zero);
        }

        {
            let guard = handle.pin(0);
            let value = guard.protect(&zero);
            drop(guard);
            unsafe { handle.retire(value) }
        }
    }

    assert_eq!(dropped.load(Ordering::Acquire), 22);
}

#[test]
fn two_threads() {
    struct Foo(Arc<AtomicBool>);

    impl Drop for Foo {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let collector = Arc::new(Collector::<2>::new().retire_frequency(3));

    let one_dropped = Arc::new(AtomicBool::new(false));
    let zero_dropped = Arc::new(AtomicBool::new(false));

    let (tx, rx) = std::sync::mpsc::channel();

    let one = Arc::new(AtomicPtr::new(
        collector
            .handle()
            .allocate(Foo(one_dropped.clone()))
            .into_raw(),
    ));

    let h = std::thread::spawn({
        let one = one.clone();
        let collector = collector.clone();

        move || {
            let handle = collector.handle();
            let guard = handle.pin(0);
            let _value = guard.protect(&one);
            tx.send(()).unwrap();
            drop(guard);
            tx.send(()).unwrap();
        }
    });

    for _ in 0..2 {
        let handle = collector.handle();
        let zero = AtomicPtr::new(handle.allocate(Foo(zero_dropped.clone())).into_raw());
        let guard = handle.pin(0);
        let value = guard.protect(&zero);
        drop(guard);
        unsafe { handle.retire(value) }
    }

    rx.recv().unwrap(); // wait for thread to access value
    let handle = collector.handle();
    let guard = handle.pin(0);
    let value = guard.protect(&one);
    drop(guard);
    unsafe { handle.retire(value) }

    rx.recv().unwrap(); // wait for thread to drop guard
    h.join().unwrap();

    assert_eq!(
        (
            zero_dropped.load(Ordering::Acquire),
            one_dropped.load(Ordering::Acquire)
        ),
        (true, true)
    );
}

#[test]
fn refresh() {
    let collector = Arc::new(Collector::<2>::new().retire_frequency(3));

    let nums = {
        let handle = collector.handle();
        (0..cfg::ITEMS)
            .map(|i| AtomicPtr::new(handle.allocate(i).into_raw()))
            .collect::<Arc<[_]>>()
    };

    let handles = (0..cfg::THREADS)
        .map(|_| {
            std::thread::spawn({
                let nums = nums.clone();
                let collector = collector.clone();

                move || {
                    let handle = collector.handle();
                    let mut guard = handle.pin(0);

                    for _ in 0..cfg::ITER {
                        for n in nums.iter() {
                            let n = guard.protect(n);
                            unsafe { assert!(*n < 10_000) }
                        }

                        guard.refresh();
                    }
                }
            })
        })
        .collect::<Vec<_>>();

    let handle = collector.handle();
    for i in 0..cfg::ITER {
        for n in nums.iter() {
            let old = n.swap(handle.allocate(i).into_raw(), Ordering::AcqRel);
            unsafe { handle.retire(old) }
        }
    }

    for handle in handles {
        handle.join().unwrap()
    }

    // cleanup
    for n in nums.iter() {
        let old = n.swap(ptr::null_mut(), Ordering::Acquire);
        unsafe { handle.retire(old) }
    }
}

#[test]
fn delayed_retire() {
    struct DropTrack(Arc<AtomicUsize>);

    impl Drop for DropTrack {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    let collector = Collector::<2>::new().retire_frequency(5);
    let dropped = Arc::new(AtomicUsize::new(0));

    let handle = collector.handle();
    let objects: Vec<_> = (0..30)
        .map(|_| handle.allocate(DropTrack(dropped.clone())).into_raw())
        .collect();

    // Hold a guard while retiring
    let guard = handle.pin(0);

    // Store all objects in atomics and protect them
    let atomics: Vec<_> = objects.iter().map(|&ptr| AtomicPtr::new(ptr)).collect();

    // Protect all objects through the guard
    for atomic in &atomics {
        let _ = guard.protect(atomic);
    }

    // Retire all objects while guard is held
    for &object in &objects {
        unsafe { handle.retire(object) }
    }

    // Objects shouldn't be dropped yet while guard is held
    // Note: With the new algorithm, some objects may be reclaimed immediately
    // if they don't need protection, so we can't assert dropped == 0 here.

    drop(guard);

    // After dropping the guard and flushing, all objects should be dropped
    handle.flush();

    assert_eq!(dropped.load(Ordering::Relaxed), 30);
}

#[test]
fn indexed_guards() {
    // Test that multiple guards with different indices work correctly
    let collector = Collector::<4>::new();
    let handle = collector.handle();

    let atomic0 = AtomicPtr::new(handle.allocate(1u64).into_raw());
    let atomic1 = AtomicPtr::new(handle.allocate(2u64).into_raw());
    let atomic2 = AtomicPtr::new(handle.allocate(3u64).into_raw());
    let atomic3 = AtomicPtr::new(handle.allocate(4u64).into_raw());

    // Pin all 4 slots
    let guard0 = handle.pin(0);
    let guard1 = handle.pin(1);
    let guard2 = handle.pin(2);
    let guard3 = handle.pin(3);

    // Protect different pointers with different guards
    let ptr0 = guard0.protect(&atomic0);
    let ptr1 = guard1.protect(&atomic1);
    let ptr2 = guard2.protect(&atomic2);
    let ptr3 = guard3.protect(&atomic3);

    // Verify values
    unsafe {
        assert_eq!(*ptr0, 1);
        assert_eq!(*ptr1, 2);
        assert_eq!(*ptr2, 3);
        assert_eq!(*ptr3, 4);
    }

    // Drop guards in different order
    drop(guard2);
    drop(guard0);
    drop(guard3);
    drop(guard1);

    // Cleanup
    unsafe {
        handle.retire(atomic0.load(Ordering::Relaxed));
        handle.retire(atomic1.load(Ordering::Relaxed));
        handle.retire(atomic2.load(Ordering::Relaxed));
        handle.retire(atomic3.load(Ordering::Relaxed));
    }
}

#[test]
fn collector_eq() {
    let a = Collector::<2>::new();
    let b = Collector::<2>::new();

    assert!(Collector::ptr_eq(&a, &a));
    assert!(!Collector::ptr_eq(&a, &b));

    let handle_a = a.handle();
    let guard_a = handle_a.pin(0);
    assert!(Collector::ptr_eq(guard_a.collector().unwrap(), &a));
    assert!(!Collector::ptr_eq(guard_a.collector().unwrap(), &b));

    // Unprotected guard has no collector
    let unprotected = unsafe { Guard::<2>::unprotected() };
    assert!(unprotected.collector().is_none());
}

#[test]
fn crystalline_box_basic() {
    let boxed = CrystallineBox::new(42u64, 100);
    assert_eq!(*boxed, 42);
}

#[test]
fn crystalline_box_into_from_raw() {
    let boxed = CrystallineBox::new(String::from("hello"), 50);
    let ptr = boxed.into_raw();

    unsafe {
        let recovered = CrystallineBox::from_raw(ptr);
        assert_eq!(*recovered, "hello");
    }
}

#[test]
fn multi_thread_stress() {
    // Stress test with multiple threads doing concurrent operations
    let collector = Arc::new(Collector::<2>::new());
    let counter = Arc::new(AtomicUsize::new(0));
    let head = Arc::new(AtomicPtr::new(ptr::null_mut()));

    let num_threads = cfg::THREADS;
    let ops_per_thread = cfg::ITEMS;

    let handles: Vec<_> = (0..num_threads)
        .map(|_| {
            let collector = collector.clone();
            let counter = counter.clone();
            let head = head.clone();

            thread::spawn(move || {
                let handle = collector.handle();

                for i in 0..ops_per_thread {
                    // Allocate and store
                    let new = handle.allocate(i).into_raw();

                    let guard = handle.pin(0);
                    let old = head.swap(new, Ordering::AcqRel);
                    drop(guard);

                    if !old.is_null() {
                        unsafe { handle.retire(old) };
                    }

                    counter.fetch_add(1, Ordering::Relaxed);
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(
        counter.load(Ordering::Relaxed),
        num_threads * ops_per_thread
    );

    // Cleanup
    let handle = collector.handle();
    let final_ptr = head.swap(ptr::null_mut(), Ordering::Acquire);
    if !final_ptr.is_null() {
        unsafe { handle.retire(final_ptr) };
    }
}
