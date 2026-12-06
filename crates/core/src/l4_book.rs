//! Order-level (L4) limit order book.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap},
};

/// Side of the book.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// Buy orders.
    Bid,
    /// Sell orders.
    Ask,
}

/// A resting order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Order {
    /// Order identifier, unique within the book.
    pub oid: u64,
    /// Side the order rests on.
    pub side: Side,
    /// Limit price.
    pub price: f64,
    /// Remaining size.
    pub size: f64,
}

/// A change the book refused; the book is left as it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BookError {
    /// An order with this identifier already rests in the book.
    #[error("order {0} is already in the book")]
    DuplicateOrder(u64),

    /// No order with this identifier rests in the book.
    #[error("order {0} is not in the book")]
    UnknownOrder(u64),

    /// The order to queue ahead of does not rest at the same side and price.
    #[error("order {oid} cannot be queued ahead of {before}: not at the same side and price")]
    InvalidQueuePosition {
        /// Order being inserted.
        oid: u64,
        /// Order it was to be queued ahead of.
        before: u64,
    },
}

/// Price with the total order of `f64::total_cmp`, usable as a map key.
#[derive(Clone, Copy, Debug)]
struct Price(f64);

impl PartialEq for Price {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Price {}

impl PartialOrd for Price {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Price {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// The orders of one side resting at one price.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    /// Price of the level.
    pub price: f64,
    /// Sum of the remaining sizes of its orders, accumulated in `f64` as orders change.
    pub size: f64,
}

/// Orders at one price, head of the queue first, with the total of those that are open.
#[derive(Clone, Debug, Default)]
struct Queue {
    oids: Vec<u64>,
    open: usize,
    size: f64,
}

impl Queue {
    fn add(&mut self, size: f64) {
        if size > 0.0 {
            self.open += 1;
            self.size += size;
        }
    }

    fn subtract(&mut self, size: f64) {
        if size > 0.0 {
            self.open -= 1;

            // Restarting from zero keeps rounding from outliving the orders that caused it
            self.size = if self.open == 0 {
                0.0
            } else {
                self.size - size
            };
        }
    }
}

/// Every resting order of one instrument, with its queue position.
///
/// Orders at one price form a queue: the head trades first. An order whose size is zero keeps
/// its place in the queue until it is removed, but is not open: it does not count toward the
/// best price or the size of its level.
#[derive(Clone, Debug, Default)]
pub struct L4Book {
    orders: HashMap<u64, Order>,
    bids: BTreeMap<Price, Queue>,
    asks: BTreeMap<Price, Queue>,
}

impl L4Book {
    /// Creates an empty book.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of resting orders.
    #[must_use]
    pub fn len(&self) -> usize {
        self.orders.len()
    }

    /// Returns whether the book holds no order.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.orders.is_empty()
    }

    /// Returns the order with identifier `oid`.
    #[must_use]
    pub fn get(&self, oid: u64) -> Option<&Order> {
        self.orders.get(&oid)
    }

    /// Returns the highest bid or the lowest ask price at which an open order rests.
    #[must_use]
    pub fn best_price(&self, side: Side) -> Option<f64> {
        let open = |(price, queue): (&Price, &Queue)| (queue.open > 0).then_some(price.0);
        match side {
            Side::Bid => self.bids.iter().rev().find_map(open),
            Side::Ask => self.asks.iter().find_map(open),
        }
    }

    /// Iterates the price levels of `side` that hold an open order, from the best price
    /// outwards.
    pub fn levels(&self, side: Side) -> impl Iterator<Item = Level> {
        let (bids, asks) = match side {
            Side::Bid => (Some(self.bids.iter().rev()), None),
            Side::Ask => (None, Some(self.asks.iter())),
        };
        let levels = bids.into_iter().flatten().chain(asks.into_iter().flatten());
        levels
            .filter(|(_, queue)| queue.open > 0)
            .map(|(price, queue)| Level {
                price: price.0,
                size: queue.size,
            })
    }

    /// Iterates the orders of `side`, open or not, from the highest bid or lowest ask price
    /// outwards, and within a price from the head of the queue to its tail.
    pub fn orders(&self, side: Side) -> impl Iterator<Item = &Order> {
        let queues: Box<dyn Iterator<Item = &Queue>> = match side {
            Side::Bid => Box::new(self.bids.values().rev()),
            Side::Ask => Box::new(self.asks.values()),
        };
        queues
            .flat_map(|queue| &queue.oids)
            .filter_map(|oid| self.orders.get(oid))
    }

    /// Adds `order` at the tail of the queue at its price, or immediately ahead of the order
    /// `before`.
    ///
    /// # Errors
    ///
    /// Returns an error if the identifier is already in the book, or `before` does not rest at
    /// the same side and price.
    pub fn insert(&mut self, order: Order, before: Option<u64>) -> Result<(), BookError> {
        if self.orders.contains_key(&order.oid) {
            return Err(BookError::DuplicateOrder(order.oid));
        }
        let levels = self.side_mut(order.side);
        let queue = match before {
            None => {
                let queue = levels.entry(Price(order.price)).or_default();
                queue.oids.push(order.oid);
                queue
            }
            Some(before) => {
                let invalid = BookError::InvalidQueuePosition {
                    oid: order.oid,
                    before,
                };
                let queue = levels.get_mut(&Price(order.price)).ok_or(invalid)?;
                let position = queue.oids.iter().position(|oid| *oid == before);
                queue.oids.insert(position.ok_or(invalid)?, order.oid);
                queue
            }
        };
        queue.add(order.size);
        self.orders.insert(order.oid, order);
        Ok(())
    }

    /// Sets the remaining size of the order `oid`, keeping its queue position.
    ///
    /// # Errors
    ///
    /// Returns an error if the order is not in the book.
    pub fn set_size(&mut self, oid: u64, size: f64) -> Result<(), BookError> {
        let order = self
            .orders
            .get_mut(&oid)
            .ok_or(BookError::UnknownOrder(oid))?;
        let (side, price, previous) = (order.side, order.price, order.size);
        order.size = size;
        if let Some(queue) = self.side_mut(side).get_mut(&Price(price)) {
            queue.subtract(previous);
            queue.add(size);
        }
        Ok(())
    }

    /// Removes and returns the order `oid`.
    ///
    /// # Errors
    ///
    /// Returns an error if the order is not in the book.
    pub fn remove(&mut self, oid: u64) -> Result<Order, BookError> {
        let order = self
            .orders
            .remove(&oid)
            .ok_or(BookError::UnknownOrder(oid))?;
        let levels = self.side_mut(order.side);
        if let Some(queue) = levels.get_mut(&Price(order.price)) {
            queue.subtract(order.size);
            queue.oids.retain(|queued| *queued != oid);
            if queue.oids.is_empty() {
                levels.remove(&Price(order.price));
            }
        }
        Ok(order)
    }

    fn side_mut(&mut self, side: Side) -> &mut BTreeMap<Price, Queue> {
        match side {
            Side::Bid => &mut self.bids,
            Side::Ask => &mut self.asks,
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};

    use super::*;

    const fn order(oid: u64, side: Side, price: f64, size: f64) -> Order {
        Order {
            oid,
            side,
            price,
            size,
        }
    }

    fn oids(book: &L4Book, side: Side) -> Vec<u64> {
        book.orders(side).map(|order| order.oid).collect()
    }

    fn levels(book: &L4Book, side: Side) -> Vec<(f64, f64)> {
        book.levels(side)
            .map(|level| (level.price, level.size))
            .collect()
    }

    #[fixture]
    fn book() -> L4Book {
        let mut book = L4Book::new();
        for (oid, side, price) in [
            (1, Side::Bid, 100.0),
            (2, Side::Bid, 101.0),
            (3, Side::Bid, 100.0),
            (4, Side::Ask, 103.0),
            (5, Side::Ask, 102.0),
            (6, Side::Ask, 103.0),
        ] {
            book.insert(order(oid, side, price, 1.0), None).unwrap();
        }
        book
    }

    #[rstest]
    fn test_orders_run_from_best_price_then_queue_order(book: L4Book) {
        assert_eq!(oids(&book, Side::Bid), [2, 1, 3]);
        assert_eq!(oids(&book, Side::Ask), [5, 4, 6]);
        assert_eq!(book.best_price(Side::Bid), Some(101.0));
        assert_eq!(book.best_price(Side::Ask), Some(102.0));
        assert_eq!(book.len(), 6);
    }

    #[rstest]
    fn test_empty_book_has_no_best_price() {
        let book = L4Book::new();

        assert!(book.is_empty());
        assert_eq!(book.best_price(Side::Bid), None);
        assert_eq!(oids(&book, Side::Ask), [0_u64; 0]);
    }

    #[rstest]
    fn test_insert_before_queues_ahead_of_the_named_order(mut book: L4Book) {
        book.insert(order(7, Side::Bid, 100.0, 2.0), Some(3))
            .unwrap();
        book.insert(order(8, Side::Bid, 100.0, 2.0), Some(1))
            .unwrap();

        assert_eq!(oids(&book, Side::Bid), [2, 8, 1, 7, 3]);
    }

    #[rstest]
    #[case(order(1, Side::Ask, 105.0, 1.0), None, BookError::DuplicateOrder(1))]
    #[case(
        order(7, Side::Bid, 100.0, 1.0),
        Some(2),
        BookError::InvalidQueuePosition { oid: 7, before: 2 }
    )]
    #[case(
        order(7, Side::Bid, 99.0, 1.0),
        Some(1),
        BookError::InvalidQueuePosition { oid: 7, before: 1 }
    )]
    #[case(
        order(7, Side::Ask, 103.0, 1.0),
        Some(9),
        BookError::InvalidQueuePosition { oid: 7, before: 9 }
    )]
    fn test_refused_insert_leaves_the_book_unchanged(
        mut book: L4Book,
        #[case] refused: Order,
        #[case] before: Option<u64>,
        #[case] expected: BookError,
    ) {
        let result = book.insert(refused, before);

        assert_eq!(result, Err(expected));
        assert_eq!(oids(&book, Side::Bid), [2, 1, 3]);
        assert_eq!(oids(&book, Side::Ask), [5, 4, 6]);
        assert_eq!(book.get(1), Some(&order(1, Side::Bid, 100.0, 1.0)));
        assert_eq!(book.best_price(Side::Bid), Some(101.0));
        assert_eq!(levels(&book, Side::Bid), [(101.0, 1.0), (100.0, 2.0)]);
        assert_eq!(levels(&book, Side::Ask), [(102.0, 1.0), (103.0, 2.0)]);
    }

    #[rstest]
    fn test_set_size_keeps_the_queue_position(mut book: L4Book) {
        book.set_size(1, 0.25).unwrap();

        assert_eq!(book.get(1), Some(&order(1, Side::Bid, 100.0, 0.25)));
        assert_eq!(oids(&book, Side::Bid), [2, 1, 3]);
    }

    #[rstest]
    fn test_remove_drops_the_order_and_an_emptied_level(mut book: L4Book) {
        let removed = book.remove(2).unwrap();
        book.remove(4).unwrap();

        assert_eq!(removed, order(2, Side::Bid, 101.0, 1.0));
        assert_eq!(oids(&book, Side::Bid), [1, 3]);
        assert_eq!(oids(&book, Side::Ask), [5, 6]);
        assert_eq!(book.best_price(Side::Bid), Some(100.0));
        assert_eq!(book.get(2), None);
    }

    #[rstest]
    fn test_levels_run_from_best_price_with_summed_sizes(mut book: L4Book) {
        book.insert(order(7, Side::Bid, 100.0, 0.5), Some(1))
            .unwrap();
        book.set_size(3, 0.25).unwrap();
        book.remove(6).unwrap();

        assert_eq!(levels(&book, Side::Bid), [(101.0, 1.0), (100.0, 1.75)]);
        assert_eq!(levels(&book, Side::Ask), [(102.0, 1.0), (103.0, 1.0)]);
    }

    #[rstest]
    fn test_order_at_size_zero_is_queued_but_not_open(mut book: L4Book) {
        book.set_size(2, 0.0).unwrap();
        book.set_size(4, 0.0).unwrap();
        book.insert(order(7, Side::Ask, 101.5, 0.0), None).unwrap();

        assert_eq!(book.best_price(Side::Bid), Some(100.0));
        assert_eq!(book.best_price(Side::Ask), Some(102.0));
        assert_eq!(levels(&book, Side::Bid), [(100.0, 2.0)]);
        assert_eq!(levels(&book, Side::Ask), [(102.0, 1.0), (103.0, 1.0)]);
        assert_eq!(oids(&book, Side::Bid), [2, 1, 3]);
        assert_eq!(oids(&book, Side::Ask), [7, 5, 4, 6]);
        assert_eq!(book.len(), 7);
    }

    #[rstest]
    fn test_removing_an_order_at_size_zero_changes_no_level(mut book: L4Book) {
        book.set_size(2, 0.0).unwrap();
        book.set_size(1, 0.0).unwrap();

        book.remove(2).unwrap();
        book.remove(1).unwrap();

        assert_eq!(book.best_price(Side::Bid), Some(100.0));
        assert_eq!(levels(&book, Side::Bid), [(100.0, 1.0)]);
        assert_eq!(oids(&book, Side::Bid), [3]);
    }

    #[rstest]
    fn test_side_without_an_open_order_has_no_best_price(mut book: L4Book) {
        for oid in [1, 2, 3] {
            book.set_size(oid, 0.0).unwrap();
        }

        assert_eq!(book.best_price(Side::Bid), None);
        assert_eq!(levels(&book, Side::Bid), []);
        assert_eq!(book.best_price(Side::Ask), Some(102.0));
    }

    #[rstest]
    fn test_level_size_restarts_once_no_order_is_open() {
        let mut book = L4Book::new();
        book.insert(order(1, Side::Bid, 100.0, 0.1), None).unwrap();
        book.insert(order(2, Side::Bid, 100.0, 0.2), None).unwrap();

        book.set_size(1, 0.0).unwrap();
        let rounded = levels(&book, Side::Bid);
        book.set_size(2, 0.0).unwrap();
        book.set_size(1, 0.3).unwrap();

        // 0.1 + 0.2 - 0.1 in f64
        assert_eq!(rounded, [(100.0, 0.200_000_000_000_000_04)]);
        assert_eq!(levels(&book, Side::Bid), [(100.0, 0.3)]);
    }

    #[rstest]
    fn test_unknown_order_is_refused(mut book: L4Book) {
        assert_eq!(book.set_size(9, 1.0), Err(BookError::UnknownOrder(9)));
        assert_eq!(book.remove(9), Err(BookError::UnknownOrder(9)));
        assert_eq!(book.len(), 6);
    }
}
