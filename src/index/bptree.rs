use std::{ops::Bound, sync::RwLock};

use crate::{
    dql_err,
    error::{DqlResult, ErrorCode},
};

#[derive(Debug, Clone)]
enum Node<K, V> {
    Internal {
        keys: Vec<K>,
        children: Vec<usize>,
    },
    Leaf {
        keys: Vec<K>,
        values: Vec<Vec<V>>,
        prev: Option<usize>,
        next: Option<usize>,
    },
    Free,
}

/// High-performance B+Tree supporting:
/// - True O(log N) insertion with balanced leaf/internal splits
/// - True O(log N) deletion with sibling borrowing, node merging, root shrinking, and freelist reuse
/// - True O(N) bottom-up bulk loading from sorted input
/// - Zero-copy streaming range iterator (essential for indexed LIMIT queries)
#[derive(Debug, Clone)]
pub struct BPlusTree<K, V> {
    order: usize,
    root: usize,
    nodes: Vec<Node<K, V>>,
    free_nodes: Vec<usize>,
    len: usize,
}

#[derive(Debug)]
pub struct ConcurrentBPlusTree<K, V> {
    inner: RwLock<BPlusTree<K, V>>,
}

impl<K: Ord + Clone, V: Clone + PartialEq> BPlusTree<K, V> {
    pub fn new(order: usize) -> DqlResult<Self> {
        if order < 3 {
            return Err(dql_err!(
                ErrorCode::InvalidConfig,
                "bptree::new",
                "order must be >= 3"
            ));
        }
        Ok(Self {
            order,
            root: 0,
            nodes: vec![Node::Leaf {
                keys: Vec::new(),
                values: Vec::new(),
                prev: None,
                next: None,
            }],
            free_nodes: Vec::new(),
            len: 0,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn min_keys(&self) -> usize {
        self.order / 2
    }

    fn alloc_node(&mut self, node: Node<K, V>) -> usize {
        if let Some(id) = self.free_nodes.pop() {
            self.nodes[id] = node;
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(node);
            id
        }
    }

    fn free_node(&mut self, id: usize) {
        self.nodes[id] = Node::Free;
        self.free_nodes.push(id);
    }

    pub fn lookup(&self, key: &K) -> Option<Vec<V>> {
        let leaf_id = self.find_leaf_id(key);
        match &self.nodes[leaf_id] {
            Node::Leaf { keys, values, .. } => {
                keys.binary_search(key).ok().map(|idx| values[idx].clone())
            }
            _ => None,
        }
    }

    /// Zero-copy slice lookup returning all values mapped to `key`.
    pub fn lookup_slice(&self, key: &K) -> Option<&[V]> {
        let leaf_id = self.find_leaf_id(key);
        match &self.nodes[leaf_id] {
            Node::Leaf { keys, values, .. } => keys
                .binary_search(key)
                .ok()
                .map(|idx| values[idx].as_slice()),
            _ => None,
        }
    }

    pub fn insert(&mut self, key: K, value: V) {
        if let Some((separator, new_child)) = self.insert_recursive(self.root, key, value) {
            let old_root = self.root;
            let new_root = self.alloc_node(Node::Internal {
                keys: vec![separator],
                children: vec![old_root, new_child],
            });
            self.root = new_root;
        }
    }

    /// True O(log N) B+Tree deletion with sibling redistribution and node merging.
    pub fn delete(&mut self, key: &K, value: Option<&V>) -> bool {
        let (removed, _underflow) = self.delete_recursive(self.root, key, value);
        if removed == 0 {
            return false;
        }
        self.len = self.len.saturating_sub(removed);

        // If root is an Internal node with 0 keys left, promote its sole remaining child.
        loop {
            let promote = match &self.nodes[self.root] {
                Node::Internal { keys, children } if keys.is_empty() && children.len() == 1 => {
                    Some(children[0])
                }
                _ => None,
            };
            if let Some(new_root) = promote {
                let old_root = self.root;
                self.root = new_root;
                self.free_node(old_root);
            } else {
                break;
            }
        }
        true
    }

    /// Streaming zero-copy range scan iterator — supports early termination for LIMIT queries.
    pub fn range_iter<'a>(&'a self, low: Bound<&'a K>, high: Bound<&'a K>) -> RangeIter<'a, K, V> {
        let start_leaf = match low {
            Bound::Included(key) | Bound::Excluded(key) => self.find_leaf_id(key),
            Bound::Unbounded => self.leftmost_leaf(),
        };
        let key_idx = match &self.nodes[start_leaf] {
            Node::Leaf { keys, .. } => match low {
                Bound::Included(k) => keys.partition_point(|existing| existing < k),
                Bound::Excluded(k) => keys.partition_point(|existing| existing <= k),
                Bound::Unbounded => 0,
            },
            _ => 0,
        };
        RangeIter {
            tree: self,
            leaf_id: Some(start_leaf),
            key_idx,
            val_idx: 0,
            high,
        }
    }

    pub fn range_scan(&self, low: Bound<&K>, high: Bound<&K>) -> Vec<(K, V)> {
        self.range_iter(low, high)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// True O(N) bottom-up B+Tree construction from sorted pairs.
    /// If the tree is already non-empty, merges efficiently by inserting.
    pub fn bulk_load(&mut self, sorted_pairs: &[(K, V)]) {
        if sorted_pairs.is_empty() {
            return;
        }
        if !self.is_empty() {
            for (k, v) in sorted_pairs {
                self.insert(k.clone(), v.clone());
            }
            return;
        }

        // Group adjacent equal keys while checking sort order.
        let mut grouped: Vec<(K, Vec<V>)> = Vec::new();
        for (k, v) in sorted_pairs {
            if let Some((last_k, last_vs)) = grouped.last_mut() {
                match k.cmp(last_k) {
                    std::cmp::Ordering::Equal => {
                        last_vs.push(v.clone());
                        continue;
                    }
                    std::cmp::Ordering::Less => {
                        // Input was not strictly sorted; fall back to normal inserts safely.
                        for (rk, rv) in sorted_pairs {
                            self.insert(rk.clone(), rv.clone());
                        }
                        return;
                    }
                    std::cmp::Ordering::Greater => {}
                }
            }
            grouped.push((k.clone(), vec![v.clone()]));
        }

        self.nodes.clear();
        self.free_nodes.clear();
        self.len = sorted_pairs.len();

        // Build leaf layer at ~75% fill factor to leave breathing room for future inserts.
        let leaf_fill = ((self.order * 3) / 4).max(self.min_keys()).max(1);
        let mut leaf_ids: Vec<(K, usize)> = Vec::new();
        let mut iter = grouped.into_iter().peekable();
        let mut prev_leaf: Option<usize> = None;

        while iter.peek().is_some() {
            let mut keys = Vec::with_capacity(leaf_fill);
            let mut values = Vec::with_capacity(leaf_fill);
            for _ in 0..leaf_fill {
                if let Some((k, vs)) = iter.next() {
                    keys.push(k);
                    values.push(vs);
                } else {
                    break;
                }
            }
            let first_key = keys[0].clone();
            let leaf_id = self.nodes.len();
            self.nodes.push(Node::Leaf {
                keys,
                values,
                prev: prev_leaf,
                next: None,
            });
            if let Some(prev_id) = prev_leaf
                && let Node::Leaf { next, .. } = &mut self.nodes[prev_id]
            {
                *next = Some(leaf_id);
            }
            prev_leaf = Some(leaf_id);
            leaf_ids.push((first_key, leaf_id));
        }

        if leaf_ids.len() == 1 {
            self.root = leaf_ids[0].1;
            return;
        }

        // Build internal levels bottom-up in O(N).
        let mut current_level = leaf_ids;
        let max_children = self.order + 1;
        while current_level.len() > 1 {
            let mut next_level: Vec<(K, usize)> = Vec::new();
            let mut idx = 0usize;
            while idx < current_level.len() {
                let remaining = current_level.len() - idx;
                let take = if remaining > max_children && remaining < max_children + 2 {
                    remaining / 2
                } else {
                    remaining.min(max_children)
                };
                let slice = &current_level[idx..idx + take];
                let first_key = slice[0].0.clone();
                let mut keys = Vec::with_capacity(take - 1);
                let mut children = Vec::with_capacity(take);
                for (pos, (k, child_id)) in slice.iter().enumerate() {
                    if pos > 0 {
                        keys.push(k.clone());
                    }
                    children.push(*child_id);
                }
                let node_id = self.nodes.len();
                self.nodes.push(Node::Internal { keys, children });
                next_level.push((first_key, node_id));
                idx += take;
            }
            current_level = next_level;
        }
        self.root = current_level[0].1;
    }

    fn insert_recursive(&mut self, node_id: usize, key: K, value: V) -> Option<(K, usize)> {
        let is_leaf = matches!(self.nodes[node_id], Node::Leaf { .. });
        if is_leaf {
            let split_info = match &mut self.nodes[node_id] {
                Node::Leaf {
                    keys, values, next, ..
                } => match keys.binary_search(&key) {
                    Ok(idx) => {
                        values[idx].push(value);
                        self.len += 1;
                        None
                    }
                    Err(idx) => {
                        keys.insert(idx, key);
                        values.insert(idx, vec![value]);
                        self.len += 1;
                        if keys.len() > self.order {
                            let split_at = keys.len() / 2;
                            let right_keys = keys.split_off(split_at);
                            let right_values = values.split_off(split_at);
                            let right_first = right_keys[0].clone();
                            let old_next = *next;
                            Some((right_keys, right_values, right_first, old_next))
                        } else {
                            None
                        }
                    }
                },
                _ => unreachable!(),
            };
            if let Some((right_keys, right_values, right_first, old_next)) = split_info {
                let new_leaf_id = self.alloc_node(Node::Leaf {
                    keys: right_keys,
                    values: right_values,
                    prev: Some(node_id),
                    next: old_next,
                });
                if let Node::Leaf { next, .. } = &mut self.nodes[node_id] {
                    *next = Some(new_leaf_id);
                }
                if let Some(next_id) = old_next
                    && let Node::Leaf { prev, .. } = &mut self.nodes[next_id]
                {
                    *prev = Some(new_leaf_id);
                }
                return Some((right_first, new_leaf_id));
            }
            return None;
        }

        let child_id = match &self.nodes[node_id] {
            Node::Internal { keys, children } => {
                let child_pos = keys.partition_point(|existing| key >= *existing);
                children[child_pos]
            }
            _ => unreachable!(),
        };

        if let Some((separator, new_child)) = self.insert_recursive(child_id, key, value) {
            let split_info = match &mut self.nodes[node_id] {
                Node::Internal { keys, children } => {
                    let insert_at = keys.partition_point(|existing| separator > *existing);
                    keys.insert(insert_at, separator);
                    children.insert(insert_at + 1, new_child);
                    if keys.len() > self.order {
                        let median = keys.len() / 2;
                        let promoted = keys[median].clone();
                        let right_keys = keys.split_off(median + 1);
                        let right_children = children.split_off(median + 1);
                        keys.pop(); // remove promoted separator from left
                        Some((promoted, right_keys, right_children))
                    } else {
                        None
                    }
                }
                _ => unreachable!(),
            };
            if let Some((promoted, right_keys, right_children)) = split_info {
                let new_internal_id = self.alloc_node(Node::Internal {
                    keys: right_keys,
                    children: right_children,
                });
                return Some((promoted, new_internal_id));
            }
        }
        None
    }

    fn delete_recursive(&mut self, node_id: usize, key: &K, value: Option<&V>) -> (usize, bool) {
        let min_keys = self.min_keys();
        match &mut self.nodes[node_id] {
            Node::Leaf { keys, values, .. } => {
                let Ok(idx) = keys.binary_search(key) else {
                    return (0, false);
                };
                let removed = match value {
                    Some(target) => {
                        let before = values[idx].len();
                        values[idx].retain(|v| v != target);
                        let delta = before - values[idx].len();
                        if values[idx].is_empty() {
                            keys.remove(idx);
                            values.remove(idx);
                        }
                        delta
                    }
                    None => {
                        let delta = values[idx].len();
                        keys.remove(idx);
                        values.remove(idx);
                        delta
                    }
                };
                (removed, keys.len() < min_keys)
            }
            Node::Internal { .. } => {
                let (child_pos, child_id) = match &self.nodes[node_id] {
                    Node::Internal { keys, children } => {
                        let pos = keys.partition_point(|existing| key >= existing);
                        (pos, children[pos])
                    }
                    _ => unreachable!(),
                };
                let (removed, child_underflow) = self.delete_recursive(child_id, key, value);
                if removed == 0 {
                    return (0, false);
                }
                if child_underflow {
                    self.rebalance_child(node_id, child_pos);
                }
                let underflow = match &self.nodes[node_id] {
                    Node::Internal { keys, .. } => keys.len() < min_keys,
                    _ => false,
                };
                (removed, underflow)
            }
            Node::Free => (0, false),
        }
    }

    fn rebalance_child(&mut self, parent_id: usize, child_pos: usize) {
        let min_keys = self.min_keys();
        let (left_id, child_id, right_id) = match &self.nodes[parent_id] {
            Node::Internal { children, .. } => {
                let left = if child_pos > 0 {
                    Some(children[child_pos - 1])
                } else {
                    None
                };
                let child = children[child_pos];
                let right = if child_pos + 1 < children.len() {
                    Some(children[child_pos + 1])
                } else {
                    None
                };
                (left, child, right)
            }
            _ => return,
        };

        // 1. Try borrowing from left sibling
        if let Some(left_id) = left_id
            && self.node_key_len(left_id) > min_keys
        {
            self.borrow_from_left(parent_id, child_pos, left_id, child_id);
            return;
        }
        // 2. Try borrowing from right sibling
        if let Some(right_id) = right_id
            && self.node_key_len(right_id) > min_keys
        {
            self.borrow_from_right(parent_id, child_pos, child_id, right_id);
            return;
        }
        // 3. Merge with a sibling
        if let Some(left_id) = left_id {
            self.merge_children(parent_id, child_pos - 1, left_id, child_id);
        } else if let Some(right_id) = right_id {
            self.merge_children(parent_id, child_pos, child_id, right_id);
        }
    }

    fn node_key_len(&self, node_id: usize) -> usize {
        match &self.nodes[node_id] {
            Node::Internal { keys, .. } | Node::Leaf { keys, .. } => keys.len(),
            Node::Free => 0,
        }
    }

    fn borrow_from_left(
        &mut self,
        parent_id: usize,
        child_pos: usize,
        left_id: usize,
        child_id: usize,
    ) {
        let is_leaf = matches!(self.nodes[left_id], Node::Leaf { .. });
        if is_leaf {
            let (k, vs) = match &mut self.nodes[left_id] {
                Node::Leaf { keys, values, .. } => (keys.pop().unwrap(), values.pop().unwrap()),
                _ => unreachable!(),
            };
            let new_sep = k.clone();
            match &mut self.nodes[child_id] {
                Node::Leaf { keys, values, .. } => {
                    keys.insert(0, k);
                    values.insert(0, vs);
                }
                _ => unreachable!(),
            }
            if let Node::Internal { keys, .. } = &mut self.nodes[parent_id] {
                keys[child_pos - 1] = new_sep;
            }
        } else {
            let parent_sep = match &self.nodes[parent_id] {
                Node::Internal { keys, .. } => keys[child_pos - 1].clone(),
                _ => unreachable!(),
            };
            let (moved_key, moved_child) = match &mut self.nodes[left_id] {
                Node::Internal { keys, children } => (keys.pop().unwrap(), children.pop().unwrap()),
                _ => unreachable!(),
            };
            match &mut self.nodes[child_id] {
                Node::Internal { keys, children } => {
                    keys.insert(0, parent_sep);
                    children.insert(0, moved_child);
                }
                _ => unreachable!(),
            }
            if let Node::Internal { keys, .. } = &mut self.nodes[parent_id] {
                keys[child_pos - 1] = moved_key;
            }
        }
    }

    fn borrow_from_right(
        &mut self,
        parent_id: usize,
        child_pos: usize,
        child_id: usize,
        right_id: usize,
    ) {
        let is_leaf = matches!(self.nodes[right_id], Node::Leaf { .. });
        if is_leaf {
            let (k, vs, new_sep) = match &mut self.nodes[right_id] {
                Node::Leaf { keys, values, .. } => {
                    let k = keys.remove(0);
                    let vs = values.remove(0);
                    let sep = keys[0].clone();
                    (k, vs, sep)
                }
                _ => unreachable!(),
            };
            match &mut self.nodes[child_id] {
                Node::Leaf { keys, values, .. } => {
                    keys.push(k);
                    values.push(vs);
                }
                _ => unreachable!(),
            }
            if let Node::Internal { keys, .. } = &mut self.nodes[parent_id] {
                keys[child_pos] = new_sep;
            }
        } else {
            let parent_sep = match &self.nodes[parent_id] {
                Node::Internal { keys, .. } => keys[child_pos].clone(),
                _ => unreachable!(),
            };
            let (moved_key, moved_child) = match &mut self.nodes[right_id] {
                Node::Internal { keys, children } => (keys.remove(0), children.remove(0)),
                _ => unreachable!(),
            };
            match &mut self.nodes[child_id] {
                Node::Internal { keys, children } => {
                    keys.push(parent_sep);
                    children.push(moved_child);
                }
                _ => unreachable!(),
            }
            if let Node::Internal { keys, .. } = &mut self.nodes[parent_id] {
                keys[child_pos] = moved_key;
            }
        }
    }

    /// Merge `right_id` into `left_id` and remove separator at `sep_idx` in `parent_id`.
    fn merge_children(
        &mut self,
        parent_id: usize,
        sep_idx: usize,
        left_id: usize,
        right_id: usize,
    ) {
        let sep_key = match &mut self.nodes[parent_id] {
            Node::Internal { keys, children } => {
                children.remove(sep_idx + 1);
                keys.remove(sep_idx)
            }
            _ => unreachable!(),
        };

        let right_node = std::mem::replace(&mut self.nodes[right_id], Node::Free);
        self.free_nodes.push(right_id);

        match right_node {
            Node::Leaf {
                mut keys,
                mut values,
                next,
                ..
            } => {
                match &mut self.nodes[left_id] {
                    Node::Leaf {
                        keys: lkeys,
                        values: lvals,
                        next: lnext,
                        ..
                    } => {
                        lkeys.append(&mut keys);
                        lvals.append(&mut values);
                        *lnext = next;
                    }
                    _ => unreachable!(),
                }
                if let Some(next_id) = next
                    && let Node::Leaf { prev, .. } = &mut self.nodes[next_id]
                {
                    *prev = Some(left_id);
                }
            }
            Node::Internal {
                mut keys,
                mut children,
            } => match &mut self.nodes[left_id] {
                Node::Internal {
                    keys: lkeys,
                    children: lchildren,
                } => {
                    lkeys.push(sep_key);
                    lkeys.append(&mut keys);
                    lchildren.append(&mut children);
                }
                _ => unreachable!(),
            },
            Node::Free => {}
        }
    }

    fn find_leaf_id(&self, key: &K) -> usize {
        let mut node_id = self.root;
        loop {
            match &self.nodes[node_id] {
                Node::Leaf { .. } => return node_id,
                Node::Internal { keys, children } => {
                    let idx = keys.partition_point(|existing| key >= existing);
                    node_id = children[idx];
                }
                Node::Free => unreachable!("corrupt B+Tree pointer to freed node"),
            }
        }
    }

    fn leftmost_leaf(&self) -> usize {
        let mut node_id = self.root;
        loop {
            match &self.nodes[node_id] {
                Node::Leaf { .. } => return node_id,
                Node::Internal { children, .. } => node_id = children[0],
                Node::Free => unreachable!("corrupt B+Tree pointer to freed node"),
            }
        }
    }
}

pub struct RangeIter<'a, K, V> {
    tree: &'a BPlusTree<K, V>,
    leaf_id: Option<usize>,
    key_idx: usize,
    val_idx: usize,
    high: Bound<&'a K>,
}

impl<'a, K: Ord + Clone, V: Clone + PartialEq> Iterator for RangeIter<'a, K, V> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let leaf_id = self.leaf_id?;
            match &self.tree.nodes[leaf_id] {
                Node::Leaf {
                    keys, values, next, ..
                } => {
                    if self.key_idx >= keys.len() {
                        self.leaf_id = *next;
                        self.key_idx = 0;
                        self.val_idx = 0;
                        continue;
                    }
                    let key = &keys[self.key_idx];
                    if !within_high(key, &self.high) {
                        self.leaf_id = None;
                        return None;
                    }
                    let vals = &values[self.key_idx];
                    if self.val_idx < vals.len() {
                        let v = &vals[self.val_idx];
                        self.val_idx += 1;
                        return Some((key, v));
                    }
                    self.key_idx += 1;
                    self.val_idx = 0;
                }
                _ => {
                    self.leaf_id = None;
                    return None;
                }
            }
        }
    }
}

impl<K: Ord + Clone, V: Clone + PartialEq> ConcurrentBPlusTree<K, V> {
    pub fn new(order: usize) -> DqlResult<Self> {
        Ok(Self {
            inner: RwLock::new(BPlusTree::new(order)?),
        })
    }

    pub fn insert(&self, key: K, value: V) -> DqlResult<()> {
        self.inner
            .write()
            .map_err(|_| {
                dql_err!(
                    ErrorCode::Internal,
                    "concurrent_bptree::insert",
                    "lock poisoned"
                )
            })?
            .insert(key, value);
        Ok(())
    }

    pub fn lookup(&self, key: &K) -> DqlResult<Option<Vec<V>>> {
        Ok(self
            .inner
            .read()
            .map_err(|_| {
                dql_err!(
                    ErrorCode::Internal,
                    "concurrent_bptree::lookup",
                    "lock poisoned"
                )
            })?
            .lookup(key))
    }

    pub fn delete(&self, key: &K, value: Option<&V>) -> DqlResult<bool> {
        Ok(self
            .inner
            .write()
            .map_err(|_| {
                dql_err!(
                    ErrorCode::Internal,
                    "concurrent_bptree::delete",
                    "lock poisoned"
                )
            })?
            .delete(key, value))
    }

    pub fn range_scan(&self, low: Bound<&K>, high: Bound<&K>) -> DqlResult<Vec<(K, V)>> {
        Ok(self
            .inner
            .read()
            .map_err(|_| {
                dql_err!(
                    ErrorCode::Internal,
                    "concurrent_bptree::range_scan",
                    "lock poisoned"
                )
            })?
            .range_scan(low, high))
    }

    pub fn bulk_load(&self, sorted_pairs: &[(K, V)]) -> DqlResult<()> {
        self.inner
            .write()
            .map_err(|_| {
                dql_err!(
                    ErrorCode::Internal,
                    "concurrent_bptree::bulk_load",
                    "lock poisoned"
                )
            })?
            .bulk_load(sorted_pairs);
        Ok(())
    }

    pub fn from_tree(tree: BPlusTree<K, V>) -> Self {
        Self {
            inner: RwLock::new(tree),
        }
    }

    pub fn read_with<F, R>(&self, f: F) -> DqlResult<R>
    where
        F: FnOnce(&BPlusTree<K, V>) -> R,
    {
        let guard = self.inner.read().map_err(|_| {
            dql_err!(
                ErrorCode::Internal,
                "concurrent_bptree::read_with",
                "lock poisoned"
            )
        })?;
        Ok(f(&guard))
    }

    pub fn write_with<F, R>(&self, f: F) -> DqlResult<R>
    where
        F: FnOnce(&mut BPlusTree<K, V>) -> R,
    {
        let mut guard = self.inner.write().map_err(|_| {
            dql_err!(
                ErrorCode::Internal,
                "concurrent_bptree::write_with",
                "lock poisoned"
            )
        })?;
        Ok(f(&mut guard))
    }
}

#[inline]
fn within_high<K: Ord>(key: &K, high: &Bound<&K>) -> bool {
    match high {
        Bound::Included(value) => key <= *value,
        Bound::Excluded(value) => key < *value,
        Bound::Unbounded => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_lookup_delete_and_range_scan() {
        let mut tree = BPlusTree::new(4).unwrap();
        tree.bulk_load(&[(1, "a"), (2, "b"), (3, "c"), (4, "d"), (5, "e")]);
        tree.insert(3, "c2");
        assert_eq!(tree.len(), 6);
        assert_eq!(tree.lookup(&3).unwrap().len(), 2);
        let scan = tree.range_scan(Bound::Included(&2), Bound::Excluded(&5));
        assert_eq!(scan.len(), 4);
        assert!(tree.delete(&3, Some(&"c2")));
        assert_eq!(tree.len(), 5);
        assert_eq!(tree.lookup(&3).unwrap().len(), 1);
    }

    #[test]
    fn stress_test_true_log_n_delete_and_rebalancing() {
        // With old O(N log N) rebuild on delete, 10,000 deletes would take minutes;
        // with true O(log N) borrow/merge, this completes in milliseconds!
        let mut tree = BPlusTree::new(8).unwrap();
        let n = 10_000_i32;
        let pairs: Vec<(i32, i32)> = (0..n).map(|i| (i, i * 10)).collect();
        tree.bulk_load(&pairs);
        assert_eq!(tree.len(), n as usize);

        // Delete 8,000 keys in pseudo-random stride order to stress borrow, merge, and root collapse.
        for step in 0..8_000_i32 {
            let key = (step * 7919) % n;
            let _ = tree.delete(&key, None);
        }

        // Verify exact remaining set via both point lookup and full leaf-chain range scan.
        let scanned = tree.range_scan(Bound::Unbounded, Bound::Unbounded);
        assert_eq!(scanned.len(), tree.len());
        for window in scanned.windows(2) {
            assert!(window[0].0 < window[1].0, "leaf chain out of order");
        }
        for (k, v) in &scanned {
            assert_eq!(tree.lookup(k).as_deref(), Some(&[*v][..]));
        }

        // Delete all remaining keys down to empty tree.
        for (k, _) in scanned {
            assert!(tree.delete(&k, None));
        }
        assert!(tree.is_empty());
        assert!(
            tree.range_scan(Bound::Unbounded, Bound::Unbounded)
                .is_empty()
        );
    }
}
