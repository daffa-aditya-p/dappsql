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
}

#[derive(Debug, Clone)]
pub struct BPlusTree<K, V> {
    order: usize,
    root: usize,
    nodes: Vec<Node<K, V>>,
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
            len: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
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

    pub fn insert(&mut self, key: K, value: V) {
        if let Some((separator, new_child)) = self.insert_recursive(self.root, key, value) {
            let old_root = self.root;
            let new_root = self.nodes.len();
            self.nodes.push(Node::Internal {
                keys: vec![separator],
                children: vec![old_root, new_child],
            });
            self.root = new_root;
        }
    }

    pub fn delete(&mut self, key: &K, value: Option<&V>) -> bool {
        let leaf_id = self.find_leaf_id(key);
        let mut removed = false;
        if let Node::Leaf { keys, values, .. } = &mut self.nodes[leaf_id] {
            if let Ok(idx) = keys.binary_search(key) {
                match value {
                    Some(target) => {
                        let before = values[idx].len();
                        values[idx].retain(|current| current != target);
                        removed = values[idx].len() != before;
                        if values[idx].is_empty() {
                            keys.remove(idx);
                            values.remove(idx);
                        }
                    }
                    None => {
                        self.len = self.len.saturating_sub(values[idx].len());
                        keys.remove(idx);
                        values.remove(idx);
                        removed = true;
                    }
                }
            }
        }
        if removed {
            self.rebuild_internal_levels();
        }
        removed
    }

    pub fn range_scan(&self, low: Bound<&K>, high: Bound<&K>) -> Vec<(K, V)> {
        let mut out = Vec::new();
        let start_leaf = match low {
            Bound::Included(key) | Bound::Excluded(key) => self.find_leaf_id(key),
            Bound::Unbounded => self.leftmost_leaf(),
        };
        let mut current = Some(start_leaf);
        while let Some(node_id) = current {
            match &self.nodes[node_id] {
                Node::Leaf {
                    keys, values, next, ..
                } => {
                    for (key, values_for_key) in keys.iter().zip(values.iter()) {
                        if !within_low(key, &low) {
                            continue;
                        }
                        if !within_high(key, &high) {
                            return out;
                        }
                        for value in values_for_key {
                            out.push((key.clone(), value.clone()));
                        }
                    }
                    current = *next;
                }
                _ => unreachable!("range scan only walks leaf chain"),
            }
        }
        out
    }

    pub fn bulk_load(&mut self, sorted_pairs: &[(K, V)]) {
        for (key, value) in sorted_pairs.iter().cloned() {
            self.insert(key, value);
        }
    }

    fn insert_recursive(&mut self, node_id: usize, key: K, value: V) -> Option<(K, usize)> {
        let prospective_new_node_id = self.nodes.len();
        match &mut self.nodes[node_id] {
            Node::Leaf {
                keys, values, next, ..
            } => match keys.binary_search(&key) {
                Ok(idx) => {
                    values[idx].push(value);
                    self.len += 1;
                    None
                }
                Err(idx) => {
                    keys.insert(idx, key.clone());
                    values.insert(idx, vec![value]);
                    self.len += 1;
                    if keys.len() > self.order {
                        let split_at = keys.len() / 2;
                        let right_keys = keys.split_off(split_at);
                        let right_values = values.split_off(split_at);
                        let right_first = right_keys[0].clone();
                        let new_leaf_id = prospective_new_node_id;
                        let old_next = *next;
                        *next = Some(new_leaf_id);
                        self.nodes.push(Node::Leaf {
                            keys: right_keys,
                            values: right_values,
                            prev: Some(node_id),
                            next: old_next,
                        });
                        if let Some(next_id) = old_next {
                            if let Node::Leaf { prev, .. } = &mut self.nodes[next_id] {
                                *prev = Some(new_leaf_id);
                            }
                        }
                        return Some((right_first, new_leaf_id));
                    }
                    None
                }
            },
            Node::Internal { .. } => {
                let child_id = match &self.nodes[node_id] {
                    Node::Internal { keys, children } => {
                        let child_pos = keys.partition_point(|existing| key >= *existing);
                        children[child_pos]
                    }
                    Node::Leaf { .. } => unreachable!(),
                };
                if let Some((separator, new_child)) = self.insert_recursive(child_id, key, value) {
                    if let Node::Internal { keys, children } = &mut self.nodes[node_id] {
                        let insert_at = keys.partition_point(|existing| separator > *existing);
                        keys.insert(insert_at, separator);
                        children.insert(insert_at + 1, new_child);
                        if keys.len() > self.order {
                            let median = keys.len() / 2;
                            let separator = keys[median].clone();
                            let right_keys = keys.split_off(median + 1);
                            let right_children = children.split_off(median + 1);
                            keys.pop();
                            let new_internal_id = self.nodes.len();
                            self.nodes.push(Node::Internal {
                                keys: right_keys,
                                children: right_children,
                            });
                            return Some((separator, new_internal_id));
                        }
                    }
                }
                None
            }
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
            }
        }
    }

    fn leftmost_leaf(&self) -> usize {
        let mut node_id = self.root;
        loop {
            match &self.nodes[node_id] {
                Node::Leaf { .. } => return node_id,
                Node::Internal { children, .. } => node_id = children[0],
            }
        }
    }

    fn flatten_pairs(&self) -> Vec<(K, V)> {
        let mut out = Vec::new();
        let mut current = Some(self.leftmost_leaf());
        while let Some(node_id) = current {
            match &self.nodes[node_id] {
                Node::Leaf {
                    keys, values, next, ..
                } => {
                    for (key, values_for_key) in keys.iter().zip(values.iter()) {
                        for value in values_for_key {
                            out.push((key.clone(), value.clone()));
                        }
                    }
                    current = *next;
                }
                _ => unreachable!(),
            }
        }
        out
    }

    fn rebuild_internal_levels(&mut self) {
        let pairs = self.flatten_pairs();
        let order = self.order;
        self.nodes.clear();
        self.nodes.push(Node::Leaf {
            keys: Vec::new(),
            values: Vec::new(),
            prev: None,
            next: None,
        });
        self.root = 0;
        self.len = 0;
        for (key, value) in pairs {
            self.insert(key, value);
        }
        self.order = order;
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
}

fn within_low<K: Ord>(key: &K, low: &Bound<&K>) -> bool {
    match low {
        Bound::Included(value) => key >= *value,
        Bound::Excluded(value) => key > *value,
        Bound::Unbounded => true,
    }
}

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
        let mut tree = BPlusTree::new(3).unwrap();
        tree.bulk_load(&[(1, "a"), (2, "b"), (3, "c"), (4, "d"), (5, "e")]);
        tree.insert(3, "c2");
        assert_eq!(tree.lookup(&3).unwrap().len(), 2);
        let scan = tree.range_scan(Bound::Included(&2), Bound::Excluded(&5));
        assert_eq!(scan.len(), 4);
        assert!(tree.delete(&3, Some(&"c2")));
        assert_eq!(tree.lookup(&3).unwrap().len(), 1);
    }
}
