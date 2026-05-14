//! On-disk format for the IVF index, shared by `build_index` and `server`.
//!
//! Layout
//! ------
//! ```text
//! +-- Header (256 bytes, 64-byte aligned)
//! |     absolute byte offsets to each section
//! +-- Centroids: i16[DIMS * n_cells], column-major (dim d, centroid c)
//! +-- CellOffsets: u32[n_cells + 1]   // cumulative vector counts
//! +-- CellData: per-cell, all DIMS i16 slices of n_c each, contiguous.
//! |     Cell c's data starts at DIMS * cell_offsets[c] * 2 bytes into this section.
//! +-- Labels: bitmap, (n_vectors + 7) / 8 bytes, in cell-sorted order.
//! ```
//!
//! Quantization: `q = clip(round(x * scale[d]), -128, 127)`.
//! Centroids stored as i16 because they are means of i8 values and tend to fall
//! well within i16 range; keeps more precision than dropping back to i8.

use bytemuck::{Pod, Zeroable};

pub const MAGIC: [u8; 8] = *b"RINHA02J";
pub const VERSION: u32 = 1;
pub const DIMS: usize = 14;
pub const DEFAULT_N_CELLS: usize = 4096;
pub const HEADER_BYTES: usize = 256;

#[repr(C, align(64))]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Header {
    pub magic: [u8; 8],
    pub version: u32,
    pub n_vectors: u32,
    pub n_cells: u32,
    pub dims: u32,
    pub centroids_offset: u64,
    pub cell_offsets_offset: u64,
    pub cell_data_offset: u64,
    pub labels_offset: u64,
    pub total_size: u64,
    pub scale: [f32; DIMS],
    pub _reserved: [u8; HEADER_BYTES
        - 8
        - 4 * 4
        - 8 * 5
        - 4 * DIMS],
}

const _: () = assert!(core::mem::size_of::<Header>() == HEADER_BYTES);

impl Header {
    pub fn new(n_vectors: u32, n_cells: u32, scale: [f32; DIMS]) -> Self {
        let centroids_offset = HEADER_BYTES as u64;
        let centroids_bytes = (n_cells as u64) * (DIMS as u64) * 2;
        let cell_offsets_offset = centroids_offset + centroids_bytes;
        let cell_offsets_bytes = (n_cells as u64 + 1) * 4;
        let cell_data_offset = cell_offsets_offset + cell_offsets_bytes;
        let cell_data_bytes = (n_vectors as u64) * (DIMS as u64) * 2;
        let labels_offset = cell_data_offset + cell_data_bytes;
        let labels_bytes = ((n_vectors as u64) + 7) / 8;
        let total_size = labels_offset + labels_bytes;

        let mut reserved = [0u8; HEADER_BYTES - 8 - 4 * 4 - 8 * 5 - 4 * DIMS];
        // Zeroable default; just keeping the struct literal explicit.
        let _ = &mut reserved;

        Self {
            magic: MAGIC,
            version: VERSION,
            n_vectors,
            n_cells,
            dims: DIMS as u32,
            centroids_offset,
            cell_offsets_offset,
            cell_data_offset,
            labels_offset,
            total_size,
            scale,
            _reserved: reserved,
        }
    }
}

/// Borrowed view over a memory-mapped (or in-memory) index file.
pub struct IndexView<'a> {
    pub header: &'a Header,
    pub centroids: &'a [i16],
    pub cell_offsets: &'a [u32],
    pub cell_data: &'a [i16],
    pub labels: &'a [u8],
}

impl<'a> IndexView<'a> {
    pub fn from_bytes(buf: &'a [u8]) -> Result<Self, &'static str> {
        if buf.len() < HEADER_BYTES {
            return Err("buffer smaller than header");
        }
        let header: &Header = bytemuck::from_bytes(&buf[..HEADER_BYTES]);
        if header.magic != MAGIC {
            return Err("bad magic");
        }
        if header.version != VERSION {
            return Err("bad version");
        }
        if header.dims as usize != DIMS {
            return Err("dims mismatch");
        }
        if buf.len() as u64 != header.total_size {
            return Err("buffer size != header.total_size");
        }

        let centroids_bytes =
            (header.n_cells as usize) * DIMS * core::mem::size_of::<i16>();
        let centroids: &[i16] = bytemuck::cast_slice(
            &buf[header.centroids_offset as usize
                ..header.centroids_offset as usize + centroids_bytes],
        );

        let cell_offsets_bytes = (header.n_cells as usize + 1) * 4;
        let cell_offsets: &[u32] = bytemuck::cast_slice(
            &buf[header.cell_offsets_offset as usize
                ..header.cell_offsets_offset as usize + cell_offsets_bytes],
        );

        let cell_data_bytes = (header.n_vectors as usize) * DIMS * 2;
        let cell_data_u: &[u8] = &buf[header.cell_data_offset as usize
            ..header.cell_data_offset as usize + cell_data_bytes];
        let cell_data: &[i16] = bytemuck::cast_slice(cell_data_u);

        let labels_bytes = ((header.n_vectors as usize) + 7) / 8;
        let labels: &[u8] = &buf[header.labels_offset as usize
            ..header.labels_offset as usize + labels_bytes];

        Ok(Self {
            header,
            centroids,
            cell_offsets,
            cell_data,
            labels,
        })
    }

    /// Returns the i16 slice for dim `d` within cell `c`.
    /// Each slice has length `cell_offsets[c+1] - cell_offsets[c]`.
    #[inline]
    pub fn cell_dim(&self, c: usize, d: usize) -> &'a [i16] {
        let start = self.cell_offsets[c] as usize;
        let end = self.cell_offsets[c + 1] as usize;
        let n = end - start;
        let base = (start * DIMS) + d * n;
        &self.cell_data[base..base + n]
    }

    /// Returns the fraud label (true = fraud) for the global record index `i`
    /// (where i runs in cell-sorted order).
    #[inline]
    pub fn label(&self, i: usize) -> bool {
        (self.labels[i >> 3] >> (i & 7)) & 1 != 0
    }

    /// Returns the i16 slice of centroid values for dim `d` (length n_cells).
    #[inline]
    pub fn centroids_dim(&self, d: usize) -> &'a [i16] {
        let n = self.header.n_cells as usize;
        &self.centroids[d * n..(d + 1) * n]
    }
}
