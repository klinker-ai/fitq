//! Minimal mmap safetensors shard reader: header JSON, raw tensor bytes and
//! little-endian typed views. Follows the container alignment rules only as
//! far as reading requires; writing/padding is out of scope.

use std::collections::HashMap;
use std::path::Path;

use memmap2::Mmap;

use crate::dtype::DType;

pub struct Shard {
    _mmap: Mmap,
    /// Absolute offset of the data buffer inside the mapping.
    data: usize,
    /// safetensors tensor name -> (dtype, element count, absolute byte offset).
    tensors: HashMap<String, (DType, usize, usize)>,
}

impl Shard {
    pub fn open(path: &Path) -> Result<Shard, String> {
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mmap =
            unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap {}: {e}", path.display()))?;
        if mmap.len() < 8 {
            return Err(format!(
                "{}: file too small for a safetensors header",
                path.display()
            ));
        }
        let header_len = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
        let data = 8 + header_len;
        if data > mmap.len() {
            return Err(format!(
                "{}: header length exceeds file size",
                path.display()
            ));
        }
        let header: serde_json::Value = crate::nodup::from_slice_no_dup(&mmap[8..data])
            .map_err(|e| format!("{}: invalid safetensors header JSON: {e}", path.display()))?;
        let mut tensors = HashMap::new();
        for (name, info) in header
            .as_object()
            .ok_or("safetensors header is not an object")?
        {
            if name == "__metadata__" {
                continue;
            }
            let dtype: DType = info["dtype"]
                .as_str()
                .ok_or("tensor dtype is not a string")?
                .parse()
                .map_err(|e: String| format!("tensor {name}: {e}"))?;
            let count: usize = info["shape"]
                .as_array()
                .ok_or("tensor shape is not an array")?
                .iter()
                .map(|d| {
                    d.as_u64()
                        .ok_or("shape dim is not an integer")
                        .map(|d| d as usize)
                })
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .product();
            let offsets = info["data_offsets"]
                .as_array()
                .ok_or("data_offsets is not an array")?;
            let start = offsets[0].as_u64().ok_or("data_offset is not an integer")? as usize;
            let end = offsets[1].as_u64().ok_or("data_offset is not an integer")? as usize;
            if end - start != count * dtype.itemsize() {
                return Err(format!(
                    "tensor {name}: byte length {} != {} * {}",
                    end - start,
                    count,
                    dtype.itemsize()
                ));
            }
            tensors.insert(name.clone(), (dtype, count, data + start));
        }
        Ok(Shard {
            _mmap: mmap,
            data,
            tensors,
        })
    }

    /// Raw bytes of a safetensors tensor.
    pub fn bytes(&self, name: &str) -> Result<&[u8], String> {
        let &(dtype, count, offset) = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("safetensors tensor {name} not found"))?;
        let len = count * dtype.itemsize();
        self._mmap
            .get(offset..offset + len)
            .ok_or_else(|| format!("tensor {name} bytes out of range"))
    }

    pub fn dtype(&self, name: &str) -> Result<DType, String> {
        self.tensors
            .get(name)
            .map(|t| t.0)
            .ok_or_else(|| format!("safetensors tensor {name} not found"))
    }

    /// Little-endian `u32` view of a tensor's bytes.
    pub fn u32s(&self, name: &str) -> Result<Vec<u32>, String> {
        let b = self.bytes(name)?;
        if b.len() % 4 != 0 {
            return Err(format!("tensor {name}: byte length not a multiple of 4"));
        }
        Ok(b.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Raw `u8` view.
    pub fn u8s(&self, name: &str) -> Result<Vec<u8>, String> {
        Ok(self.bytes(name)?.to_vec())
    }

    /// Little-endian `f32` view.
    pub fn f32s(&self, name: &str) -> Result<Vec<f32>, String> {
        let b = self.bytes(name)?;
        if b.len() % 4 != 0 {
            return Err(format!("tensor {name}: byte length not a multiple of 4"));
        }
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Little-endian `f16` view converted to `f32`.
    pub fn f16s_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let b = self.bytes(name)?;
        if b.len() % 2 != 0 {
            return Err(format!("tensor {name}: byte length not a multiple of 2"));
        }
        Ok(b.chunks_exact(2)
            .map(|c| half::f16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect())
    }

    pub fn data_start(&self) -> usize {
        self.data
    }
}
