//! GGUF v3 reader: metadata and tensor table from the header; tensor bytes are read on demand
//! with positioned reads (never mapped or loaded wholesale).
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::os::unix::fs::FileExt;
use std::path::Path;

#[derive(Debug, Clone)]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U(v) => Some(v),
            Value::I(v) if v >= 0 => Some(v as u64),
            Value::Bool(b) => Some(b as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F(v) => Some(v),
            Value::U(v) => Some(v as f64),
            Value::I(v) => Some(v as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the row length (columns).
    pub dims: Vec<u64>,
    pub type_id: u32,
    /// Absolute file offset of the first byte.
    pub offset: u64,
    pub nbytes: u64,
}

impl TensorInfo {
    /// Rows of the (possibly 3-D) tensor: product of dims[1..].
    pub fn rows(&self) -> u64 {
        self.dims[1..].iter().product::<u64>().max(1)
    }
    pub fn row_bytes(&self) -> u64 {
        self.nbytes / self.rows()
    }
}

/// (block size in values, bytes per block) of the ggml types this model uses.
pub fn type_size(type_id: u32) -> Option<(u64, u64)> {
    Some(match type_id {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        8 => (32, 34),    // Q8_0
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        22 => (256, 82),  // IQ2_S
        29 => (256, 56),  // IQ1_M
        30 => (1, 2),     // BF16
        _ => return None,
    })
}

pub struct Gguf {
    pub file: File,
    pub kv: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64,
}

struct R<T: Read> {
    r: T,
    pos: u64,
}

impl<T: Read> R<T> {
    fn bytes(&mut self, n: usize) -> io::Result<Vec<u8>> {
        let mut b = vec![0u8; n];
        self.r.read_exact(&mut b)?;
        self.pos += n as u64;
        Ok(b)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.bytes(1)?[0])
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(&self.bytes(n)?).into_owned())
    }
    fn value(&mut self, t: u32) -> io::Result<Value> {
        Ok(match t {
            0 => Value::U(self.u8()? as u64),
            1 => Value::I(self.u8()? as i8 as i64),
            2 => Value::U(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()) as u64),
            3 => Value::I(i16::from_le_bytes(self.bytes(2)?.try_into().unwrap()) as i64),
            4 => Value::U(self.u32()? as u64),
            5 => Value::I(self.u32()? as i32 as i64),
            6 => Value::F(f32::from_le_bytes(self.bytes(4)?.try_into().unwrap()) as f64),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Arr(v)
            }
            10 => Value::U(self.u64()?),
            11 => Value::I(self.u64()? as i64),
            12 => Value::F(f64::from_le_bytes(self.bytes(8)?.try_into().unwrap())),
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("gguf value type {t}"))),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> io::Result<Gguf> {
        let file = File::open(path)?;
        let mut r = R { r: BufReader::with_capacity(1 << 20, file.try_clone()?), pos: 0 };
        if r.bytes(4)? != b"GGUF" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a GGUF file"));
        }
        let version = r.u32()?;
        if version < 2 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "GGUF v1 unsupported"));
        }
        let n_tensors = r.u64()? as usize;
        let n_kv = r.u64()? as usize;
        let mut kv = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let k = r.string()?;
            let t = r.u32()?;
            let v = r.value(t)?;
            kv.insert(k, v);
        }
        let mut raw = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let nd = r.u32()? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(r.u64()?);
            }
            let type_id = r.u32()?;
            let off = r.u64()?;
            raw.push((name, dims, type_id, off));
        }
        let align = kv.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32);
        let data_offset = r.pos.div_ceil(align) * align;
        let mut tensors = Vec::with_capacity(n_tensors);
        for (name, dims, type_id, off) in raw {
            let (bs, ts) = type_size(type_id)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("{name}: ggml type {type_id}")))?;
            let n: u64 = dims.iter().product();
            tensors.push(TensorInfo { name, dims, type_id, offset: data_offset + off, nbytes: n / bs * ts });
        }
        Ok(Gguf { file, kv, tensors, data_offset })
    }

    /// A second handle on the same file with no tensors or metadata (placeholder split).
    pub fn open_handle_only(other: &Gguf) -> io::Result<Gguf> {
        Ok(Gguf { file: other.file.try_clone()?, kv: HashMap::new(), tensors: Vec::new(), data_offset: other.data_offset })
    }

    /// Positioned read of exactly `buf.len()` bytes.
    pub fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        self.file.read_exact_at(buf, offset)
    }
}
