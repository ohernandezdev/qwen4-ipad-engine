//! Minimal Metal runtime: device, shared buffers, pipelines compiled from MSL source, dispatch.
//! Port of the earlier Python engine's metal_rt.py (in git history).
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::time::Instant;

pub type Dev = ProtocolObject<dyn MTLDevice>;
pub type Cb = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
pub type Enc = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

/// A shared-storage MTLBuffer (CPU and GPU see the same bytes).
#[derive(Clone)]
pub struct Buffer {
    pub id: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub ptr: *mut u8,
    pub len: usize,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn f32(&self, off_floats: usize, n: usize) -> &mut [f32] {
        assert!((off_floats + n) * 4 <= self.len);
        unsafe { std::slice::from_raw_parts_mut((self.ptr as *mut f32).add(off_floats), n) }
    }
    pub fn u32(&self, n: usize) -> &mut [u32] {
        assert!(n * 4 <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u32, n) }
    }
    pub fn bytes(&self, off: usize, n: usize) -> &mut [u8] {
        assert!(off + n <= self.len, "buffer overrun {off}+{n} > {}", self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(off), n) }
    }
    pub fn zero(&self) {
        unsafe { std::ptr::write_bytes(self.ptr, 0, self.len) }
    }
}

pub struct Gpu {
    pub dev: Retained<Dev>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    lib: Retained<ProtocolObject<dyn MTLLibrary>>,
    pipes: RefCell<HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
    pub name: String,
    pub compile_s: f64,
    pub gpu_wait_s: f64,
    pub gpu_exec_s: f64,
    pub syncs: u64,
}

/// One buffer binding: (buffer, byte offset); None leaves the slot to setBytes.
pub type Bind<'a> = Option<(&'a Buffer, usize)>;

pub fn as_bytes<T>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

impl Gpu {
    pub fn new(source: &str) -> Result<Gpu, String> {
        let dev = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let queue = dev.newCommandQueue().ok_or("no command queue")?;
        let t0 = Instant::now();
        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str(source), None)
            .map_err(|e| format!("MSL compile failed: {}", e.localizedDescription()))?;
        let compile_s = t0.elapsed().as_secs_f64();
        let name = dev.name().to_string();
        Ok(Gpu { dev, queue, lib, pipes: RefCell::new(HashMap::new()), name, compile_s, gpu_wait_s: 0.0, gpu_exec_s: 0.0, syncs: 0 })
    }

    pub fn buffer(&self, nbytes: usize) -> Buffer {
        let len = nbytes.max(16);
        let id = self
            .dev
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .unwrap_or_else(|| panic!("MTLBuffer of {len} bytes"));
        let ptr = id.contents().as_ptr() as *mut u8;
        Buffer { id, ptr, len }
    }

    fn pipe(&self, name: &str) -> Retained<ProtocolObject<dyn MTLComputePipelineState>> {
        if let Some(p) = self.pipes.borrow().get(name) {
            return p.clone();
        }
        let f = self.lib.newFunctionWithName(&NSString::from_str(name)).unwrap_or_else(|| panic!("kernel {name} not found"));
        let p = self
            .dev
            .newComputePipelineStateWithFunction_error(&f)
            .unwrap_or_else(|e| panic!("pipeline {name}: {}", e.localizedDescription()));
        self.pipes.borrow_mut().insert(name.to_string(), p.clone());
        p
    }

    pub fn begin(&self) -> (Cb, Enc) {
        let cb = self.queue.commandBuffer().expect("commandBuffer");
        let enc = cb.computeCommandEncoder().expect("computeCommandEncoder");
        (cb, enc)
    }

    pub fn dispatch(&self, enc: &Enc, kernel: &str, bufs: &[Bind], params: &[(usize, &[u8])], groups: [usize; 3], tg: [usize; 3]) {
        enc.setComputePipelineState(&self.pipe(kernel));
        for (i, b) in bufs.iter().enumerate() {
            if let Some((buf, off)) = b {
                unsafe { enc.setBuffer_offset_atIndex(Some(&buf.id), *off, i) };
            }
        }
        for (idx, bytes) in params {
            let p = NonNull::new(bytes.as_ptr() as *mut c_void).unwrap();
            unsafe { enc.setBytes_length_atIndex(p, bytes.len(), *idx) };
        }
        let g = MTLSize { width: groups[0], height: groups[1], depth: groups[2] };
        let t = MTLSize { width: tg[0], height: tg[1], depth: tg[2] };
        enc.dispatchThreadgroups_threadsPerThreadgroup(g, t);
    }

    /// End encoding, commit and wait (the CPU-GPU synchronisation point).
    pub fn end(&mut self, cb: Cb, enc: Enc) {
        enc.endEncoding();
        let t0 = Instant::now();
        cb.commit();
        cb.waitUntilCompleted();
        self.gpu_wait_s += t0.elapsed().as_secs_f64();
        self.syncs += 1;
        if let Some(e) = cb.error() {
            panic!("GPU error: {}", e.localizedDescription());
        }
        self.gpu_exec_s += cb.GPUEndTime() - cb.GPUStartTime();
    }

    /// End encoding and commit without waiting (work overlaps with CPU flash reads).
    pub fn commit(&self, cb: Cb, enc: Enc) {
        enc.endEncoding();
        cb.commit();
    }
}
