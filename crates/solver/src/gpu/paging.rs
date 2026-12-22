//! Shared pinned-host-memory and CUDA event primitives for double-buffered
//! ring-buffer arena paging (out-of-core GPU solves).
//!
//! Arenas for turn-card groups `s = 1..=G` live contiguously in page-locked
//! host RAM (`PinnedBytes`) while only 2 ring slots (`RING_SLOTS = 2`) reside
//! in VRAM at any time. A dedicated DMA stream overlaps H2D prefetch of group
//! `g + 1` and D2H writeback of group `g - 1` with compute of group `g`.

use std::{ffi::c_void, sync::Arc};

use cudarc::driver::{sys, CudaContext, CudaStream};

/// Number of device ring-buffer slots (double buffering).
pub const RING_SLOTS: usize = 2;

fn err(e: impl std::fmt::Debug) -> String {
    format!("cuda: {e:?}")
}

fn check_cu(res: sys::CUresult, what: &str) -> Result<(), String> {
    if res == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("cuda {what} failed: {res:?}"))
    }
}

/// Page-locked host byte buffer allocated via `cuMemHostAlloc` (cached,
/// portable across contexts/streams). Zero-initialized on creation so unused
/// or freshly allocated arenas start clean.
pub(crate) struct PinnedBytes {
    ctx: Arc<CudaContext>,
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for PinnedBytes {}
unsafe impl Sync for PinnedBytes {}

impl PinnedBytes {
    pub(crate) fn new_zeroed(ctx: &Arc<CudaContext>, byte_len: usize) -> Result<Self, String> {
        ctx.bind_to_thread().map_err(err)?;
        let alloc_len = byte_len.max(1);
        // CU_MEMHOSTALLOC_PORTABLE = 0x01; cached host memory (not write-combined)
        // so both CPU decode/encode and bidirectional PCIe DMA run at full speed.
        let raw = unsafe {
            cudarc::driver::result::malloc_host(
                alloc_len,
                sys::CU_MEMHOSTALLOC_PORTABLE,
            )
        }
        .map_err(|e| {
            format!(
                "failed to pin {:.2} GB of host RAM for paged GPU arenas: {e:?}",
                alloc_len as f64 / 1e9
            )
        })?;
        let ptr = raw as *mut u8;
        unsafe {
            std::ptr::write_bytes(ptr, 0, alloc_len);
        }
        Ok(Self {
            ctx: ctx.clone(),
            ptr,
            len: alloc_len,
        })
    }

    pub(crate) fn byte_len(&self) -> usize {
        self.len
    }

    /// Typed immutable view over `[elem_off .. elem_off + count]` (elements of `T`).
    ///
    /// # Safety
    /// Caller must ensure `byte_off` is aligned for `T`, in bounds, and no DMA
    /// is concurrently writing to this range.
    pub(crate) unsafe fn slice_at<T: Copy>(&self, byte_off: usize, count: usize) -> &[T] {
        let bytes = count * std::mem::size_of::<T>();
        debug_assert!(byte_off + bytes <= self.len);
        debug_assert_eq!((self.ptr as usize + byte_off) % std::mem::align_of::<T>(), 0);
        std::slice::from_raw_parts(self.ptr.add(byte_off) as *const T, count)
    }

    /// Typed mutable view over `[byte_off .. byte_off + count * size_of::<T>()]`.
    ///
    /// # Safety
    /// Caller must ensure `byte_off` is aligned for `T`, in bounds, and no DMA
    /// is concurrently reading or writing this range.
    pub(crate) unsafe fn slice_at_mut<T: Copy>(
        &mut self,
        byte_off: usize,
        count: usize,
    ) -> &mut [T] {
        let bytes = count * std::mem::size_of::<T>();
        debug_assert!(byte_off + bytes <= self.len);
        debug_assert_eq!((self.ptr as usize + byte_off) % std::mem::align_of::<T>(), 0);
        std::slice::from_raw_parts_mut(self.ptr.add(byte_off) as *mut T, count)
    }

    /// Enqueue an asynchronous H2D DMA copy from `self[host_byte_off .. +bytes]`
    /// to device pointer `dst_dev` on `stream`.
    pub(crate) fn copy_htod_async(
        &self,
        dst_dev: u64,
        host_byte_off: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        debug_assert!(host_byte_off + bytes <= self.len);
        let src = unsafe { self.ptr.add(host_byte_off) as *const c_void };
        let res = unsafe {
            sys::cuMemcpyHtoDAsync_v2(dst_dev, src, bytes, stream.cu_stream())
        };
        check_cu(res, "cuMemcpyHtoDAsync_v2")
    }

    /// Enqueue an asynchronous D2H DMA copy from device pointer `src_dev` into
    /// `self[host_byte_off .. +bytes]` on `stream`.
    pub(crate) fn copy_dtoh_async(
        &self,
        src_dev: u64,
        host_byte_off: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        debug_assert!(host_byte_off + bytes <= self.len);
        let dst = unsafe { self.ptr.add(host_byte_off) as *mut c_void };
        let res = unsafe {
            sys::cuMemcpyDtoHAsync_v2(dst, src_dev, bytes, stream.cu_stream())
        };
        check_cu(res, "cuMemcpyDtoHAsync_v2")
    }
}

impl Drop for PinnedBytes {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let _ = self.ctx.bind_to_thread();
        unsafe {
            let _ = cudarc::driver::result::free_host(self.ptr as *mut c_void);
        }
        self.ptr = std::ptr::null_mut();
    }
}

/// Lightweight CUDA event (`CU_EVENT_DISABLE_TIMING`) for cross-stream ring
/// synchronization independent of cudarc's event tracking flag.
pub(crate) struct GpuEvent {
    ctx: Arc<CudaContext>,
    raw: sys::CUevent,
}

unsafe impl Send for GpuEvent {}
unsafe impl Sync for GpuEvent {}

impl GpuEvent {
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Self, String> {
        ctx.bind_to_thread().map_err(err)?;
        let mut raw: sys::CUevent = std::ptr::null_mut();
        let res = unsafe {
            sys::cuEventCreate(&mut raw, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32)
        };
        check_cu(res, "cuEventCreate")?;
        Ok(Self {
            ctx: ctx.clone(),
            raw,
        })
    }

    pub(crate) fn record(&self, stream: &CudaStream) -> Result<(), String> {
        let res = unsafe { sys::cuEventRecord(self.raw, stream.cu_stream()) };
        check_cu(res, "cuEventRecord")
    }

    pub(crate) fn wait(&self, stream: &CudaStream) -> Result<(), String> {
        let res = unsafe { sys::cuStreamWaitEvent(stream.cu_stream(), self.raw, 0) };
        check_cu(res, "cuStreamWaitEvent")
    }
}

impl Drop for GpuEvent {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        let _ = self.ctx.bind_to_thread();
        unsafe {
            let _ = sys::cuEventDestroy_v2(self.raw);
        }
        self.raw = std::ptr::null_mut();
    }
}

/// Round `n` up to a multiple of `align` (power of two).
#[inline]
pub(crate) fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}
