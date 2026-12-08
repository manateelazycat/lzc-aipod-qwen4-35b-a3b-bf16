import ctypes as C
import os
import sys
import threading
import torch
import torch.distributed as dist

TMR_NET_PATH = "/opt/tmr/libnccl-net-tmr.so"
_OVERLAY_DIR = os.environ.get("QWEN4_BF16_OVERLAY_DIR", "/opt/qwen4-bf16/overlay")
TMR_AR_PATH = os.path.join(_OVERLAY_DIR, "tmr_bf16_allreduce.so")

_STATE = None

class TmrBf16AllReduce:
    def __init__(self, group, slot_bytes=None):
        if slot_bytes is None:
            slot_bytes = int(os.environ.get("QWEN4_TMR_SLOT_BYTES", "8388608"))
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        assert self.world == 2, f"TmrBf16AllReduce requires world=2, got {self.world}"
        self.slot_bytes = slot_bytes
        self.n_hca = 4

        self.net = C.CDLL(TMR_NET_PATH, mode=C.RTLD_GLOBAL, use_errno=True)
        u64, p, i = C.c_uint64, C.c_void_p, C.c_int
        for name, res, args in (
            ("roce_abi_version", i, []),
            ("roce_layout", i, [i, u64, C.POINTER(u64)]),
            ("roce_blob_bytes", u64, []),
            ("roce_create", p, [i, i, C.POINTER(C.c_char_p), i, i, i, p, u64, u64, C.c_char_p, u64]),
            ("roce_local_blob", i, [p, p, u64]),
            ("roce_connect", i, [p, p, u64]),
            ("roce_start", i, [p]),
        ):
            fn = getattr(self.net, name)
            fn.restype, fn.argtypes = res, args
        self._roce_failed = getattr(self.net, "roce_failed", None)
        if self._roce_failed is not None:
            self._roce_failed.restype, self._roce_failed.argtypes = i, [p]
        self._roce_error = getattr(self.net, "roce_error", None)
        if self._roce_error is not None:
            self._roce_error.restype, self._roce_error.argtypes = C.c_char_p, [p]
        assert self.net.roce_abi_version() == 4

        self.ar = C.CDLL(TMR_AR_PATH)
        self.ar.tmr_roce_alloc_mapped.restype = i
        self.ar.tmr_roce_alloc_mapped.argtypes = [u64, C.POINTER(u64), C.POINTER(u64)]
        self.ar.tmr_bf16_allreduce_launch.restype = i
        self.ar.tmr_bf16_allreduce_launch.argtypes = [
            u64, u64, i, C.c_uint32,
            u64, u64, u64, u64,
            C.c_int64, u64, u64, u64,
            u64, i, i, i, i,
            i, i, p
        ]
        self.ar.tmr_bf16_allreduce_pipelined_launch.restype = i
        self.ar.tmr_bf16_allreduce_pipelined_launch.argtypes = [
            u64, u64, i, i,
            u64, u64, u64, u64,
            C.c_int64, u64, u64, u64,
            u64, i, i, i, i,
            i, i, p
        ]
        self.ar.tmr_allgather_launch.restype = i
        self.ar.tmr_allgather_launch.argtypes = [
            u64, u64, C.c_uint32,
            u64, u64, u64, u64,
            C.c_int64, u64, u64, u64,
            u64, i, i, i, i,
            i, i, p
        ]

        layout = (u64 * 7)()
        assert self.net.roce_layout(2, slot_bytes, layout) == 0
        total_bytes = int(layout[4])
        self.flag_stride = int(layout[5])
        self.slots = int(layout[6])

        h_ptr, d_ptr = u64(), u64()
        rc = self.ar.tmr_roce_alloc_mapped(total_bytes, C.byref(h_ptr), C.byref(d_ptr))
        assert rc == 0, f"tmr_roce_alloc_mapped failed: {rc}"
        self.host_ptr = h_ptr.value
        self.dev_ptr = d_ptr.value

        self.recv_base = self.dev_ptr + int(layout[0])
        self.flag_base = self.dev_ptr + int(layout[1])
        self.send_base = self.dev_ptr + int(layout[2])
        self.ctrl_ptr  = self.dev_ptr + int(layout[3])
        self.ctrl_host_ptr = self.host_ptr + int(layout[3])
        self._ctrl_host = (C.c_uint32 * 8).from_address(self.ctrl_host_ptr)

        err = C.create_string_buffer(256)
        hcas = (C.c_char_p * 4)(b"tmr_mgbe0", b"tmr_mgbe1", b"tmr_mgbe2", b"tmr_mgbe3")
        self.ctx = self.net.roce_create(2, self.rank, hcas, 4, 0, 0, C.c_void_p(self.host_ptr), total_bytes, slot_bytes, err, 256)
        assert self.ctx, f"roce_create failed: {err.value.decode()}"

        blob_sz = int(self.net.roce_blob_bytes())
        local_blob = C.create_string_buffer(blob_sz)
        assert self.net.roce_local_blob(self.ctx, local_blob, blob_sz) == 0
        t_local = torch.frombuffer(bytearray(local_blob.raw), dtype=torch.uint8).cuda()
        gathered = [torch.empty_like(t_local) for _ in range(2)]
        dist.all_gather(gathered, t_local, group=group)
        all_blobs = torch.cat(gathered).cpu().numpy().tobytes()
        assert self.net.roce_connect(self.ctx, all_blobs, len(all_blobs)) == 0
        assert self.net.roce_start(self.ctx) == 0

        self.epoch = torch.zeros(1, dtype=torch.uint32, device="cuda")
        self.poison = torch.zeros(1, dtype=torch.uint32, device="cuda")
        self.bar_state = torch.zeros(4, dtype=torch.uint32, device="cuda")
        # SM110 __nanosleep(12) averages ~1.2 us/poll; 50M ~= 60s GPU backstop (normal abort is via ctrl[C_ERROR] at 15s)
        self.spin_limit = int(os.environ.get("QWEN4_TMR_SPIN_LIMIT", "50000000"))
        self._stop_watchdog = threading.Event()
        self._watchdog_thread = None
        if os.environ.get("QWEN4_TMR_ABORT_ON_FAULT", "1") != "0":
            self._watchdog_thread = threading.Thread(
                target=self._fault_watchdog_loop,
                name="tmr-ar-fault-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()

    def _fault_reason(self):
        if self._roce_failed is not None and self.ctx and self._roce_failed(self.ctx) != 0:
            detail = "roce_failed=1"
            if self._roce_error is not None:
                raw = self._roce_error(self.ctx)
                if raw:
                    detail = raw.decode("utf-8", errors="replace")
            return f"TMR engine fault ({detail})"
        if self._ctrl_host is not None:
            ctrl_err = int(self._ctrl_host[2])
            if ctrl_err != 0:
                peer = int(self._ctrl_host[3])
                hca = int(self._ctrl_host[6])
                return f"GPU/TMR ctrl[C_ERROR]={ctrl_err} (peer={peer}, hca={hca})"
        return None

    def check_fault(self):
        reason = self._fault_reason()
        if reason is not None:
            raise RuntimeError(f"TMR RoCE rank {self.rank} aborted: {reason}")

    def _fault_watchdog_loop(self):
        poll_sec = float(os.environ.get("QWEN4_TMR_WATCHDOG_SEC", "0.5"))
        while not self._stop_watchdog.wait(poll_sec):
            reason = self._fault_reason()
            if reason is not None:
                print(
                    f"[qwen4_tmr_ar FATAL] rank={self.rank}: {reason}; terminating scheduler for clean recovery",
                    file=sys.stderr,
                    flush=True,
                )
                os._exit(1)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.cuda.is_current_stream_capturing():
            self.check_fault()
        nbytes = x.numel() * x.element_size()
        if not x.is_contiguous():
            x = x.contiguous()
        out = torch.empty_like(x)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        if nbytes <= 32768:
            blocks, threads = 1, 256
        else:
            blocks = max(8, min(20, (nbytes + 32767) // 32768))
            threads = 512
        in_base = x.data_ptr()
        out_base = out.data_ptr()
        if nbytes <= self.slot_bytes:
            rc = self.ar.tmr_bf16_allreduce_launch(
                in_base, out_base, nbytes // 16, nbytes,
                self.recv_base, self.flag_base, self.send_base, self.ctrl_ptr,
                self.slot_bytes, self.epoch.data_ptr(), self.poison.data_ptr(), self.bar_state.data_ptr(),
                self.spin_limit, self.rank, self.slots, self.flag_stride, self.n_hca,
                blocks, threads, C.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"tmr_bf16_allreduce_launch failed: {rc}")
        else:
            chunk_bytes = min(self.slot_bytes, 4194304) # 4MB pipelined double-buffer chunks!
            rc = self.ar.tmr_bf16_allreduce_pipelined_launch(
                in_base, out_base, nbytes // 16, chunk_bytes // 16,
                self.recv_base, self.flag_base, self.send_base, self.ctrl_ptr,
                self.slot_bytes, self.epoch.data_ptr(), self.poison.data_ptr(), self.bar_state.data_ptr(),
                self.spin_limit, self.rank, self.slots, self.flag_stride, self.n_hca,
                20, 512, C.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"tmr_bf16_allreduce_pipelined_launch failed: {rc}")
        return out

    def all_gather_into_tensor(self, output: torch.Tensor, inp: torch.Tensor) -> None:
        if not torch.cuda.is_current_stream_capturing():
            self.check_fault()
        nbytes = inp.numel() * inp.element_size()
        if nbytes > self.slot_bytes:
            raise ValueError(f"all_gather payload {nbytes} exceeds TMR slot_bytes {self.slot_bytes}")
        if not inp.is_contiguous():
            inp = inp.contiguous()
        stream = torch.cuda.current_stream(inp.device).cuda_stream
        if nbytes <= 32768:
            blocks = 1
            threads = 64 if nbytes <= 256 else 256
        else:
            blocks = max(8, min(20, (nbytes + 32767) // 32768))
            threads = 512
        rc = self.ar.tmr_allgather_launch(
            inp.data_ptr(), output.data_ptr(), nbytes,
            self.recv_base, self.flag_base, self.send_base, self.ctrl_ptr,
            self.slot_bytes, self.epoch.data_ptr(), self.poison.data_ptr(), self.bar_state.data_ptr(),
            self.spin_limit, self.rank, self.slots, self.flag_stride, self.n_hca,
            blocks, threads, C.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"tmr_allgather_launch failed: {rc}")

def get_or_init(group):
    global _STATE
    if _STATE is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        _STATE = TmrBf16AllReduce(group)
    return _STATE
