"""Training-loop utilities: batch transfer with one-ahead GPU video decoding, graceful stop, wandb guard."""
import signal

from fmf.reconstruction.data.sessions import apply_decoded_validity, flatten_group


def batches(loader, sessions, decoder, pair, device):
    """Moves batches to the GPU; for video modes, decodes each chunk's frames on the GPU (NVDEC) one batch ahead."""
    it = iter(loader)

    def prep(b):
        if b is None:
            return None
        names = [sessions[i].rec["session"] for i in b.pop("sess_idx")[:, 0].tolist()]
        fut = None
        if "frame_ids" in b:
            ids, ok = b.pop("frame_ids"), b["img_valid"]
            B, G, Fr, V = ids.shape
            fut = decoder.submit(names, ids.reshape(B, G * Fr, V).numpy(), ok.reshape(B, G * Fr, V).numpy(), pair)
        return flatten_group(b), fut

    cur = prep(next(it, None))
    while cur is not None:
        nxt = prep(next(it, None))
        b, fut = cur
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        if fut is not None:
            fr, decoded_valid = fut.result()
            b["frames"] = fr.view(-1, b["img_valid"].shape[1], *fr.shape[2:])
            apply_decoded_validity(b, decoded_valid)
        yield b
        cur = nxt


class Stop:
    """Set by SIGTERM / SIGUSR1 (PBS walltime or qdel) so the loop can save a resume checkpoint and exit."""
    flag = False

    @classmethod
    def install(cls):
        for sig in (signal.SIGTERM, signal.SIGUSR1):
            signal.signal(sig, lambda *_: setattr(cls, "flag", True))


def worker_init(_):
    """PBS signals every process in the job; workers ignore it so the main process can checkpoint cleanly."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)


def safe(fn, *a, **k):
    """wandb calls must never block checkpointing (PBS also signals the wandb service process)."""
    try:
        return fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        print(f"wandb call failed ({type(e).__name__}); continuing", flush=True)
