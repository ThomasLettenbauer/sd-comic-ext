"""Read-only, numeric sampling progress. A1111 serializes jobs with queue_lock."""
import time

_active = None


def start(page, panel, n, count):
    global _active
    _active = (page, panel, n, count, time.monotonic())


def clear():
    global _active
    _active = None


def snapshot():
    from modules import shared
    job = _active
    if not job:
        return {}
    page, panel, n, count, begin = job
    total = max(0, int(shared.state.sampling_steps or 0))
    done = min(total, max(0, int(shared.state.sampling_step or 0)))
    return dict(page=page, panel=panel, n=n, count=count, step=done,
                steps=total, seconds=int(time.monotonic()-begin))


def register(_demo, app):
    app.add_api_route("/comic-story-progress", snapshot, methods=["GET"], include_in_schema=False)
