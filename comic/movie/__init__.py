"""Movie-generation helpers for the comic extension."""

from .audio import (
    AudioRemuxError,
    AudioRemuxResult,
    build_audio_remux_command,
    remux_audio,
)
from .chain import (
    ANIMATION_STAGE,
    STILL_STAGE,
    ChainPlan,
    ChainRenderResult,
    ChainSegmentJob,
    ChainStage,
    build_chain_plan,
    build_extract_last_frame_command,
    build_still_clip_command,
    expand_chain_stages,
    normalize_chain_config,
    render_chain,
)
from .seeds import derive_video_seed
from .render_plan import (
    build_chain_render_plan,
    compile_chain_render_plan,
    plan_chain_render_jobs,
)
from .timeline import (
    OrchestrationTimeline,
    TimelineEvent,
    build_orchestration_timeline,
    orchestrate_movie,
    write_orchestration_timeline,
)

__all__ = [
    "ANIMATION_STAGE",
    "STILL_STAGE",
    "AudioRemuxError",
    "AudioRemuxResult",
    "ChainPlan",
    "ChainRenderResult",
    "ChainSegmentJob",
    "ChainStage",
    "OrchestrationTimeline",
    "TimelineEvent",
    "build_audio_remux_command",
    "build_chain_render_plan",
    "build_chain_plan",
    "build_extract_last_frame_command",
    "build_orchestration_timeline",
    "build_still_clip_command",
    "compile_chain_render_plan",
    "derive_video_seed",
    "expand_chain_stages",
    "normalize_chain_config",
    "orchestrate_movie",
    "plan_chain_render_jobs",
    "remux_audio",
    "render_chain",
    "write_orchestration_timeline",
]
