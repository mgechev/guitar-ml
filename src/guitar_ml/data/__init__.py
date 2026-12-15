"""Data loading, feature extraction, and target encoding exports."""

from guitar_ml.data.dataset import (
    CachedTrack,
    WindowedTabDataset,
    load_or_cache_tracks,
    merge_cached_tracks,
    split_tracks_by_player,
)
from guitar_ml.data.features import compute_log_cqt, extract_cqt_from_file, load_mono_audio
from guitar_ml.data.guitarset import (
    NoteEvent,
    TrackRecord,
    discover_guitarset_tracks,
    load_jams_file,
    parse_jams_annotations,
)
from guitar_ml.data.targets import (
    note_to_token_id,
    notes_to_tab_frames,
    tab_frame_to_midi_set,
    tab_frames_to_tokens,
    token_id_to_note,
    tokens_to_tab_frames,
)

__all__ = [
    "CachedTrack",
    "NoteEvent",
    "TrackRecord",
    "WindowedTabDataset",
    "compute_log_cqt",
    "discover_guitarset_tracks",
    "extract_cqt_from_file",
    "load_jams_file",
    "load_mono_audio",
    "load_or_cache_tracks",
    "merge_cached_tracks",
    "note_to_token_id",
    "notes_to_tab_frames",
    "parse_jams_annotations",
    "split_tracks_by_player",
    "tab_frame_to_midi_set",
    "tab_frames_to_tokens",
    "token_id_to_note",
    "tokens_to_tab_frames",
]
