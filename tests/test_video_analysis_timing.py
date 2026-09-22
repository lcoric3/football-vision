"""Vremenske oznake i pocetni offset isjecka na stvarno dekodiranom (sintetickom) videu."""

from pathlib import Path

from video_analysis import video_io


def test_get_video_metadata_reads_basic_properties(synthetic_video: Path):
    meta = video_io.get_video_metadata(synthetic_video)

    assert meta.width == 64
    assert meta.height == 48
    assert 9.0 <= meta.fps_nominal <= 11.0
    assert 90 <= meta.frame_count_nominal <= 100


def test_get_video_metadata_missing_file_raises(tmp_path: Path):
    missing = tmp_path / "ne-postoji.mp4"

    try:
        video_io.get_video_metadata(missing)
        assert False, "ocekivana je VideoOpenError"
    except video_io.VideoOpenError:
        pass


def test_iter_segment_frames_respects_start_offset(synthetic_video: Path):
    start_s = 2.0
    duration_s = 3.0

    frames = list(video_io.iter_segment_frames(synthetic_video, start_s, duration_s))

    assert len(frames) > 0
    # Prvi vraceni kadar mora biti na/nakon trazenog pocetka, ne prije njega.
    assert frames[0].timestamp_s >= start_s - 1e-3
    # Nijedan kadar ne smije biti na/nakon kraja isjecka.
    assert all(f.timestamp_s < start_s + duration_s for f in frames)
    # Vremenske oznake su nepadajuce (dekoder ih izvjestava kronoloski).
    timestamps = [f.timestamp_s for f in frames]
    assert timestamps == sorted(timestamps)
    # Za priblizno 10 fps i 3s trajanja ocekuje se red velicine 30 kadrova.
    assert 15 <= len(frames) <= 40


def test_iter_segment_frames_from_start_yields_frame_zero(synthetic_video: Path):
    frames = list(video_io.iter_segment_frames(synthetic_video, 0.0, 1.0))

    assert frames[0].frame_index == 0
    assert frames[0].timestamp_s < 0.2
