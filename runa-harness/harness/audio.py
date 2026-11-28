"""Audio mix (Requirement 14): narration placement, music bed, loudness.

Music sits at least 12 dB below the narration (the target is 14 dB), fades out over the last second, and the final mix is
normalised to -16 LUFS with a true-peak ceiling.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config, media


def build_mix(narration: List[Dict[str, Any]], music_path: Optional[Path], total_s: float, work_dir: Path) -> Dict[str, Any]:
    """narration items: {"path", "start" (when speech should begin, seconds), "speech_start", "tempo"}.
    Returns {"wav": Path, "report": {...}}."""
    work_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"narration_lines": len(narration), "music": bool(music_path), "total_s": round(total_s, 3)}
    final_wav = work_dir / "mix_final.wav"
    narr_wav: Optional[Path] = None
    music_wav: Optional[Path] = None

    if narration:
        narr_wav = work_dir / "narration_track.wav"
        args: List[str] = []
        filters: List[str] = []
        labels: List[str] = []
        for i, item in enumerate(narration):
            args += ["-i", str(item["path"])]
            tempo = float(item.get("tempo", 1.0))
            speech_start = float(item.get("speech_start", 0.0)) / tempo
            delay = float(item["start"]) - speech_start
            trim_in = 0.0
            if delay < 0:
                trim_in = -delay
                delay = 0.0
            chain = []
            if abs(tempo - 1.0) > 1e-3:
                chain.append("atempo=%.4f" % tempo)
            chain.append("aresample=48000")
            chain.append("aformat=channel_layouts=stereo")
            if trim_in > 0:
                chain.append("atrim=start=%.3f" % trim_in)
                chain.append("asetpts=PTS-STARTPTS")
            ms = int(round(delay * 1000))
            if ms > 0:
                chain.append("adelay=%d|%d" % (ms, ms))
            filters.append("[%d:a]%s[n%d]" % (i, ",".join(chain), i))
            labels.append("[n%d]" % i)
        if len(labels) == 1:
            filters.append("%sapad=whole_dur=%.3f,atrim=0:%.3f[narr]" % (labels[0], total_s, total_s))
        else:
            filters.append("%samix=inputs=%d:normalize=0:duration=longest,apad=whole_dur=%.3f,atrim=0:%.3f[narr]"
                           % ("".join(labels), len(labels), total_s, total_s))
        media.run(args + ["-filter_complex", ";".join(filters), "-map", "[narr]", "-ar", "48000", "-ac", "2",
                          "-c:a", "pcm_s16le", str(narr_wav)], timeout=240)
        report["narration_lufs"] = media.measure_loudness(narr_wav)["integrated_lufs"]

    if music_path and Path(music_path).exists():
        music_wav = work_dir / "music_track.wav"
        fade_out = config.MUSIC_FADE_OUT_S
        flt = ("atrim=0:%.3f,asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo,"
               "afade=t=in:st=0:d=0.6,afade=t=out:st=%.3f:d=%.3f,apad=whole_dur=%.3f"
               % (total_s, max(0.0, total_s - fade_out), fade_out, total_s))
        media.run(["-i", str(music_path), "-af", flt, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(music_wav)], timeout=180)
        music_lufs = media.measure_loudness(music_wav)["integrated_lufs"]
        report["music_lufs_before_gain"] = music_lufs
        narr_lufs = report.get("narration_lufs")
        if narr_lufs is not None and music_lufs is not None:
            gain = (narr_lufs - config.MUSIC_BELOW_NARRATION_DB) - music_lufs
            gain = max(-45.0, min(12.0, gain))
        else:
            gain = -6.0  # music only: loudnorm below sets the final level
        scaled = work_dir / "music_scaled.wav"
        media.run(["-i", str(music_wav), "-af", "volume=%.2fdB" % gain, "-c:a", "pcm_s16le", str(scaled)], timeout=120)
        music_wav = scaled
        report["music_gain_db"] = round(gain, 2)
        if narr_lufs is not None and music_lufs is not None:
            report["music_below_narration_db"] = round(narr_lufs - (music_lufs + gain), 2)

    pre = work_dir / "mix_pre.wav"
    if narr_wav and music_wav:
        media.run(["-i", str(narr_wav), "-i", str(music_wav), "-filter_complex",
                   "[0:a][1:a]amix=inputs=2:normalize=0:duration=longest,atrim=0:%.3f[m]" % total_s,
                   "-map", "[m]", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(pre)], timeout=180)
    elif narr_wav:
        pre = narr_wav
    elif music_wav:
        pre = music_wav
    else:
        media.make_silence(final_wav, total_s)
        report.update(final_lufs=None, true_peak_dbfs=None, within_tolerance=True, silent=True)
        return {"wav": final_wav, "report": report}

    report["loudnorm"] = media.loudnorm_two_pass(pre, final_wav, config.TARGET_LUFS, true_peak=-1.5)
    measured = media.measure_loudness(final_wav)
    report["final_lufs"] = measured["integrated_lufs"]
    report["true_peak_dbfs"] = measured["true_peak_dbfs"]
    lufs = measured["integrated_lufs"]
    peak = measured["true_peak_dbfs"]
    report["within_tolerance"] = bool(lufs is not None and abs(lufs - config.TARGET_LUFS) <= config.LUFS_TOLERANCE
                                      and (peak is None or peak <= config.TRUE_PEAK_LIMIT_DBFS))
    return {"wav": final_wav, "report": report}
