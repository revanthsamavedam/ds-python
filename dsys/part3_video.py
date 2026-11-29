"""Chapter 17: Video Streaming Platform.

Translates the book's design: a video cut into time-aligned 4-second
segments across a bitrate ladder, byte-range reads and seeking by
segment index, resume from any offset, and client-side adaptive
bitrate (ABR) selection with a throughput safety margin and
hysteresis (step down fast, step up slowly).

Stdlib only.
"""

SEGMENT_SECONDS = 4
SAFETY_MARGIN = 0.8  # book: pick the highest rung <= 80% of throughput

# The book's ABR ladder (kbps) and its 4-rung capacity example.
LADDER_KBPS = [400, 1200, 2500, 5000]
RESOLUTIONS = {400: "426x240", 1200: "854x480",
               2500: "1280x720", 5000: "1920x1080"}


class Video:
    """One video: immutable segments per bitrate rung."""

    def __init__(self, video_id, data, duration_seconds,
                 segment_bytes=4096):
        """Slice ``data`` into 4-second segments for every ladder rung."""
        self.video_id = video_id
        self.duration_seconds = duration_seconds
        self.segment_bytes = segment_bytes
        self.segment_count = max(1, duration_seconds // SEGMENT_SECONDS)
        # Each rung stores the same segment count; higher rungs hold
        # proportionally more bytes per segment (as in real encoding).
        self._segments = {}
        for kbps in LADDER_KBPS:
            scale = kbps / LADDER_KBPS[0]
            per_segment = max(1, int(segment_bytes * scale))
            total = per_segment * self.segment_count
            blob = (data * (total // max(1, len(data)) + 1))[:total]
            self._segments[kbps] = [
                blob[i * per_segment:(i + 1) * per_segment]
                for i in range(self.segment_count)]

    def manifest(self):
        """Return the HLS-style master manifest lines for this video."""
        lines = ["#EXTM3U", "#EXT-X-VERSION:7", "#EXT-X-INDEPENDENT-SEGMENTS"]
        for kbps in LADDER_KBPS:
            lines.append(
                f'#EXT-X-STREAM-INF:BANDWIDTH={kbps * 1000},'
                f'RESOLUTION={RESOLUTIONS[kbps]}')
            lines.append(f"/{self.video_id}/{kbps}/index.m3u8")
        return "\n".join(lines)

    def segment(self, index, kbps):
        """Return segment ``index`` at bitrate ``kbps`` (raises IndexError)."""
        return self._segments[kbps][index]

    def read_range(self, start, end, kbps=400):
        """Byte-range read across the segments at ``kbps``."""
        blob = b"".join(self._segments[kbps])
        return blob[start:end]

    def segment_for_timestamp(self, seconds):
        """Map a seek timestamp to its segment index."""
        return min(int(seconds // SEGMENT_SECONDS), self.segment_count - 1)


class ABRPlayer:
    """Client-side ABR controller: throughput + buffer, with hysteresis."""

    def __init__(self, ladder=None):
        """Create a player starting on the lowest rung."""
        self.ladder = list(ladder or LADDER_KBPS)
        self.current_kbps = self.ladder[0]
        self.buffer_seconds = 0.0
        self._healthy_streak = 0

    def choose_rung(self, measured_kbps, buffer_seconds):
        """Pick the rung for the next segment from live measurements."""
        self.buffer_seconds = buffer_seconds
        usable = measured_kbps * SAFETY_MARGIN
        best = max((k for k in self.ladder if k <= usable),
                   default=self.ladder[0])
        if best < self.current_kbps:
            # Step down immediately: never rebuffer to chase pixels.
            self.current_kbps = best
            self._healthy_streak = 0
        elif best > self.current_kbps:
            # Step up only after two consecutive healthy segments.
            self._healthy_streak += 1
            if self._healthy_streak >= 2:
                self.current_kbps = best
                self._healthy_streak = 0
        else:
            self._healthy_streak = 0
        return self.current_kbps

    def play_segment(self, video, index, measured_kbps):
        """Fetch one segment at the chosen rung; return (kbps, bytes)."""
        kbps = self.choose_rung(measured_kbps, self.buffer_seconds)
        data = video.segment(index, kbps)
        self.buffer_seconds += SEGMENT_SECONDS
        return kbps, data

    def resume_from(self, byte_offset, kbps=None):
        """Map a resume byte offset to (segment index, offset in segment)."""
        kbps = kbps or self.current_kbps
        per_segment = max(1, int(4096 * kbps / LADDER_KBPS[0]))
        index = byte_offset // per_segment
        return index, byte_offset % per_segment
