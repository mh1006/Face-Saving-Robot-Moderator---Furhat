"""
From noisy speaker labels to speaker runs, and from runs to transcript lines.

While a segment is spoken, one voiceprint label is measured every SPK_HOP s on
the last SPK_WIN s of audio. A label is one of:
    a participant name    the window matched that person clearly
    "?"                   unsure: 0.20-0.30, or two people about equally close
    "x"                   outsider: below SPK_OUTSIDER_SCORE (a bystander, the
                          experimenter), or Furhat's own voice
When the segment ends, runs() turns the labels into runs that cover the
segment, and lines() cuts Whisper's words into one line per run.

  1. Outsiders: a run of "x" shorter than SPK_MIN_OUTSIDER_RUN labels counts as
     "?" (a pause, a laugh or two voices at once can flip one label). Every
     remaining "x" label's whole window (SPK_WIN s back from its measurement) is
     dropped. Dropped time splits the segment into groups that
     are smoothed separately; the same speaker on both sides gives two lines.
  2. Short runs: within a group, a run of one label shorter than SPK_MIN_RUN
     labels (or than the whole group, if the group is shorter) becomes "?",
     shortest first; a "?" between two runs of the same speaker joins them
     before the next run is judged (A A A B A A -> six A).
  3. Filling "?": the same speaker on both sides -> that speaker; different
     speakers -> the boundary goes to the middle of the "?" stretch; at a
     group edge -> the speaker on the other side; no speaker at all -> "?".
Each label is placed at the middle of its window (SPK_WIN / 2 before it was
measured). See the design note "Speaker labelling: one measurement stream".
"""

OUTSIDER = "x"
UNSURE = "?"


def _merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def _smooth_group(centers, labels, min_run):
    """labels of one group -> (labels, splits); splits[i] = boundary time
    between tick i-1 and tick i when it is not the midpoint of their centers."""
    n = len(labels)
    labels = list(labels)
    min_run = min(min_run, n)

    def runs_of(lab):
        out, i = [], 0
        while i < n:
            j = i
            while j + 1 < n and lab[j + 1] == lab[i]:
                j += 1
            out.append((i, j))
            i = j + 1
        return out

    def join_same_sides():
        for i, j in runs_of(labels):
            if labels[i] == UNSURE and i > 0 and j + 1 < n and labels[i - 1] == labels[j + 1]:
                for k in range(i, j + 1):
                    labels[k] = labels[i - 1]

    # step 2: short runs -> "?", shortest first; a "?" between two runs of the
    # same speaker joins them before the next shortest run is judged
    while True:
        join_same_sides()
        short = [(j - i, i, j) for i, j in runs_of(labels)
                 if labels[i] != UNSURE and j - i + 1 < min_run]
        if not short:
            break
        _, i, j = min(short)
        for k in range(i, j + 1):
            labels[k] = UNSURE
    # step 3: fill "?" stretches from their neighbours
    splits = {}
    i = 0
    while i < n:
        if labels[i] != UNSURE:
            i += 1
            continue
        j = i
        while j + 1 < n and labels[j + 1] == UNSURE:
            j += 1
        left = labels[i - 1] if i > 0 else None
        right = labels[j + 1] if j + 1 < n else None
        if left and right and left != right:
            mid = (centers[i - 1] + centers[j + 1]) / 2
            for k in range(i, j + 1):
                labels[k] = left if centers[k] < mid else right
            first_right = next(k for k in range(i, j + 2) if labels[k] == right)
            splits[first_right] = mid
        elif left or right:
            for k in range(i, j + 1):
                labels[k] = left or right
        i = j + 1
    return labels, splits


def runs(ticks, seg_len, win, min_run, min_outsider_run=1):
    """ticks: [(t, label)], t = seconds from the segment start at which the
    label was measured (its window is [t - win, t]). Returns [(a, b, label)]
    covering [0, seg_len] in order; "x" marks dropped time, "?" time that no
    participant could be given."""
    ticks = sorted((t, lab) for t, lab in ticks if 0 < t <= seg_len + win)
    i = 0                                 # step 1: short outsider runs -> "?"
    while i < len(ticks):
        j = i
        while j + 1 < len(ticks) and ticks[j + 1][1] == ticks[i][1]:
            j += 1
        if ticks[i][1] == OUTSIDER and j - i + 1 < min_outsider_run:
            for k in range(i, j + 1):
                ticks[k] = (ticks[k][0], UNSURE)
        i = j + 1
    out = [(a, b, OUTSIDER) for a, b in
           _merge([(max(0.0, t - win), min(seg_len, t)) for t, lab in ticks if lab == OUTSIDER])]
    # groups of other labels between outsider labels, each with its free time span
    groups, cur, prev_end = [], [], 0.0
    for t, lab in ticks:
        if lab == OUTSIDER:
            if cur:
                groups.append((prev_end, max(0.0, t - win), cur))
                cur = []
            prev_end = max(prev_end, min(seg_len, t))
        else:
            cur.append((t, lab))
    if cur:
        groups.append((prev_end, seg_len, cur))
    for g0, g1, grp in groups:
        if g1 - g0 <= 1e-6:
            continue                      # wholly inside dropped time
        centers = [t - win / 2 for t, _ in grp]
        labels, splits = _smooth_group(centers, [lab for _, lab in grp], min_run)
        start = g0
        for k in range(1, len(labels)):
            if labels[k] != labels[k - 1]:
                cut = min(max(splits.get(k, (centers[k - 1] + centers[k]) / 2), start), g1)
                out.append((start, cut, labels[k - 1]))
                start = cut
        out.append((start, g1, labels[-1]))
    # time no label speaks for (e.g. after the last outsider label) is "?"
    out = sorted((a, b, lab) for a, b, lab in out if b - a > 1e-6)
    filled, pos = [], 0.0
    for a, b, lab in out:
        if a > pos + 1e-6:
            filled.append((pos, a, UNSURE))
        filled.append((max(a, pos), b, lab))
        pos = max(pos, b)
    if pos < seg_len - 1e-6:
        filled.append((pos, seg_len, UNSURE))
    return [(a, b, lab) for a, b, lab in filled if b - a > 1e-6]


def lines(run_list, words):
    """run_list from runs(); words: [(start, end, text)] from the segment
    start. Returns [(a, b, label, text)] in order, one per run that got
    words; a word belongs to the run that holds its middle."""
    out = []
    for idx, (a, b, lab) in enumerate(run_list):
        ws = [w for w in words if a <= (w[0] + w[1]) / 2 < b
              or (idx == len(run_list) - 1 and (w[0] + w[1]) / 2 >= b)]
        text = "".join(w[2] for w in ws).strip()
        if text:
            out.append((ws[0][0], ws[-1][1], lab, text))
    return out
