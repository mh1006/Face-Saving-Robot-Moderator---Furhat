"""
Speaker identification by enrolled voiceprints.

Enrollment: each member speaks ~20-30 s; the speech is cut into 2 s windows,
each window becomes a 192-d ECAPA embedding, outliers (e.g. someone else
cutting in) are dropped, and the normalized mean is the member's voiceprint.
Identification: embed a segment (sliding windows if long), compare by cosine
similarity, and accept the best match only if it is clear enough.

Voiceprints are biometric data: keep them for the session only.
"""

import json
import os

import numpy as np

SR = 16000
WIN = 2.0                # s, embedding window
HOP = 1.0


class SpeakerEncoder:
    def __init__(self, device="cpu", savedir="models/ecapa"):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        self.torch = torch
        self.model = EncoderClassifier.from_hparams(
            "speechbrain/spkrec-ecapa-voxceleb", savedir=savedir,
            run_opts={"device": device}, local_strategy=LocalStrategy.COPY)
        self.embed(np.zeros(SR, dtype=np.float32))

    def embed(self, audio):
        """16 kHz float32 -> unit-length embedding."""
        with self.torch.no_grad():
            e = self.model.encode_batch(self.torch.from_numpy(audio)[None]).squeeze().numpy()
        return e / (np.linalg.norm(e) + 1e-9)

    def embed_windows(self, audio, win=WIN, hop=HOP):
        """[(t0, t1, embedding)] over sliding windows; one window if audio is short."""
        n, w, h = len(audio), int(win * SR), int(hop * SR)
        if n <= w + h // 2:
            return [(0.0, n / SR, self.embed(audio))]
        starts = list(range(0, n - w + 1, h))
        if starts[-1] + w < n:
            starts.append(n - w)
        batch = np.stack([audio[s:s + w] for s in starts])
        with self.torch.no_grad():
            e = self.model.encode_batch(self.torch.from_numpy(batch)).squeeze(1).numpy()
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
        return [(s / SR, (s + w) / SR, emb) for s, emb in zip(starts, e)]


class VoiceProfiles:
    def __init__(self, encoder, min_score=0.30, min_margin=0.08, min_dur=0.8):
        self.encoder = encoder
        self.min_score = min_score
        self.min_margin = min_margin
        self.min_dur = min_dur
        self.names = []
        self.centroids = {}
        self.chunks = {}
        self.meta = {}

    # ---- enrollment -------------------------------------------------------------
    def enroll(self, name, speech):
        """speech: 16 kHz float32 containing only (or mostly) this person's speech."""
        embs = np.array([e for _, _, e in self.encoder.embed_windows(speech)])
        mean = embs.mean(axis=0)
        sims = embs @ (mean / np.linalg.norm(mean))
        keep = sims >= max(0.3, sims.mean() - 2 * sims.std()) if len(embs) > 3 else np.ones(len(embs), bool)
        embs = embs[keep]
        c = embs.mean(axis=0)
        c /= np.linalg.norm(c)
        self_sim = float(np.mean(embs @ c))
        if name not in self.names:
            self.names.append(name)
        self.centroids[name] = c
        self.chunks[name] = embs
        self.meta[name] = {"seconds": round(len(speech) / SR, 1), "windows": int(len(embs)),
                           "dropped": int((~keep).sum()), "self_sim": round(self_sim, 3)}
        return self.meta[name]

    def similarity_matrix(self):
        return {(a, b): float(self.centroids[a] @ self.centroids[b])
                for a in self.names for b in self.names}

    def warnings(self, too_close=0.55):
        out = []
        for i, a in enumerate(self.names):
            m = self.meta[a]
            if m["seconds"] < 10:
                out.append(f"{a}: only {m['seconds']} s of speech, enroll longer")
            if m["self_sim"] < 0.5:
                out.append(f"{a}: inconsistent voiceprint (self-similarity {m['self_sim']}), re-enroll")
            for b in self.names[i + 1:]:
                s = float(self.centroids[a] @ self.centroids[b])
                if s > too_close:
                    out.append(f"{a} and {b} sound similar ({s:.2f}); expect confusions")
        return out

    # ---- identification ---------------------------------------------------------
    def score(self, emb):
        return {n: float(emb @ self.centroids[n]) for n in self.names}

    def tier(self, scores, outsiders=(), outsider_score=0.20):
        """One measurement -> (label, best, score, margin): label is a
        participant name, "?" (unsure: between outsider_score and min_score, or
        two people about equally close) or "x" (outsider: below outsider_score,
        or clearly one of `outsiders`, e.g. the experimenter or Furhat)."""
        label, s1, margin, _ = self.decide(scores)
        best = max(scores, key=scores.get) if scores else "?"
        if s1 < outsider_score or label in outsiders:
            return "x", best, s1, margin
        return label, best, s1, margin

    def decide(self, scores):
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        best, s1 = ranked[0]
        s2 = ranked[1][1] if len(ranked) > 1 else -1.0
        if s1 < self.min_score:
            return "?", s1, s1 - s2, "unknown voice"
        if s1 - s2 < self.min_margin:
            return "?", s1, s1 - s2, f"unsure ({best} vs {ranked[1][0]})"
        return best, s1, s1 - s2, ""

    def identify(self, audio):
        """Returns dict: label, score, margin, reason, scores, turns.
        `turns` lists (t0, t1, label) runs when a long segment holds several voices."""
        dur = len(audio) / SR
        if dur < self.min_dur:
            return {"label": "?", "score": 0.0, "margin": 0.0, "reason": f"too short ({dur:.1f} s)",
                    "scores": {}, "turns": []}
        wins = self.encoder.embed_windows(audio)
        whole = np.mean([e for _, _, e in wins], axis=0)
        scores = self.score(whole / np.linalg.norm(whole))
        label, s1, margin, reason = self.decide(scores)
        turns = []
        if len(wins) > 1:
            for t0, t1, e in wins:
                lab = self.decide(self.score(e))[0]
                if turns and turns[-1][2] == lab:
                    turns[-1] = (turns[-1][0], t1, lab)
                else:
                    turns.append((t0, t1, lab))
            if len({t[2] for t in turns if t[2] != "?"}) <= 1:
                turns = []
        return {"label": label, "score": s1, "margin": margin, "reason": reason,
                "scores": scores, "turns": turns}

    # ---- persistence ------------------------------------------------------------
    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path, names=np.array(self.names),
                 centroids=np.array([self.centroids[n] for n in self.names]),
                 meta=json.dumps(self.meta),
                 **{f"chunks_{i}": self.chunks[n] for i, n in enumerate(self.names)})

    def load(self, path):
        d = np.load(path, allow_pickle=False)
        self.names = [str(n) for n in d["names"]]
        self.centroids = {n: c for n, c in zip(self.names, d["centroids"])}
        self.chunks = {n: d[f"chunks_{i}"] for i, n in enumerate(self.names)}
        self.meta = json.loads(str(d["meta"]))
