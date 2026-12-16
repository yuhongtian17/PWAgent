"""Rebuild the evidence index from journaled fits and append-only review events."""

from collections import defaultdict
from statistics import median


def key(model):
    return ",".join(map(str, sorted(model)))


def stage_of(row):
    return "single_judge" if row["analysis_stage"] == "single_init" else row["analysis_stage"]


def delta(new, old):
    return {field: new[field] - old[field] for field in ("nll", "aic", "free_parameters")
            if new.get(field) is not None and old.get(field) is not None}


def brief(fit):
    fields = ("model", "backend", "stage", "operation", "single_check", "diagnostics",
              "broad_agreement", "nll", "aic", "free_parameters", "convergence",
              "net_interference", "largest_cancellation", "covariance", "edit", "delta",
              "effect", "paired_with", "revised_at", "evidence", "changes")
    return {k: fit[k] for k in fields if k in fit}


def priority(fit):
    return ({"pass": 0, "uncertain": 1, "fail": 2}[fit["single_check"]],
            fit["aic"] if fit.get("aic") is not None else float("inf"))


class History:
    """IDs identify physical attempts. Editing a judgment never creates an attempt."""

    def __init__(self, rounds):
        self.fits = {}
        self.ids = defaultdict(list)
        self.verified = set()
        self.feedback = []
        self.scans = []
        for row in rounds:
            guide = row.get("teacher")
            if not guide:
                continue
            if row["kind"] == "single" and row["backend"] == "tf_pwa":
                self.verified.add(row["selection"]["source"])
            # review() builds an interim index before the scan verdict is known.
            if row["kind"] == "scan" and "scan_supported" in guide:
                self.scans.append({"rd": row["rd"], "model": row["models"][0]["model"],
                                   "backend": row["backend"], "pass": guide["signal"] == "pass",
                                   "challenging_edits": guide["challenging_edits"]})
            for ident, fit in guide["fits"].items():
                entry = {**fit, "rd": row["rd"], "stage": stage_of(row),
                         "backend": row["backend"], "revisions": []}
                if ident in guide.get("effects", {}):
                    entry["effect"] = guide["effects"][ident]
                self.fits[ident] = entry
                if fit["model"]:
                    self.ids[key(fit["model"])].append(ident)
            for ident, change in guide.get("reassessments", {}).items():
                self.revise(ident, change, row["rd"])
            for response in row["selection"].get("responses", {}).values():
                if response["decision"] != "accept":
                    self.feedback.append({"rd": row["rd"], **response})

    def revise(self, ident, change, rd):
        old = self.fits[ident]
        if old["single_check"] != "uncertain" or old["rd"] >= rd:
            raise ValueError(f"Cannot reassess {ident} in round {rd}")
        old["revisions"].append({"rd": rd, **change})
        old.update({k: change[k] for k in ("diagnostics", "single_check", "broad_agreement", "evidence")})
        old.update(revised_at=rd, review_reason=change["summary"], changes=change["changes"])

    def count(self, model):
        return len(self.ids.get(key(model), ()))

    def related(self, model):
        """Exact repeats and all one-wave comparisons, including scan members."""
        wanted = set(model)
        return [i for i, f in self.fits.items() if f["model"]
                and len(wanted.symmetric_difference(f["model"])) <= 1]

    def bases(self):
        return {ident: f["model"] for ident, f in self.fits.items() if f["model"]}

    def eligible(self, stage):
        result = {}
        for ident, f in self.fits.items():
            if f["stage"] != stage or f["single_check"] != "pass" or not f["model"]:
                continue
            if stage == "single_judge" and (
                    f["backend"] != "fast" or ident in self.verified):
                continue
            result[ident] = f
        return result

    def context(self, focus=()):
        """Use stable global anchors and a question-specific subset, not a growing transcript."""
        ranking = sorted(self.fits, key=lambda i: priority(self.fits[i]))
        selected = set(focus)
        for status in ("pass", "uncertain", "fail"):
            selected.update([i for i in ranking if self.fits[i]["single_check"] == status][:4])
        selected.update(s["source"] for s in self.feedback[-8:] if "source" in s)
        return {
            "leaders_and_comparisons": {i: brief(self.fits[i]) for i in ranking if i in selected},
            "matched_edits": self.comparisons(),
            "recent_objections": self.feedback[-8:],
            "recent_scans": self.scans[-5:],
        }

    def comparisons(self):
        # One observation per wave set. Repeated attempts must not multiply the vote.
        results = defaultdict(list)
        for ids in self.ids.values():
            more = self.fits[ids[-1]]
            for wave in more["model"]:
                other = self.ids.get(key(set(more["model"]) - {wave}))
                if not other:
                    continue
                less = self.fits[other[-1]]
                diff = delta(more, less)
                if "aic" in diff:
                    results[wave].append(diff["aic"])
        return {str(w): {"pairs": len(ds), "lower_aic_with_wave": sum(d < 0 for d in ds),
                         "median_aic_with_minus_without": median(ds)}
                for w, ds in results.items()}

    def catalog(self):
        return {model: {"count": len(ids), "fit_ids": ids,
                        "latest_aic": self.fits[ids[-1]]["aic"],
                        "latest_check": self.fits[ids[-1]]["single_check"]}
                for model, ids in self.ids.items()}

    def index(self):
        models = self.catalog()
        for info in models.values():
            info["one_edit"] = {}
        for model, info in models.items():
            waves = set(self.fits[info["fit_ids"][0]]["model"])
            for wave in sorted(waves):
                reduced = key(waves - {wave})
                if reduced in models:
                    info["one_edit"][reduced] = -wave
                    models[reduced]["one_edit"][model] = wave
        return {"models": models, "fits": self.fits, "matched_edits": self.comparisons(),
                "objections": self.feedback, "scans": self.scans}
