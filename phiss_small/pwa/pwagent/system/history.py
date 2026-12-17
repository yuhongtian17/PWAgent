"""Replay immutable batches into fit, model, selection and evidence indexes."""
from collections import defaultdict
from statistics import median


def key(model):
    return ",".join(map(str, sorted(model)))


def stage_of(row):
    return "single_judge" if row["analysis_stage"] == "single_init" else row["analysis_stage"]


def is_proposal(row):
    return (row["analysis_stage"] in ("single_judge", "combine_judge")
            and row["kind"] == "single" and row["backend"] == "fast")


def used(rounds, stage):
    return sum(is_proposal(r) and r["analysis_stage"] == stage for r in rounds)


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
    flags = fit.get("diagnostics", {})
    failed = flags.get("nonconvergence") == "present"
    return ({"pass": 0, "uncertain": 1, "fail": 2}[fit["single_check"]],
            not fit.get("broad_agreement", True), failed,
            sum(x == "present" for x in flags.values()),
            sum(x == "uncertain" for x in flags.values()),
            fit["aic"] if fit.get("aic") is not None else float("inf"))


def stability_risk(fit):
    stats = fit.get("convergence", {})
    return bool(stats.get("failed") or stats.get("lower_failed")
                or stats.get("near_best") == 1)


def usable(fit):
    return bool(fit["model"] and fit.get("outcome") == "fitted" and fit.get("aic") is not None)


class History:
    """One record per physical attempt, one quota per sorted set across both stages."""

    def __init__(self, rounds):
        self.fits = {}
        self.ids = defaultdict(list)
        self.proposals = defaultdict(list)
        self.verified = set()
        self.feedback = []
        self.audits = []
        self.scans = []
        for row in rounds:
            if is_proposal(row):
                for model in row["models"]:
                    self.proposals[key(model["model"])].append(model["id"])
            selection = row["selection"]
            for topic, review in selection.get("reviews", {}).items():
                self.audits.append({"rd": row["rd"], "topic": topic, **review})
            for response in selection.get("responses", {}).values():
                if response["decision"] != "accept":
                    self.feedback.append({"rd": row["rd"], **response})
            guide = row.get("teacher")
            if not guide:
                continue
            if row["kind"] == "single" and row["backend"] == "tf_pwa":
                self.verified.add(selection["source"])
            if row["kind"] == "scan" and "scan_supported" in guide:
                self.scans.append({"rd": row["rd"], "model": row["models"][0]["model"],
                                   "backend": row["backend"], "pass": guide["signal"] == "pass",
                                   "summary": guide["summary"], "source": selection["source"],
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

    def revise(self, ident, change, rd):
        old = self.fits[ident]
        if old["rd"] >= rd or old.get("revised_at", -1) >= rd:
            raise ValueError(f"Cannot reassess {ident} in round {rd}")
        old["revisions"].append({"rd": rd, "previous": old["single_check"], **change})
        old.update({k: change[k] for k in ("diagnostics", "single_check", "broad_agreement",
                                           "evidence", "summary", "changes")})
        old["revised_at"] = rd

    def count(self, model):
        return len(self.proposals.get(key(model), ()))

    def related(self, model):
        wanted = set(model)
        return [i for i, f in self.fits.items() if f["model"]
                and len(wanted.symmetric_difference(f["model"])) <= 1]

    def bases(self):
        return {ident: f["model"] for ident, f in self.fits.items() if f["model"]}

    def eligible(self, stage, fallback=False):
        # The cap and the combined search consider every usable attempt, including
        # scan members, both backends, and results revised in a later stage.
        return {i: f for i, f in self.fits.items() if usable(f) and
                (fallback or stage == "combine_judge" or
                 (f["stage"] == stage and f["backend"] == "fast" and i not in self.verified
                  and f["single_check"] == "pass"))}

    def representatives(self):
        return {min(ids, key=lambda i: priority(self.fits[i])): model
                for model, ids in self.ids.items() if ids}

    def context(self, focus=()):
        reps = self.representatives()
        viable = sorted((i for i in reps if usable(self.fits[i])),
                        key=lambda i: priority(self.fits[i]))
        def stable(i):
            return not stability_risk(self.fits[i])
        lanes = {
            "closest": viable[:4],
            "stable": [i for i in viable if stable(i)][:3],
            "verify_stability": [i for i in viable if not stable(i)
                                 and self.fits[i]["diagnostics"]["nonconvergence"] != "present"
                                 and self.count(self.fits[i]["model"]) < 2][:3],
            "low_aic": sorted(viable, key=lambda i: self.fits[i]["aic"])[:3],
        }
        selected = dict.fromkeys(i for lane in lanes.values() for i in lane)
        return {
            "priorities": lanes,
            "leaders": {i: brief(self.fits[i]) for i in selected},
            "direct_comparisons": {i: brief(self.fits[i]) for i in sorted(set(focus)-selected.keys())},
            "matched_edits": self.comparisons(),
            "recent_objections": self.feedback[-6:],
            "recent_reviews": self.audits[-6:],
            "recent_scans": self.scans[-6:],
        }

    def comparisons(self):
        # One comparison per distinct set pair. Track instability beside likelihood.
        results = defaultdict(list)
        for ids in self.ids.values():
            more = self.fits[ids[-1]]
            for wave in more["model"]:
                other = self.ids.get(key(set(more["model"]) - {wave}))
                if other:
                    less = self.fits[other[-1]]
                    results[wave].append((ids[-1], other[-1], delta(more, less).get("aic")))
        summary = {}
        for wave, pairs in sorted(results.items()):
            ds = [d for _, _, d in pairs if d is not None]
            def bad(i):
                return self.fits[i]["diagnostics"]["nonconvergence"] == "present"
            worse = [(a, b) for a, b, _ in pairs if bad(a) and not bad(b)]
            summary[str(wave)] = {
                "pairs": len(pairs), "aic_pairs": len(ds),
                "lower_aic_with_wave": sum(d < 0 for d in ds),
                "median_aic_with_minus_without": median(ds) if ds else None,
                "nonconvergence_with": sum(bad(a) for a, _, _ in pairs),
                "nonconvergence_without": sum(bad(b) for _, b, _ in pairs),
                "worse_examples": [list(p) for p in worse[-2:]],
                "aic_cost_examples": [[a, b] for a, b, d in pairs if d is not None and d > 0][-2:],
            }
        return summary

    def topics(self):
        """Pool recurring rejection evidence once per model, not per repeated fit."""
        groups = []
        for ident, fit in self.fits.items():
            if not usable(fit) or fit["single_check"] != "fail":
                continue
            for name in ("underfitting", "overfitting", "pathological_interference"):
                if fit["diagnostics"][name] != "present":
                    continue
                proof = fit["evidence"][name]
                channel = proof.get("channel")
                waves = sorted(proof.get("waves", []))
                bounds = proof.get("range_GeV")
                for g in groups:
                    if (name, channel, waves) != (g["diagnosis"], g["channel"], g["waves"]):
                        continue
                    if bounds:
                        lo, hi = g["overlap_GeV"]
                        if max(lo, bounds[0]) >= min(hi, bounds[1]):
                            continue
                        g["overlap_GeV"] = [max(lo, bounds[0]), min(hi, bounds[1])]
                    break
                else:
                    g = {"diagnosis": name, "channel": channel, "waves": waves,
                         "overlap_GeV": bounds, "members": {}}
                    groups.append(g)
                g["members"].setdefault(key(fit["model"]), ident)
        topics = {}
        for g in groups:
            cases = list(g.pop("members").values())
            if len(cases) >= 3:
                examples = [min(cases, key=lambda i: priority(self.fits[i])), cases[-1], cases[0]]
                topics["shared@" + g["diagnosis"] + "@" + cases[0]] = {
                    **g, "distinct_models": len(cases), "examples": list(dict.fromkeys(examples))}
        for wave, info in self.comparisons().items():
            if (info["nonconvergence_with"] - info["nonconvergence_without"] >= 2
                    and info["worse_examples"]):
                topics["stability@" + wave] = {"candidate": int(wave), **info,
                                              "examples": info["worse_examples"][-1]}
            elif (info["aic_pairs"] >= 3 and info["lower_aic_with_wave"] == 0
                  and info["aic_cost_examples"]):
                topics["cost@" + wave] = {"candidate": int(wave), **info,
                                         "examples": info["aic_cost_examples"][-1]}
        return topics

    def catalog(self):
        return {model: {"student_count": len(self.proposals.get(model, [])),
                        "fit_ids": ids, "latest_aic": self.fits[ids[-1]]["aic"],
                        "latest_check": self.fits[ids[-1]]["single_check"]}
                for model, ids in self.ids.items()}

    def index(self):
        models = self.catalog()
        for model, info in models.items():
            info["one_edit"] = {}
            info["student_ids"] = self.proposals.get(model, [])
        for model, info in models.items():
            waves = set(self.fits[info["fit_ids"][0]]["model"])
            for wave in sorted(waves):
                reduced = key(waves - {wave})
                if reduced in models:
                    info["one_edit"][reduced] = -wave
                    models[reduced]["one_edit"][model] = wave
        return {"models": models, "fits": self.fits, "matched_edits": self.comparisons(),
                "student_selections": dict(self.proposals), "topics": self.topics(),
                "student_reviews": self.audits, "objections": self.feedback, "scans": self.scans}
