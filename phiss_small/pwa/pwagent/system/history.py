"""Replay immutable batches into fit, model, selection and evidence indexes."""
from collections import defaultdict
from hashlib import sha256
from statistics import median


def model_id(model):
    """A nonempty wave set has one reversible ID under the journal's fixed catalog."""
    return "M" + "-".join(map(str, sorted(model))) if model else None


def stage_of(row):
    return "single_judge" if row["analysis_stage"] == "single_init" else row["analysis_stage"]


def is_proposal(row):
    return (row["selection"].get("method") == "student_proposals"
            and row["kind"] == "single" and row["backend"] == "fast")


def used(rounds, stage):
    return sum(is_proposal(r) and r["analysis_stage"] == stage for r in rounds)


def delta(new, old):
    return {field: new[field] - old[field] for field in ("nll", "aic", "free_parameters")
            if new.get(field) is not None and old.get(field) is not None}


def brief(fit):
    fields = ("model_id", "model", "backend", "stage", "operation", "single_check", "diagnostics",
              "broad_agreement", "nll", "aic", "free_parameters", "convergence",
              "net_interference", "largest_cancellation", "covariance", "edit", "delta",
              "effect", "significance", "paired_with", "revised_at", "evidence", "changes")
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
        self.waves = {}
        self.scan_ids = defaultdict(list)
        self.by_model = defaultdict(list)
        self.proposals = defaultdict(list)
        self.verified = set()
        self.feedback = []
        self.audits = []
        self.scans = []
        self.scanned = set()
        self.pending_baselines = []
        self.topic_log = {}
        self.observations = {}
        for row in rounds:
            for item in row["models"]:
                mid = model_id(item["model"])
                if not mid or item.get("model_id", mid) != mid:
                    raise ValueError(f"Bad planned model ID for {item['id']}")
                self.waves[mid] = sorted(item["model"])
            if row["kind"] == "scan":
                mid = model_id(row["models"][0]["model"])
                self.scanned.add(mid)
                self.scan_ids[mid].append(row["directory"])
            if is_proposal(row):
                for model in row["models"]:
                    self.proposals[model_id(model["model"])].append(model["id"])
            selection = row["selection"]
            self.observations.update(selection.get("observations", {}))
            if selection.get("method") == "student_baseline":
                self.pending_baselines = selection["remaining"]
            for topic, review in selection.get("reviews", {}).items():
                self.audits.append({"rd": row["rd"], "topic": topic, **review})
                self.topic_log[topic] = {"status": "reviewed", "rd": row["rd"],
                                         "version": review.get("version"), "decision": review["decision"]}
            for response in selection.get("responses", {}).values():
                if response["decision"] != "accept":
                    self.feedback.append({"rd": row["rd"], **response})
            guide = row.get("teacher")
            if not guide:
                continue
            if "topics" in guide:
                for name, event in self.topic_log.items():
                    if name not in guide["topics"] and event["status"] == "active":
                        event.update(status="retired", rd=row["rd"])
                for name, topic in guide["topics"].items():
                    self.topic_log[name] = {"status": "active", "rd": row["rd"], "version": topic.get("version")}
            if row["kind"] == "single" and row["backend"] == "tf_pwa":
                self.verified.add(selection["source"])
            if row["kind"] == "scan" and "scan_supported" in guide:
                self.scans.append({"model_id": mid, "blockers": guide.get("blockers"),
                                   "rd": row["rd"], "model": row["models"][0]["model"],
                                   "backend": row["backend"], "pass": guide.get("scan_passed"),
                                   "counts": guide.get("scan_counts"), "id": row["directory"],
                                   "summary": guide["summary"], "source": selection.get("reference_fit_id", selection.get("source")),
                                   "challenging_edits": guide["challenging_edits"]})
            for ident, fit in guide["fits"].items():
                mid = model_id(fit["model"])
                if (ident in self.fits or fit.get("model_id", mid) != mid
                        or fit.get("fit_id", ident) != ident):
                    raise ValueError(f"Duplicate or inconsistent fit identity: {ident}")
                entry = {**fit, "fit_id": ident, "model_id": mid, "rd": row["rd"],
                         "stage": stage_of(row), "origin": selection["method"],
                         "backend": row["backend"], "revisions": []}
                if row["kind"] == "scan":
                    entry.update(scan_id=row["directory"],
                                 baseline_model_id=model_id(row["models"][0]["model"]))
                if ident in guide.get("effects", {}):
                    entry["effect"] = guide["effects"][ident]
                self.fits[ident] = entry
                if fit["model"]:
                    self.waves[mid] = sorted(fit["model"])
                    self.by_model[mid].append(ident)
            for ident, change in guide.get("reassessments", {}).items():
                self.revise(ident, change, row["rd"])
            for ident, decision in guide.get("updated_effects", {}).items():
                self.fits[ident]["effect"] = decision
            for scan in self.scans:
                status = guide.get("scan_status", {}).get(scan["id"])
                if status:
                    scan.update({"blockers": status.get("blockers"), "pass": status["passed"], "counts": status["counts"],
                                 "challenging_edits": status["challenges"]})

    def revise(self, ident, change, rd):
        old = self.fits[ident]
        if old["rd"] >= rd or old.get("revised_at", -1) >= rd:
            raise ValueError(f"Cannot reassess {ident} in round {rd}")
        old["revisions"].append({"rd": rd, "previous": old["single_check"], **change})
        old.update({k: change[k] for k in ("diagnostics", "single_check", "broad_agreement",
                                           "evidence", "summary", "changes")})
        old["revised_at"] = rd

    def count(self, model):
        return len(self.proposals.get(model_id(model), ()))

    def related(self, model):
        wanted = set(model)
        return [i for i, f in self.fits.items() if f["model"]
                and len(wanted.symmetric_difference(f["model"])) <= 1]

    def eligible(self, stage, fallback=False):
        # The cap and the combined search consider every usable attempt, including
        # scan members, both backends, and results revised in a later stage.
        return {i: f for i, f in self.fits.items() if usable(f) and
                (fallback or stage == "combine_judge" or
                 (f["stage"] == stage and f["backend"] == "fast" and i not in self.verified
                  and f["single_check"] == "pass"))}

    def reference(self, mid):
        """Select a display fit, never a new identity or a synthetic combination of fits."""
        def order(i):
            fit = self.fits[i]
            score = priority(fit)
            starts = fit.get("convergence", {})
            return (not usable(fit), *score[:-1], round(score[-1], 8),
                    starts.get("failed") or 0, -(starts.get("near_best") or 0), i)
        return min(self.by_model.get(mid, ()), key=order, default=None)

    def resolve_fit(self, ref):
        """An explicit fit keeps its provenance, a model uses its current reference."""
        if isinstance(ref, str):
            ident = ref if ref in self.fits else self.reference(ref)
            if ident and self.fits[ident]["model"]:
                return ident
        raise ValueError(f"Unknown base {ref!r}. Use a model_index key or one of its fit_ids.")

    def resolve_model(self, ref):
        if not isinstance(ref, str):
            return None
        if ref in self.waves:
            return ref
        return self.fits.get(ref, {}).get("model_id")

    def unscanned(self):
        return {mid: record for mid, record in self.catalog().items()
                if record["eligible_baseline"]}

    def context(self, focus=()):
        reps = (self.reference(mid) for mid in self.by_model)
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
            "recent_scans": [{k:s[k] for k in ("id","model_id","model","pass","blockers")} for s in self.scans[-6:]],
            "scan_guidance": self.scan_guidance(),
        }

    def scan_guidance(self):
        """Signed changes are conditional leads. Never infer the unmeasured joint sigma."""
        guidance = []
        for scan in self.scans:
            moves = defaultdict(list)
            for ident, fit in self.fits.items():
                if not ident.startswith(scan["id"] + "/") or "effect" not in fit:
                    continue
                item = fit["effect"]
                moves[item["preference"]].append([abs(item["edit"]), item["sigma"]])
            base = set(scan["model"])
            target = sorted((base - {w for w,_ in moves["remove"]}) | {w for w,_ in moves["add"]})
            guidance.append({"scan": scan["id"], "model_id": scan["model_id"],
                             "model": sorted(base), "preferences": dict(moves),
                             "joint_model_id": model_id(target) if target != sorted(base) else None,
                             "joint_test": target if target and target != sorted(base) else None,
                             "joint_fit_ids": self.by_model.get(model_id(target), []) if target != sorted(base) else []})
        return guidance

    def matched(self):
        # One matched pair per distinct set pair. Prefer fast; never mix engines.
        results = defaultdict(list)
        by_engine = {k: {self.fits[i]["backend"]: i for i in ids if usable(self.fits[i])}
                     for k, ids in self.by_model.items()}
        for model, engines in by_engine.items():
            if not engines:
                continue
            waves = self.fits[next(iter(engines.values()))]["model"]
            for wave in waves:
                other = by_engine.get(model_id(set(waves) - {wave}), {})
                for engine in ("fast", "tf_pwa"):
                    if engine in engines and engine in other:
                        a, b = engines[engine], other[engine]
                        results[wave].append((a, b, delta(self.fits[a], self.fits[b]).get("aic")))
                        break
        return results

    def comparisons(self):
        results = self.matched()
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
                g["members"].setdefault(model_id(fit["model"]), []).append(ident)
        topics = {}
        for g in groups:
            members = g.pop("members")
            cases = [group[0] for group in members.values()]
            if len(cases) >= 3:
                examples = [min(cases, key=lambda i: priority(self.fits[i])), cases[-1], cases[0]]
                topics["shared@" + g["diagnosis"] + "@" + cases[0]] = {
                    **g, "distinct_models": len(cases), "examples": list(dict.fromkeys(examples)),
                    "members": [i for group in members.values() for i in group]}
        matched = self.matched()
        for wave, info in self.comparisons().items():
            if (info["nonconvergence_with"] - info["nonconvergence_without"] >= 2
                    and info["worse_examples"]):
                pairs = [[a,b] for a,b,_ in matched[int(wave)]
                         if self.fits[a]["diagnostics"]["nonconvergence"] == "present"
                         and self.fits[b]["diagnostics"]["nonconvergence"] != "present"]
                topics["stability@" + wave] = {"candidate": int(wave), **info,
                                              "examples": pairs[-1], "evidence_pairs": pairs}
            elif (info["aic_pairs"] >= 3 and info["lower_aic_with_wave"] == 0
                  and info["aic_cost_examples"]):
                pairs = [[a,b] for a,b,d in matched[int(wave)] if d is not None and d > 0]
                topics["cost@" + wave] = {"candidate": int(wave), **info,
                                         "examples": pairs[-1], "evidence_pairs": pairs}
        # Identical questions stay closed until the model evidence actually changes.
        active = {}
        for name, info in topics.items():
            ids = info.get("members") or [i for pair in info["evidence_pairs"] for i in pair]
            evidence = sorted({model_id(self.fits[i]["model"]) for i in ids})
            version = sha256(repr((evidence, info.get("overlap_GeV"), info.get("pairs"))).encode()).hexdigest()[:16]
            prior = self.topic_log.get(name, {})
            if prior.get("status") != "reviewed" or prior["version"] != version:
                active[name] = {**info, "version": version}
        return active

    def catalog(self):
        """Same model lookup for Teacher, Student, System and the persistent index."""
        result = {}
        for mid, waves in self.waves.items():
            ident = self.reference(mid)
            fit = self.fits.get(ident)
            result[mid] = {
                "model": waves, "fit_ids": list(self.by_model.get(mid, ())),
                "reference_fit_id": ident,
                "single_check": fit["single_check"] if fit else None,
                "student_count": len(self.proposals.get(mid, ())),
                "scan_ids": list(self.scan_ids.get(mid, ())),
                "eligible_baseline": bool(fit and usable(fit) and mid not in self.scanned),
            }
        return result

    def index(self):
        models = self.catalog()
        for model, info in models.items():
            info["one_edit"] = {}
            info["student_ids"] = self.proposals.get(model, [])
            info["by_operation"] = {}
            for ident in info["fit_ids"]:
                op = self.fits[ident]["operation"]
                info["by_operation"].setdefault(op, []).append(ident)
        for model, info in models.items():
            waves = set(info["model"])
            for wave in sorted(waves):
                reduced = model_id(waves - {wave})
                if reduced in models:
                    info["one_edit"][reduced] = -wave
                    models[reduced]["one_edit"][model] = wave
        return {"models": models, "fits": self.fits, "matched_edits": self.comparisons(),
                "student_selections": dict(self.proposals), "topics": self.topics(),
                "pending_baselines": self.pending_baselines, "topic_lifecycle": self.topic_log,
                "scanned_models": sorted(self.scanned), "student_reviews": self.audits, "objections": self.feedback, "scans": self.scans}
