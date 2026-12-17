"""Offline contracts and full journal/review/scan/rollback integration, no network."""
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pwagent.student import student_prompt as student
from pwagent.student.student_api_validator import proposals
from pwagent.system.history import History, used
from pwagent.system.inference import infer, parser, next_batch
from pwagent.system.json_writer import write_json, write_states
from pwagent.system.launch_fit import PWA_DIR, prepare_tasks, plan
from pwagent.system.resume import verify_history
from pwagent.system.utils import ask, checked_answer, expand, read_json, select_file, trajectory_file
from pwagent.teacher import teacher_prompt as teacher
from pwagent.teacher.teacher_main import assess, decide, global_rank, review_queue, screen_history
from pwagent.teacher.teacher_api_validator import DIAGNOSTICS, history_screen, scan_decision, validate_fit


def assessment(status="absent", changes=None):
    flags = dict.fromkeys(DIAGNOSTICS, "absent")
    flags["overfitting"] = status
    evidence = {}
    if status == "uncertain":
        evidence["overfitting"] = {"for": "extra peak in kk", "against": "Dalitz band agrees"}
    return {"diagnostics": flags, "broad_agreement": True, "summary": "Projection comparison.",
            "evidence": evidence, "changes": changes or {}}


def effect(value):
    entry = {"effect": value, "reason": "matched projections"}
    if value == "uncertain":
        entry["conflict"] = {"for": "mass improved", "against": "angular shape worsened"}
    return entry


class Rules(unittest.TestCase):
    def test_prompt_examples(self):
        for prompt in (teacher.FIT, teacher.HISTORY, teacher.SINGLE, teacher.SCAN, teacher.RANK,
                       student.INITIAL, student.READ, student.PROPOSE):
            self.assertIsInstance(json.loads(prompt.splitlines()[-1]), dict)
        with self.assertWarns(UserWarning):
            self.assertEqual(checked_answer('html {"a":2,}', lambda a: a), {"a": 2})

    def test_conflicts_and_pairs(self):
        product = {"model": [1, 2], "success": True,
                   "random_starts": {"nonconvergence": "absent"}}
        old = validate_fit(assessment(), product, .2)
        with self.assertRaisesRegex(ValueError, "changes.overfitting"):
            validate_fit(assessment("uncertain"), product, .2, old)
        for s in ("present", "uncertain"):
            with self.assertRaises(ValueError):
                validate_fit({**assessment(s), "evidence": {}}, product, .2)
        reply = assessment("present")
        reply["evidence"]["overfitting"] = {"channel": "kk", "range_GeV": [1.5, 1.6],
                                             "reason": "spurious peak"}
        self.assertEqual(validate_fit(reply, product, .2)["single_check"], "fail")
        product["random_starts"]["nonconvergence"] = "present"
        self.assertEqual(validate_fit(assessment(), product, .2)["single_check"], "fail")

    def test_scan_minority_direction_and_effect_changes(self):
        def run(size, unknown, threshold, subjective=False):
            fits = {str(i): {"operation": "add", "single_check": "pass", "edit": i + 1}
                    for i in range(size)}
            reply = {"uncertain_is_minority": subjective,
                     "effects": {k: effect("uncertain" if int(k) < unknown else "not_significant")
                                 for k in fits}}
            return scan_decision(reply, fits, threshold)["scan_supported"]
        self.assertTrue(run(26, 5, .2))
        self.assertFalse(run(26, 6, .2, True))
        self.assertFalse(run(5, 1, .2, True))
        self.assertTrue(run(5, 1, 0, True))
        self.assertFalse(run(5, 1, -1))
        fits = {"a": {"operation": "add", "single_check": "pass", "edit": 1},
                "b": {"operation": "drop", "single_check": "pass", "edit": -2}}
        answer = {"effects": {"a": effect("significant"), "b": effect("not_significant")},
                  "uncertain_is_minority": True}
        self.assertEqual(scan_decision(answer, fits, .2)["challenging_edits"], [1, -2])
        fast = {"a": effect("not_significant"), "b": effect("significant")}
        with self.assertRaisesRegex(ValueError, "change_reason"):
            scan_decision(answer, fits, .2, fast)
        answer["effects"]["a"] = {"effect": "uncertain", "reason": "no evidence"}
        with self.assertRaisesRegex(ValueError, "uncertain"):
            scan_decision(answer, fits, .2)

    def test_interference_requires_components_and_directions(self):
        fit = {"model": [1, 2], "success": True, "random_starts": {}}
        reply = assessment()
        reply["diagnostics"]["pathological_interference"] = "present"
        reply["evidence"]["pathological_interference"] = {"waves": [2, 2], "reason": "large cross term"}
        with self.assertRaisesRegex(ValueError, "repeated wave"):
            validate_fit(reply, fit, 0, names=["Ap/m", "B"])
        reply["evidence"]["pathological_interference"]["waves"] = [1, 1]
        self.assertEqual(validate_fit(reply, fit, 0, names=["Ap/m", "B"])["single_check"], "fail")

    def test_reopened_original_needs_matching_fast_pass(self):
        hist = History([])
        hist.fits = {"fast": {"model": [1], "backend": "fast", "stage": "single_judge",
                              "single_check": "pass"},
                     "original": {"model": [1], "backend": "tf_pwa", "stage": "single_judge",
                                  "single_check": "uncertain", "rd": 2, "paired_with": "fast",
                                  "revisions": []}}
        hist.verified.add("fast")
        guide = {"analysis_stage": "single_judge", "fits": {},
                 "reassessments": {"original": {}}}
        decide({"kind": "single"}, guide, hist, self.fail)
        self.assertEqual(guide["signal"], "retry")
        hist.revise("original", {**assessment(), "single_check": "pass"}, 3)
        decide({"kind": "single"}, guide, hist, self.fail)
        self.assertEqual(guide["signal"], "verified")
        self.assertEqual(guide["verified_source"]["id"], "original")

    def test_history_count_and_preserve_valid_controls(self):
        hist = History([])
        hist.fits["a"] = {"model": [1]}
        hist.ids["1"] = ["a"]
        hist.proposals["1"] = ["a"]
        saved = set()

        def check(*edits):
            return proposals({"models": [{"base": "a", "edit": e, "reason": "control"}
                                          for e in edits], "responses": {}, "reviews": {}, "rationale": "test"},
                             ["A", "B", "C"], hist, {"suggestions": []}, saved)

        self.assertEqual(check([])["models"][0]["prior_count"], 1)
        hist.proposals["1"].append("b")
        with self.assertRaisesRegex(ValueError, "previous Student selections"):
            check([2], [])
        with self.assertRaisesRegex(ValueError, "Restore"):
            check([3])
        self.assertEqual(len(check([2], [3])["models"]), 2)


class EvidenceTests(unittest.TestCase):
    def test_empty_drop_needs_no_synthetic_fit_or_gpt(self):
        record = {"operation": "drop", "model": []}
        result = assess(None, None, None, [], {}, "empty", record, {})
        self.assertEqual(result["single_check"], "fail")
        self.assertEqual(result["diagnostics"]["nonconvergence"], "not_applicable")
        with self.assertWarns(UserWarning):
            verdict = scan_decision({"effects": {"empty": effect("not_significant")},
                                     "uncertain_is_minority": True},
                                    {"empty": {**record, **result, "edit": -1}}, .2)
        self.assertTrue(verdict["scan_supported"])

    def test_stateless_retry(self):
        args = parser().parse_args(["--api-key", "offline"])
        calls = []

        def respond(req, **kwargs):
            body = json.loads(req.data)
            self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
            ctx = json.loads(body["messages"][1]["content"][0]["text"])
            self.assertEqual(ctx["model"], [1])
            if calls:
                self.assertIn("summary", ctx["validation_errors"][0])
                self.assertNotIn("PRIVATE_REPLY", str(body))
            calls.append(ctx)
            reply = assessment()
            if len(calls) == 1:
                del reply["summary"]
                reply["unused"] = "PRIVATE_REPLY"
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode())

        product = {"model": [1], "success": True, "random_starts": {}}
        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp, patch("pwagent.system.utils.urlopen", respond):
            result = ask(args, Path(tmp)/"test.json", [], "test", teacher.FIT, product, [],
                         lambda a: validate_fit(a, product, 0))
        self.assertEqual(result["single_check"], "pass")
        self.assertEqual(len(calls), 2)

    @staticmethod
    def batch(rd, stage, kind, backend, models, fail=True):
        row = plan(rd, stage, kind, backend, {"method": "select", "source": "source",
                   "models": [{"model": m, "edit": []} for m in models]})
        fits = {}
        for m in row["models"]:
            item = assessment("present" if fail else "absent")
            if fail:
                item["evidence"] = {"overfitting": {"channel": "kk", "range_GeV": [1, 2],
                                                     "reason": "localized feature"}}
            fits[m["id"]] = {**item, "model": m["model"], "operation": "single",
                             "single_check": "fail" if fail else "pass",
                             "outcome": "fitted", "aic": -rd}
        row["teacher"] = {"fits": fits}
        return row

    def test_quota_and_cross_stage_revision(self):
        rounds = [self.batch(0, "single_init", "single", "fast", [[1]]),
                  self.batch(1, "single_judge", "single", "fast", [[1]]),
                  self.batch(2, "single_judge", "single", "tf_pwa", [[1]]),
                  self.batch(3, "combine_judge", "scan", "fast", [[1]]),
                  self.batch(4, "combine_judge", "scan", "tf_pwa", [[1]])]
        hist = History(rounds)
        self.assertEqual(hist.count([1]), 1)
        self.assertEqual(hist.topics(), {})
        self.assertEqual(len(hist.context()["leaders"]), 1)
        item = self.batch(5, "combine_judge", "single", "fast", [[1], [1, 2]], False)
        fits = {k: {**f, "backend": "fast"} for k, f in item["teacher"]["fits"].items()}
        queue = review_queue(hist, fits, {})
        self.assertEqual(len(queue), 1)
        ident, links, _ = queue[0]
        item["teacher"]["reassessments"] = {
            ident: {**assessment(changes={"overfitting": "new matched evidence"}),
                    "single_check": "pass", "compared_with": links}}
        both = History(rounds+[item])
        self.assertEqual(both.count([1]), 2)
        self.assertEqual(len(both.eligible("combine_judge")), 7)
        self.assertEqual(both.fits[ident]["single_check"], "pass")
        self.assertEqual(used(rounds+[item], "combine_judge"), 1)
        self.assertEqual(used(rounds+[item], "single_judge"), 1)

    def test_matched_stability_and_cost_flags(self):
        models = [[1], [2], [3], [1, 4], [2, 4], [3, 4], [1, 5], [2, 5]]
        row = self.batch(1, "single_judge", "single", "fast", models)
        for f in row["teacher"]["fits"].values():
            if 4 in f["model"]:
                f["aic"] += 1
            if 5 in f["model"]:
                f["diagnostics"]["nonconvergence"] = "present"
        topics = History([row]).topics()
        self.assertIn("cost@4", topics)
        self.assertIn("stability@5", topics)

    def test_teacher_checks_every_page_and_can_request_more_than_three(self):
        rows = [self.batch(rd, "single_judge", "single", "fast",
                           [[20*rd+i] for i in range(1, 21)]) for rd in range(3)]
        hist = History(rows)
        fresh = self.batch(3, "single_judge", "single", "fast", [[100]])["teacher"]["fits"]
        visited = []
        def screen(args, path, audit, step, prompt, ctx, images, validate):
            self.assertEqual(prompt, teacher.HISTORY)
            self.assertFalse(images)
            self.assertEqual(set(ctx["new_fits"]), set(fresh))
            cases = list(ctx["historical_fits"])
            visited.extend(cases)
            response = {"summary": "fresh counterexamples", "keep": cases[4:],
                        "reopen": {i: {"compared_with": list(fresh), "reason": "compare shapes"}
                                   for i in cases[:4]}}
            return validate(response)
        with patch("pwagent.teacher.teacher_main.ask", screen):
            pages = screen_history(None, None, [], {}, hist, fresh, {})
        self.assertCountEqual(visited, hist.fits.keys())
        self.assertEqual([len(p["reopen"]) for p in pages], [4, 4])

    def test_history_screen_rejects_incomplete_or_stale_claims(self):
        old = {"a": {"outcome": "fitted", "previous_controls": ["prior"]}}
        decision = {"keep": [], "reopen": {}, "summary": "check"}
        with self.assertRaisesRegex(ValueError, "Missing"):
            history_screen(decision, old, {"new"})
        decision["reopen"]["a"] = {"compared_with": ["prior"], "reason": "old evidence"}
        with self.assertRaisesRegex(ValueError, "fresh"):
            history_screen(decision, old, {"prior"})
        with self.assertRaisesRegex(ValueError, "distinct IDs"):
            history_screen(decision, old, {"new"})
        with self.assertRaisesRegex(ValueError, "both"):
            history_screen({**decision, "keep": ["a"]}, old, {"new"})

    def test_mandatory_review_and_evidence_dedup(self):
        hist = History([self.batch(0, "single_init", "single", "fast", [[1], [2], [3]])])
        topics = hist.topics()
        self.assertEqual(len(topics), 1)
        topic, = topics
        a, b = topics[topic]["examples"][:2]
        guide = {"topics": topics, "suggestions": []}
        reply = {"rationale": "alternative", "models": [{"base": a, "edit": [], "reason": "test"}],
                 "responses": {}, "reviews": {}}
        with self.assertRaisesRegex(ValueError, "reviews"):
            proposals(reply, ["A", "B", "C"], hist, guide, set())
        reply["reviews"][topic] = {"decision": "challenge", "fit_ids": [a,b],
                                    "reason": "same sample", "counterevidence": "common missing shape",
                                    "implication": "check the deletion"}
        selection = proposals(reply, ["A", "B", "C"], hist, guide, set())
        queue = review_queue(hist, {}, selection)
        self.assertEqual(len(queue), 2)
        for ident, links, _ in queue:
            hist.revise(ident, {**assessment(), "single_check": "pass", "compared_with": links}, 1)
        self.assertFalse(review_queue(hist, {}, selection))

    def test_global_rank_includes_all_and_caps(self):
        args = parser().parse_args([])
        self.assertEqual((args.single_judge_max_rd, args.combine_judge_max_rd, args.verify_scan),
                         (30, 5, False))
        pool = {str(i): {"model": [i]} for i in range(1, 151)}
        seen = set()
        def pick(batch, phase):
            seen.update(batch)
            self.assertLessEqual(len(batch), 48)
            return {"source": min(batch, key=int)}
        self.assertEqual(global_rank(pool, pick)["source"], "1")
        self.assertEqual(seen, set(pool))
        guide = {"analysis_stage": "single_judge"}
        hist = History([self.batch(0, "single_init", "single", "fast", [[1]])])
        decide({"kind": "single"}, guide, hist, lambda e: {"model": [1], "source": next(iter(e))}, True)
        self.assertEqual(guide["signal"], "fallback")
        scan = next_batch(None, [], [{"teacher": guide, "kind": "single"}], args)
        self.assertEqual((scan["kind"], scan["backend"], scan["analysis_stage"]),
                         ("scan", "fast", "combine_judge"))
        scan["teacher"] = {"analysis_stage": "combine_judge", "signal": "pass"}
        self.assertIsNone(next_batch(None, [], [scan], args))
        args.verify_scan = True
        self.assertEqual(next_batch(None, [], [scan], args)["backend"], "tf_pwa")
        scan["teacher"]["signal"] = "retry"
        args.combine_judge_max_rd = 0
        with self.assertRaisesRegex(RuntimeError, "No passing scan"):
            next_batch(None, [], [scan], args)

    def test_charts_and_single_cap(self):
        calls = []
        def mock(req, **kwargs):
            messages = json.loads(req.data)["messages"]
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            prompt = messages[0]["content"]
            ctx = json.loads(messages[1]["content"][0]["text"])
            self.assertFalse(any(v in str(ctx) for v in ("source_data", "momentum_files",
                                                         "event_weights", "0.11478293", "SENSITIVE")))
            calls.append(prompt)
            if prompt == student.INITIAL:
                self.assertEqual(messages[1]["content"][-1]["type"], "image_url")
                reply = {"edit": [1, 2, 3], "rationale": "select all available candidates"}
            elif prompt == teacher.FIT:
                reply = assessment()
                if ctx["rd"] == 0:
                    reply["broad_agreement"] = False
                reply["changes"] = {"broad_agreement": "comparison corrects first impression"}
            elif prompt == teacher.HISTORY:
                reply = {"keep": list(ctx["historical_fits"]), "reopen": {}, "summary": "No revision."}
            elif prompt == teacher.RANK:
                self.assertTrue(ctx["single_limit"])
                reply = {"source": "output_1/model_0001", "rationale": "best near-pass"}
            elif prompt == teacher.SINGLE:
                reply = {"summary": "control", "suggestions": []}
            elif prompt == student.READ:
                reply = {"observations": {k: "success" for k in ctx["files"]}}
            elif prompt == student.PROPOSE:
                reply = {"responses": {}, "reviews": {}, "rationale": "stability",
                         "models": [{"base": "output_0/model_0001", "edit": [-1], "reason": "test"}]}
            elif prompt == teacher.SCAN:
                reply = {"summary": "acceptable", "suggestions": [], "uncertain_is_minority": True,
                         "effects": {i: effect("significant" if f["operation"] == "drop"
                                                else "not_significant")
                                     for i, f in ctx["fits"].items() if f["operation"] != "baseline"}}
            else:
                self.fail("unexpected prompt")
            return io.BytesIO(json.dumps({"choices":[{"message":{"content":json.dumps(reply)}}]}).encode())

        def fit(pwa, row, names, args):
            Workflow.mock_fit(pwa, row, names, args)
            if row["kind"] == "single":
                with (pwa/row["models"][0]["id"]/"fit.log").open("a") as log:
                    log.write("SENSITIVE\n")

        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp, \
                patch("pwagent.system.utils.urlopen", mock), \
                patch("pwagent.system.inference.launch_fit", fit):
            root = Path(tmp)
            config = root/"config"
            config.mkdir()
            shutil.copytree(PWA_DIR/"tool", root/"tool")
            write_states(config/"States_phiss_all.yaml", expand(["A","B","C"]))
            write_states(config/"Resonances.yaml", {})
            write_states(config/"config_phiss.yaml", {"data": {"dat_order": ["phi","kp","km"],
                         "data": [["data.dat"]], "data_weight": ["weights.dat"]}})
            (root/"data.dat").write_text("1.1 0.11478293 0 0\n0.7 0 0 0\n0.8 0 0 0\n"*5)
            (root/"weights.dat").write_text("1\n1\n1\n1\n-1\n")
            args = parser().parse_args(["--api-key","offline","--data-dir",tmp,
                                        "--single_judge_max_rd","1"])
            best = infer(args, root)
            self.assertTrue(best.exists())
            self.assertIn(student.INITIAL, calls)
            rows = read_json(trajectory_file(root))["rounds"]
            self.assertEqual([row["teacher"]["signal"] for row in rows], ["retry", "fallback", "pass"])
            self.assertTrue(all(row["backend"]=="fast" for row in rows))
            verify_history(root, ["A","B","C"], rows)


class Workflow(unittest.TestCase):
    def mock_api(self, req, **kwargs):
        messages = json.loads(req.data)["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        prompt = messages[0]["content"]
        ctx = json.loads(messages[1]["content"][0]["text"])
        rd = ctx.get("rd")
        if prompt == teacher.FIT:
            self.assertNotIn("history", ctx)
            self.assertNotIn("selection", ctx)
            if "reassessing" in ctx:
                if rd == 1:
                    self.assertIn("output_1/model_0001", ctx["comparisons"])
                response = assessment(changes={"overfitting": "Matched deletion excludes redundancy."})
            elif rd == 0:
                response = assessment("uncertain")
            else:
                if ctx["backend"] == "tf_pwa":
                    self.assertEqual(ctx["fast_counterpart"]["original_minus_fast"]["aic"], 0)
                    self.assertEqual(ctx["previous_assessment"]["single_check"], "pass")
                response = assessment()
        elif prompt == teacher.HISTORY:
            previous = list(ctx["historical_fits"])
            self.assertNotIn("selection", ctx)
            response = {"summary": "Review a prior interpretation.", "keep": previous, "reopen": {}}
            if rd == 1:
                self.assertEqual(previous, ["output_0/model_0001"])
                response["keep"] = []
                response["reopen"][previous[0]] = {
                    "compared_with": list(ctx["new_fits"]),
                    "reason": "A different wave set exhibits the same local feature."}
        elif prompt == teacher.SINGLE:
            response = {"summary": "consider a matched test", "suggestions": []}
            if rd == 0:
                response["suggestions"].append({"action": "fit", "base": "output_0/model_0001",
                    "edit": [-1], "files": ["output_0/model_0001/fit.log"], "reason": "test deletion"})
        elif prompt == teacher.RANK:
            ident = "output_0/model_0001" if rd == 1 else "output_4/model_0001"
            self.assertIn(ident, ctx["eligible"])
            response = {"source": ident, "rationale": "cross-checked model"}
        elif prompt == teacher.SCAN:
            self.assertNotIn(rd, [s["rd"] for s in ctx["history"]["recent_scans"]])
            if rd == 6:
                self.assertEqual(len(ctx["paired_effects"]), 3)
            response = {"summary": "compare to baseline", "suggestions": [],
                        "uncertain_is_minority": True, "effects": {
                            i: effect("significant" if rd == 3 or f["operation"] == "drop"
                                      else "not_significant")
                            for i, f in ctx["fits"].items() if f["operation"] != "baseline"}}
        elif prompt == student.READ:
            response = {"observations": {k: "Complete starts." for k in ctx["files"]}}
        elif prompt == student.PROPOSE:
            self.assertEqual(len(ctx["guide"]["suggestions"]), 1)
            if rd == 4:
                self.assertEqual(ctx["model_index"]["1,2"]["student_count"], 0)
                self.assertEqual(len(ctx["model_index"]["1,2"]["fit_ids"]), 4)
            response = {"responses": {"1": {"decision": "reject", "reason": "shared residual"}},
                        "rationale": "independent control", "reviews": {}, "models": [{
                            "base": "output_0/model_0001", "edit": [3] if rd == 1 else [-1, 3],
                            "reason": "use the historical branch"}]}
        else:
            self.fail("unexpected API prompt")
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(response)}}]}).encode())

    @staticmethod
    def mock_fit(pwa, row, names, args):
        for _, folder in prepare_tasks(pwa, row, names, args):
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / "final_params.json", {"status": {"success": True, "NLL": -10, "Ndf": 2}})
            (folder / "fit.log").write_text("".join(f"Fit {i}/25: success=True, NLL=-10\n"
                                                    for i in range(1, 26)), encoding="utf-8")

    def test_distant_old_fail_advances_when_all_new_models_fail(self):
        names = ["A", "B", "C"]
        args = parser().parse_args(["--api-key", "offline"])
        def respond(req, **kwargs):
            messages = json.loads(req.data)["messages"]
            prompt = messages[0]["content"]
            ctx = json.loads(messages[1]["content"][0]["text"])
            if prompt == teacher.FIT and ctx["rd"] in (0, 1) and "reassessing" not in ctx:
                reply = assessment("present")
                reply["evidence"]["overfitting"] = {
                    "channel": "kk", "range_GeV": [1, 2], "reason": "possible extra structure"}
            elif prompt == student.PROPOSE:
                self.assertEqual(ctx["rd"], 1)
                reply = {"responses": {"1": {"decision": "reject", "reason": "independent control"}},
                         "reviews": {}, "reopen": [], "rationale": "unrelated branch",
                         "models": [{"base": "output_0/model_0001", "edit": [-1, -2, 3],
                                     "reason": "control with no common waves"}]}
            elif prompt == teacher.SCAN:
                reply = {"summary": "pass", "suggestions": [], "uncertain_is_minority": True,
                         "effects": {i: effect("significant" if f["operation"] == "drop"
                                                else "not_significant")
                                     for i, f in ctx["fits"].items() if f["operation"] != "baseline"}}
            else:
                return self.mock_api(req, **kwargs)
            return io.BytesIO(json.dumps({"choices":[{"message":{"content":json.dumps(reply)}}]}).encode())

        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp, \
                patch("pwagent.system.utils.urlopen", respond), \
                patch("pwagent.system.inference.launch_fit", self.mock_fit):
            root = Path(tmp)
            (root/"config").mkdir()
            shutil.copytree(PWA_DIR/"tool", root/"tool")
            for file in ("Resonances.yaml", "config_phiss.yaml"):
                shutil.copy2(PWA_DIR/"config"/file, root/"config")
            write_states(root/"config/States_phiss_all.yaml", expand(names))
            write_states(root/"config/States_phiss_fix_init.yaml", expand(names, [1, 2]))
            infer(args, root)
            rows = read_json(trajectory_file(root))["rounds"]
            verify_history(root, names, rows)
            first = "output_0/model_0001"
            self.assertEqual([r["teacher"]["signal"] for r in rows],
                             ["retry", "selected", "verified", "pass"])
            self.assertEqual(rows[0]["teacher"]["fits"][first]["single_check"], "fail")
            self.assertEqual(rows[1]["teacher"]["fits"]["output_1/model_0001"]["single_check"], "fail")
            self.assertEqual(rows[1]["teacher"]["reassessments"][first]["single_check"], "pass")
            self.assertEqual(rows[2]["selection"]["source"], first)
            self.assertEqual(rows[2]["backend"], "tf_pwa")
            self.assertEqual(rows[3]["models"][0]["model"], [1, 2])
            self.assertEqual(History(rows).count([1,2]), 0)

    def test_historical_reassessment_paired_scan_and_resume(self):
        names = ["A", "B", "C"]
        args = parser().parse_args(["--api-key", "offline", "--verify-scan"])
        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp, \
                patch("pwagent.system.utils.urlopen", self.mock_api), \
                patch("pwagent.system.inference.launch_fit", self.mock_fit):
            root = Path(tmp)
            (root / "config").mkdir()
            shutil.copytree(PWA_DIR / "tool", root / "tool")
            for config in ("Resonances.yaml", "config_phiss.yaml"):
                shutil.copy2(PWA_DIR / "config" / config, root / "config")
            write_states(root / "config/States_phiss_all.yaml", expand(names))
            write_states(root / "config/States_phiss_fix_init.yaml", expand(names, [1, 2]))
            infer(args, root)
            rounds = read_json(trajectory_file(root))["rounds"]
            self.assertEqual([r["teacher"]["signal"] for r in rounds],
                             ["retry", "selected", "verified", "retry", "selected", "pass", "pass"])
            self.assertEqual(rounds[0]["teacher"]["fits"]["output_0/model_0001"]["single_check"], "uncertain")
            self.assertTrue((root / "config/States_phiss_fix_best.yaml").exists())
            index = read_json(select_file(root))
            self.assertEqual(index["fits"]["output_0/model_0001"]["single_check"], "pass")
            self.assertEqual(index["models"]["1,2"]["one_edit"]["1,2,3"], 3)
            self.assertEqual(len(index["objections"]), 2)
            verify_history(root, names, rounds)
            args.auto_resume = True
            select_file(root).unlink()
            with patch("pwagent.system.utils.urlopen", side_effect=AssertionError("replayed review")):
                infer(args, root)
            self.assertEqual(index, read_json(select_file(root)))
            args.auto_resume = False
            args.resume = 2
            infer(args, root)
            self.assertEqual(index["models"], read_json(select_file(root))["models"])


if __name__ == "__main__":
    unittest.main()
