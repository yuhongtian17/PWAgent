"""Offline contracts and full journal/review/scan/rollback integration, no network."""
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pwagent.student import student_prompt as student
from pwagent.student.student_api_validator import proposals, initial
from pwagent.system.history import History, used
from pwagent.system.memory import WORKFLOW, knowledge
from pwagent.system.significance import compare
from pwagent.teacher.teacher_utils import read_trials
from pwagent.system.inference import infer, parser
from pwagent.system.json_writer import write_json, write_states
from pwagent.system.launch_fit import PWA_DIR, prepare_tasks, plan
from pwagent.system.resume import verify_history
from pwagent.system.utils import ask, checked_answer, expand, read_json, select_file, trajectory_file
from pwagent.teacher import teacher_prompt as teacher
from pwagent.teacher.teacher_main import global_rank, review_queue, screen_history
from pwagent.teacher.teacher_api_validator import DIAGNOSTICS, classify_effect, history_screen, scan_decision, validate_fit


def assessment(status="absent", changes=None):
    flags = dict.fromkeys(DIAGNOSTICS, "absent")
    flags["overfitting"] = status
    evidence = {}
    if status == "uncertain":
        evidence["overfitting"] = {"for": "extra peak in kk", "against": "Dalitz band agrees"}
    return {"diagnostics": flags, "broad_agreement": True, "summary": "Projection comparison.",
            "evidence": evidence, "changes": changes or {}}


class Rules(unittest.TestCase):
    def test_prompt_examples(self):
        for prompt in (teacher.FIT, teacher.HISTORY, teacher.SINGLE, teacher.SCAN, teacher.SCAN_GUIDE, teacher.RANK,
                       teacher.POST, student.BASELINE, student.INITIAL, student.READ, student.PROPOSE):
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

    def test_interference_requires_components_and_directions(self):
        fit = {"model": [1, 2], "success": True, "random_starts": {}}
        reply = assessment()
        reply["diagnostics"]["pathological_interference"] = "present"
        reply["evidence"]["pathological_interference"] = {"waves": [2, 2], "reason": "large cross term"}
        with self.assertRaisesRegex(ValueError, "repeated wave"):
            validate_fit(reply, fit, 0, names=["Ap/m", "B"])
        reply["evidence"]["pathological_interference"]["waves"] = [1, 1]
        self.assertEqual(validate_fit(reply, fit, 0, names=["Ap/m", "B"])["single_check"], "fail")

    def test_history_count_and_preserve_valid_controls(self):
        hist = History([])
        hist.fits["a"] = {"model": [1]}
        hist.by_model["M1"] = ["a"]
        hist.proposals["M1"] = ["a"]

        def check(*edits):
            return proposals({"models": [{"base": "a", "edit": e, "reason": "control"}
                                          for e in edits], "responses": {}, "reviews": {}, "rationale": "test"},
                             ["A", "B", "C"], hist, {"suggestions": []})

        self.assertEqual(check([])["models"][0]["prior_count"], 1)
        hist.proposals["M1"].append("b")
        with self.assertWarnsRegex(UserWarning, "already proposed"):
            result = check([2], [])
        self.assertEqual([r["model"] for r in result["models"]], [[1, 2]])
        with self.assertWarns(UserWarning), self.assertRaisesRegex(ValueError,"at least one"):
            check([])

    def test_sigma_and_limits(self):
        args = parser().parse_args([])
        self.assertEqual((args.single_judge_max_rd, args.combine_judge_max_rd), (30,10))
        for op,threshold in [("drop",3.), ("add",5.)]:
            for high in (False,True):
                for improved in (True,False):
                    for difficult in (True,False):
                        sigma = threshold + (0.01 if high else 0.)
                        basic = "significant" if high else "not_significant"
                        support = (op=="drop") == high
                        flag = "present" if difficult else "absent"
                        self.assertEqual(classify_effect(op, sigma, threshold, flag, improved),
                            ("uncertain" if (improved if support else difficult) else basic))
            self.assertEqual(classify_effect(op,None,threshold,"present",False),"pending_review")
        fits, effects = {}, {}
        for i in range(13):
            drop = i<5
            fits[str(i)] = dict(operation="drop" if drop else "add",edit=-i if drop else i,
                single_check="fail",diagnostics={"nonconvergence":"absent"},
                significance={"sigma":4.})
            effects[str(i)] = dict(clear_improvement=i in (0,6),reason="check")
        result = scan_decision({"effects":effects},fits,args)
        self.assertFalse(result["scan_supported"])
        self.assertTrue(result["scan_counts"]["add"]["passed"])
        args.unctn_drop_thr=.21
        self.assertTrue(scan_decision({"effects":effects},fits,args)["scan_supported"])
        fits["2"]["significance"]["sigma"]=None
        self.assertFalse(scan_decision({"effects":effects},fits,args)["scan_supported"])
        for engine in ("fast","tf_pwa"):
            a=dict(nll=16., free_parameters=2,success=True)
            b=dict(nll=0., free_parameters=4,success=True)
            self.assertAlmostEqual(compare(a,b,"add",engine)["sigma"],5.30522326)
            self.assertAlmostEqual(compare(b,a,"drop",engine)["sigma"],5.30522326)
            self.assertIsNone(compare(a,a,"drop",engine)["sigma"])
            self.assertIsNone(compare({**a,"nll":-1},b,"add",engine)["sigma"])
            self.assertIsNone(compare({**a,"success":False},b,"add",engine)["sigma"])
            self.assertGreater(compare({**a,"nll":2000},b,"add",engine)["sigma"],50)

    def test_threshold_and_initial(self):
        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp:
            log=Path(tmp)/"fit.log"
            log.write_text("".join(f"Fit {i}/25: success={i>5}, NLL=-1\n" for i in range(1,26)))
            self.assertEqual(read_trials(log.parent)[0]["nonconvergence"],"present")
            self.assertNotIn("nonconvergence", read_trials(log.parent,uncvg_thr=0)[0])
        items=[{"edit":ids,"reason":"ok"} for ids in [[1],[1,2],[2]]]
        self.assertEqual(len(initial(dict(models=items,rationale="ok"),["a","b"])["models"]),3)
        with self.assertRaisesRegex(ValueError,"1..3"):
            initial({"models":items+[items[0]]},["a","b"])

    @unittest.skipUnless(shutil.which("pdftoppm") and shutil.which("pdfinfo"), "Poppler required")
    def test_pdf_knowledge(self):
        from PIL import Image
        calls = []
        def respond(req, **kwargs):
            msg = json.loads(req.data)["messages"][1]["content"]
            calls.append(len([m for m in msg if m["type"]=="image_url"]))
            return io.BytesIO(json.dumps({"choices":[{"message":{
                "content":'{"summary":"Evidence on the supplied pages."}'}}]}).encode())
        args = parser().parse_args(["--api-key","offline"])
        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp, patch("pwagent.system.utils.urlopen", respond):
            root = Path(tmp)
            (root/"config").mkdir()
            (root/"prior_knowledge").mkdir()
            page = Image.new("RGB", (150,150), "white")
            page.save(root/"prior_knowledge/note.pdf",save_all=True,append_images=[page]*4)
            knowledge(root, ["A"], args)
            self.assertEqual(calls,[4,1])

    def test_knowledge_and_live_opinion(self):
        calls=[]
        args=parser().parse_args(["--api-key","offline"])
        def respond(req,**kwargs):
            ctx=json.loads(json.loads(req.data)["messages"][1]["content"][0]["text"])
            calls.append(ctx)
            (root/"prior_message/a.txt").unlink(missing_ok=True)
            (root/"prior_message/a.txt").write_text("changed")
            (root/"prior_message/subdir").mkdir(exist_ok=True)
            (root/"prior_message/subdir/a.txt").write_text("same name")
            (root/"prior_message/b.txt").write_text("second")
            return io.BytesIO(json.dumps({"choices":[{"message":{"content":"{}" if len(calls)==1
                      else '{"summary":"Supported in the introduction."}'}}]}).encode())
        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp, patch("pwagent.system.utils.urlopen", respond):
            root=Path(tmp)
            for d in ("config","prior_knowledge","prior_message"):
                (root/d).mkdir()
            (root/"prior_knowledge/p.txt").write_text("preprint")
            (root/"prior_message/a.txt").write_text("first")
            knowledge(root, ["wave"],args)
            knowledge(root, ["wave"],args)
            self.assertEqual(len(calls),2)
            self.assertEqual(calls[1]["bulletin"]["human"],{"a.txt":"first","b.txt":"second"})
            self.assertEqual(calls[1]["bulletin"]["new"],["b.txt"])
            self.assertIn("validation_errors",calls[1])

class EvidenceTests(unittest.TestCase):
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
        row = plan(rd, stage, kind, backend, {"method": "copy_init" if stage=="single_init" else "student_proposals", "source": "source",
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
            pages = screen_history(None, None, [], {"analysis_stage":"single_judge"}, hist, fresh, {})
        self.assertCountEqual(visited, hist.fits.keys())
        self.assertEqual([len(p["reopen"]) for p in pages], [4, 4])

    def test_history_screen_computes_keep_and_skips_stale_claims(self):
        old = {"a": {"outcome": "fitted", "previous_controls": ["prior"]}}
        decision = {"reopen": {}, "summary": "check"}
        self.assertEqual(history_screen(decision, old, {"new"})["keep"], ["a"])
        decision["reopen"]["a"] = {"compared_with": ["prior"], "reason": "old evidence"}
        with self.assertWarnsRegex(UserWarning,"fresh"):
            self.assertEqual(history_screen(decision, old, {"prior"})["keep"], ["a"])
        with self.assertRaisesRegex(ValueError,"distinct IDs"):
            history_screen(decision, old, {"new"})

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
            proposals(reply, ["A", "B", "C"], hist, guide)
        reply["reviews"][topic] = {"decision": "challenge", "fit_ids": [a,b],
                                    "reason": "same sample", "counterevidence": "common missing shape",
                                    "implication": "check the deletion"}
        selection = proposals(reply, ["A", "B", "C"], hist, guide)
        queue = review_queue(hist, {}, selection)
        self.assertEqual(len(queue), 2)
        for ident, links, _ in queue:
            hist.revise(ident, {**assessment(), "single_check": "pass", "compared_with": links}, 1)
        self.assertFalse(review_queue(hist, {}, selection))

    def test_global_rank_includes_all_and_caps(self):
        args = parser().parse_args([])
        self.assertEqual((args.single_judge_max_rd, args.combine_judge_max_rd, args.verify_scan),
                         (30, 10, False))
        pool = {str(i): {"model": [i]} for i in range(1, 151)}
        seen = set()
        def pick(batch):
            seen.update(batch)
            self.assertEqual(len(batch), len(pool))
            return {"source": min(batch, key=int)}
        self.assertEqual(global_rank(pool, pick)["source"], "1")
        self.assertEqual(seen, set(pool))
    def test_charts_and_single_cap(self):
        calls = []
        def mock(req, **kwargs):
            messages = json.loads(req.data)["messages"]
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            prompt = messages[0]["content"].removeprefix(WORKFLOW).split("\nREPAIR ONLY:")[0]
            ctx = json.loads(messages[1]["content"][0]["text"])
            self.assertFalse(any(v in str(ctx) for v in ("source_data", "momentum_files",
                                                         "event_weights", "0.11478293", "SENSITIVE")))
            calls.append(prompt)
            if prompt == student.INITIAL:
                self.assertEqual(messages[1]["content"][-1]["type"], "image_url")
                reply = {"models":[{"edit":[1,2,3],"reason":"primary"},{"edit":[1,2],"reason":"control"}], "rationale": "select all available candidates"}
            elif prompt == teacher.FIT:
                reply = assessment()
                if ctx["rd"] < 2:
                    reply["broad_agreement"] = False
                reply["changes"] = {"broad_agreement": "comparison corrects first impression"}
            elif prompt == teacher.HISTORY:
                reply = {"keep": list(ctx["historical_fits"]), "reopen": {}, "summary": "No revision."}
            elif prompt == teacher.RANK:
                reply = {"source": "output_1/model_0001" if ctx["purpose"]=="single_limit" else "jobs_2", "rationale": "best near-pass"}
            elif prompt in (teacher.SINGLE, teacher.SCAN_GUIDE):
                reply = {"summary": "control", "suggestions": []}
            elif prompt == student.READ:
                reply = {"observations": {k: "success" for k in ctx["files"]}}
            elif prompt == student.PROPOSE:
                reply = {"responses": {}, "reviews": {}, "rationale": "stability",
                         "models": [{"base": "output_0/model_0001", "edit": [-1], "reason": "test"}]}
            elif prompt == teacher.SCAN:
                reply = {"summary": "acceptable", "suggestions": [], "effects": {i: {"clear_improvement":False,"reason":"stable"}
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
        prompt = messages[0]["content"].removeprefix(WORKFLOW).split("\nREPAIR ONLY:")[0]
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
                    self.assertEqual(ctx["fast_counterpart"]["original_minus_fast"]["aic"],
                                     ctx["fit"]["aic"]-ctx["fast_counterpart"]["product"]["aic"])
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
        elif prompt in (teacher.SINGLE,teacher.POST,teacher.SCAN_GUIDE):
            response = {"summary": "consider a matched test", "suggestions": []}
            if rd == 0:
                response["suggestions"].append({"action": "fit", "base": "output_0/model_0001",
                    "edit": [-1], "files": ["output_0/model_0001/fit.log"], "reason": "test deletion"})
        elif prompt == teacher.RANK:
            ident = "output_0/model_0001" if rd == 1 else next(iter(ctx["eligible"]))
            self.assertIn(ident, ctx["eligible"])
            response = {"source": ident, "rationale": "cross-checked model"}
        elif prompt == teacher.SCAN:
            self.assertNotIn("history",ctx)
            if rd == 6:
                self.assertEqual(len(ctx["paired_effects"]), 3)
            response = {"summary": "compare to baseline", "suggestions": [],
                        "effects": {i: {"reason":"same shape","clear_improvement":False,
                                         "change_reason":"sigma changes"}
                            for i, f in ctx["fits"].items() if f["operation"] != "baseline"}}
        elif prompt == student.BASELINE:
            self.assertEqual(ctx["task"],"rank_scan_baselines")
            self.assertNotIn("max_models",ctx)
            if not ctx.get("validation_errors"):
                head = "M2-3"
                self.assertIn(head, ctx["eligible"])
                rest = [i for i in ctx["eligible"] if i != head][:ctx["required_length"]-1]
                response={"priority":[{"model_id":i,"reason":"matched"} for i in ["M1-2",*rest]],
                          "responses":{},"rationale":"better matched"}
            else:
                self.assertIn("already served",ctx["validation_errors"][0])
                self.assertIn("M2-3",ctx["repair_options"]["passing_models"])
                self.assertNotIn("M1-2",ctx["eligible"])
                response={"repairs":{"1":{"model_id":"M2-3","reason":"matched"},
                                     "2":"The corrected first slot addresses the missing wave."}}
        elif prompt == student.READ:
            for name in ctx["files"]:
                if "figure/m_" in name:
                    self.assertIn(name.split("figure/")[0]+"figure/legend.png",ctx["files"])
            response = {"observations": {k: "Complete starts." for k in ctx["files"]}}
        elif prompt == student.PROPOSE:
            self.assertEqual(ctx["task"],"propose_single_fits")
            self.assertNotIn("eligible",ctx)
            self.assertEqual(len(ctx["guide"]["suggestions"]), 1)
            if rd == 4:
                self.assertEqual(ctx["model_index"]["M1-2"]["student_count"], 0)
                self.assertEqual(len(ctx["model_index"]["M1-2"]["fit_ids"]), 4)
            response = {"responses": {"1": {"decision": "reject", "reason": "shared residual"}},
                        "rationale": "independent control", "reviews": {}, "models": [{
                            "base": "output_0/model_0001", "edit": [3] if rd == 1 else [-1, 3],
                            "reason": "use the historical branch"}]}
        else:
            self.fail("unexpected API prompt")
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(response)}}]}).encode())

    @staticmethod
    def mock_fit(pwa, row, names, args):
        for states, folder in prepare_tasks(pwa, row, names, args):
            folder.mkdir(parents=True, exist_ok=True)
            import yaml
            count=len(yaml.safe_load(states.read_text())["kk"])
            nll=-20*count
            if row["kind"]=="scan" and count==3 and row["rd"]!=3:
                nll=-41
            write_json(folder / "final_params.json", {"status": {"success": True, "NLL": nll, "Ndf": 2*count}})
            (folder/"figure").mkdir(exist_ok=True)
            for i in ["legend","m_kk","m_kstp","m_kstm","Jpsi_angle","Jpsi_cos"]:
                (folder/"figure"/(i+".png")).write_bytes(b"plot")
            (folder / "fit.log").write_text("".join(f"Fit {i}/25: success=True, NLL=-10\n"
                                                    for i in range(1, 26)), encoding="utf-8")
    def test_previous_scan_can_pass_after_review(self):
        from pwagent.system.decisions import decide
        args = parser().parse_args([])
        model = [1,2]
        row = plan(1,"combine_judge","scan","fast",dict(method="verified",source="old",
                                                          models=[{"model":model}]))
        base = {**assessment(), "model":model, "single_check":"pass", "aic":80,
                "operation":"baseline","outcome":"fitted"}
        variant = dict(base,model=[1],operation="drop",edit=-2,significance={"sigma":4.})
        fits = {"a":base, "b":base, "v":variant}
        guide = {"analysis_stage":"combine_judge","fits":fits,"summary":"check",
                 **scan_decision({"effects":{"v":{"clear_improvement":True,"reason":"shape"}}},fits,args)}
        row["teacher"] = guide
        post = plan(2,"combine_judge","single","fast",dict(method="student_proposals",models=[{"model":[1,3]}]))
        message = dict(analysis_stage="combine_judge",fits={},
                       scan_rechecks={"v":{"clear_improvement":False,"control":"new","reason":"no gain"}})
        post["teacher"] = message
        def rank(eligible,purpose):
            return dict(source=next(iter(eligible)),model=model,rationale=purpose)
        decide([row,post],message,History([row,post]),rank,args)
        self.assertEqual(message["signal"],"pass")
        self.assertEqual(History([row,post]).fits["v"]["effect"]["effect"],"significant")
        self.assertEqual(guide["effects"]["v"]["effect"],"uncertain")
        args.verify_scan=True
        decide([row,post],message,History([row,post]),rank,args)
        self.assertEqual(message["signal"],"verify_scan")

    def test_failed_reference_at_limit_is_not_strict_pass(self):
        args=parser().parse_args(["--api-key","offline","--verify-scan","--combine_judge_max_rd","1"])
        def fit(pwa,row,names,args):
            self.mock_fit(pwa,row,names,args)
            if row["kind"]=="scan" and row["backend"]=="tf_pwa":
                write_json(pwa/row["directory"]/"job_phiss_add/combo_0001/final_params.json",
                           {"status":{"success":True,"NLL":-60,"Ndf":6}})
        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp, \
                patch("pwagent.system.utils.urlopen",self.mock_api), \
                patch("pwagent.system.inference.launch_fit",fit):
            root=Path(tmp)
            shutil.copytree(PWA_DIR/"tool",root/"tool")
            (root/"config").mkdir()
            for name in ("Resonances.yaml","config_phiss.yaml"):
                shutil.copy2(PWA_DIR/"config"/name,root/"config")
            write_states(root/"config/States_phiss_all.yaml",expand(["A","B","C"]))
            write_states(root/"config/States_phiss_fix_init.yaml",expand(["A","B","C"],[1,2]))
            best=infer(args,root)
            last=read_json(trajectory_file(root))["rounds"][-1]
            self.assertEqual(last["teacher"]["signal"],"best_effort")
            self.assertEqual(last["teacher"]["choice"]["source"],"jobs_3")
            self.assertEqual(best.read_text(),(root/"config/States_phiss_fix_3_0001.yaml").read_text())
            args.auto_resume=True
            args.verify_scan=False
            with self.assertRaisesRegex(ValueError,"same thresholds"):
                infer(args,root)

    def test_two_queue_rounds_and_new_start(self):
        args = parser().parse_args(["--api-key","offline","--combine_judge_max_rd","2","--resume","0"])
        lengths = []
        def api(req, **opts):
            messages = json.loads(req.data)["messages"]
            ctx = json.loads(messages[1]["content"][0]["text"])
            prompt = messages[0]["content"].removeprefix(WORKFLOW)
            if prompt == student.BASELINE:
                lengths.append(ctx["required_length"])
                if ctx["rd"] == 7:
                    self.assertEqual(len(ctx["previous"]),1)
                    self.assertNotIn([2,3],[v["model"] for v in ctx["eligible"].values()])
                    answer = {"priority":[{"model_id":"M1-3","reason":"joint change"}],
                              "rationale":"new fit", "responses":{}}
                    return io.BytesIO(json.dumps({"choices":[{"message":{"content":json.dumps(answer)}}]}).encode())
            if prompt == student.PROPOSE and ctx["rd"] == 6:
                answer = {"models":[{"base":"output_0/model_0001","edit":[-2,3],"reason":"new branch"}],
                          "responses":{"1":{"decision":"revise","reason":"look at a swap"}},
                          "reviews":{},"rationale":"matched comparison"}
                return io.BytesIO(json.dumps({"choices":[{"message":{"content":json.dumps(answer)}}]}).encode())
            return self.mock_api(req,**opts)
        def fit(root,row,names,args):
            self.mock_fit(root,row,names,args)
            if row["rd"] == 5:
                write_json(root/"jobs_5/job_phiss_add/combo_0001/final_params.json",
                           {"status":{"success":True,"NLL":-60,"Ndf":6}})
        names = ["A","B","C"]
        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp, \
                patch("pwagent.system.utils.urlopen",api), \
                patch("pwagent.system.inference.launch_fit",fit):
            root = Path(tmp)
            shutil.copytree(PWA_DIR/"tool",root/"tool")
            (root/"config").mkdir()
            for name in ("Resonances.yaml","config_phiss.yaml"):
                shutil.copy2(PWA_DIR/"config"/name,root/"config")
            write_states(root/"config/States_phiss_all.yaml",expand(names))
            write_states(root/"config/States_phiss_fix_init.yaml",expand(names,[1,2]))
            infer(args,root)
            rows = read_json(trajectory_file(root))["rounds"]
            verify_history(root,names,rows)
            self.assertEqual(lengths,[2,1])
            self.assertEqual(rows[-1]["teacher"]["signal"],"pass")
            self.assertEqual(rows[-1]["selection"]["remaining"],[])

    def test_auto_resume_mid_review_and_queue(self):
        # Stop after one completed scan assessment. A crash must neither move
        # the priority list a second time nor discard an accepted assessment.
        args = parser().parse_args(["--api-key","offline","--verify-scan"])
        observed, batches = [], []
        def api(req, **opts):
            ctx = json.loads(json.loads(req.data)["messages"][1]["content"][0]["text"])
            if ctx.get("rd") == 5 and "fit_id" in ctx and "reassessing" not in ctx:
                observed.append(ctx["fit_id"])
                if len(observed) == 2:
                    raise KeyboardInterrupt()
            return self.mock_api(req, **opts)
        def fit(pwa, row, names, args):
            batches.append(row["rd"])
            self.mock_fit(pwa,row,names,args)
        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp, \
                patch("pwagent.system.utils.urlopen", api), \
                patch("pwagent.system.inference.launch_fit", fit):
            root = Path(tmp)
            shutil.copytree(PWA_DIR/"tool",root/"tool")
            (root/"config").mkdir()
            for name in ("Resonances.yaml","config_phiss.yaml"):
                shutil.copy2(PWA_DIR/"config"/name,root/"config")
            names = ["A","B","C"]
            write_states(root/"config/States_phiss_all.yaml",expand(names))
            write_states(root/"config/States_phiss_fix_init.yaml",expand(names,[1,2]))
            with self.assertRaises(KeyboardInterrupt):
                infer(args,root)
            old = read_json(trajectory_file(root))["rounds"]
            queue = old[-1]["selection"]
            self.assertEqual(queue["remaining"], queue["priority"][1:])
            self.assertEqual(queue["remaining"],read_json(select_file(root))["pending_baselines"])
            args.auto_resume = True
            infer(args,root)
            self.assertEqual(observed.count(observed[0]),1)
            self.assertEqual(observed.count(observed[1]),2)
            self.assertEqual(batches,list(range(7)))
            after = read_json(trajectory_file(root))["rounds"]
            self.assertEqual(after[5]["selection"],queue)
            after[5]["selection"]["remaining"].append(queue["priority"][0])
            with self.assertRaisesRegex(ValueError,"priority"):
                verify_history(root,names,after)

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
                             ["retry", "selected", "verified", "retry", "choose_baseline", "verify_scan", "pass"])
            self.assertEqual(rounds[0]["teacher"]["fits"]["output_0/model_0001"]["single_check"], "uncertain")
            self.assertTrue((root / "config/States_phiss_fix_best.yaml").exists())
            index = read_json(select_file(root))
            self.assertEqual(index["fits"]["output_0/model_0001"]["single_check"], "pass")
            self.assertEqual(index["models"]["M1-2"]["one_edit"]["M1-2-3"], 3)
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
