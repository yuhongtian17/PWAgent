"""Regression tests for partial retries, live evidence, queue ordering and scan directions."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from unittest.mock import patch

from pwagent.student.student_api_validator import baseline, initial, proposals
from pwagent.system.history import History
from pwagent.system.inference import PWA_DIR, parser
from pwagent.system.memory import update_board, request_memory
from pwagent.system.queueing import pool, previous, remaining
from pwagent.system.repair import Repair, RepairNeeded
from pwagent.system.significance import report
from pwagent.system.utils import ask, checked_answer, read_json
from pwagent.teacher.teacher_api_validator import advice, scan_decision, validate_fit
from pwagent.teacher.teacher_utils import evidence_index
import test_workflow as fixtures


def reply(item):
    return io.BytesIO(json.dumps({"choices":[{"message":{"content":json.dumps(item)}}]}).encode())


def batch(rd, models, fail=False):
    return fixtures.EvidenceTests.batch(rd,"combine_judge","single","fast",models,fail)


class Contracts(unittest.TestCase):
    def setUp(self):
        self.args = parser().parse_args(["--api-key","offline"])

    def test_truncated_initial_retains_complete_models(self):
        repair = Repair()
        validate = lambda a: repair.validate(a, partial(initial, names=["A","B"]))
        with self.assertWarnsRegex(UserWarning,"Truncated"), self.assertRaises(RepairNeeded):
            checked_answer('{"models":[{"edit":[1],"reason":"peak"}],"rationale":"trunca',validate)
        self.assertEqual(repair.instruction()["repair_fields"]["1"]["path"],["rationale"])
        fixed = validate({"repairs":{"1":"two alternatives"},"models":[{"edit":[2]}]})
        self.assertEqual(fixed["models"][0]["model"],[1])

    def test_replacement_cannot_displace_an_already_valid_model(self):
        repair = Repair()
        check = partial(initial, names=["A","B"])
        valid = {"edit":[2],"reason":"keep"}
        with self.assertRaises(RepairNeeded):
            repair.validate({"models":[None,valid],"rationale":"test"},check)
        with self.assertRaises(RepairNeeded):
            repair.validate({"repairs":{"1":valid}},check)
        self.assertEqual(repair.pending["fields"][0]["path"],["models",0])
        fixed = repair.validate({"repairs":{"1":{"edit":[1],"reason":"fix"}}},check)
        self.assertEqual([m["model"] for m in fixed["models"]],[[1],[2]])

    def test_resume_repair_and_reject_unasked_change(self):
        args = self.args
        args.max_attempts = 1
        fit = {"model":[1],"success":True,"random_starts":{}}
        check = partial(validate_fit,fit=fit,uncvg_thr=0)
        first = fixtures.assessment()
        first["broad_agreement"] = False
        first["diagnostics"]["underfitting"] = {}
        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp, redirect_stdout(io.StringIO()) as stream:
            path = Path(tmp)/"task.json"
            def call():
                return ask(args,path,[],"read_fit","prompt",fit,[],check)
            with patch("pwagent.system.utils.urlopen",return_value=reply(first)), self.assertRaises(RuntimeError):
                call()
            def repair(req,**opts):
                msgs = json.loads(req.data)["messages"]
                ctx = json.loads(msgs[1]["content"][0]["text"])
                self.assertEqual(len(msgs),2)
                self.assertEqual(ctx["repair_fields"]["1"]["path"],["diagnostics","underfitting"])
                return reply({"repairs":{"1":"absent"},"broad_agreement":True})
            with patch("pwagent.system.utils.urlopen",repair):
                self.assertFalse(call()["broad_agreement"])
                self.assertEqual(call()["single_check"],"fail")
            self.assertEqual(stream.getvalue().count("Calling MLLM (read_fit"),2)

    def test_preserve_valid_suggestion_and_effect(self):
        hist = History([batch(0,[[1],[2]])])
        a,b = hist.fits
        row = {"base":a,"action":"compare","edit":[],"reason":"first","files":[]}
        repair = Repair()
        validate = partial(advice,sources={},history=hist,names=["A","B"],post=False,prior_effects={},fits={})
        with self.assertRaises(RepairNeeded):
            repair.validate({"summary":"ok","suggestions":[row,{**row,"base":"bad"}]},validate)
        fixed = repair.validate({"repairs":{"1":{**row,"base":b}}},validate)
        self.assertEqual([i["base"] for i in fixed["suggestions"]],[a,b])
        repair = Repair()
        fits = {a:dict(operation="drop",edit=-1,significance={"sigma":4.},diagnostics={"nonconvergence":"absent"}),
                b:dict(operation="add",edit=2,significance={"sigma":6.},diagnostics={"nonconvergence":"absent"})}
        validate = partial(scan_decision,fits=fits,args=self.args)
        evidence = dict(clear_improvement=False,reason="unchanged")
        with self.assertRaises(RepairNeeded):
            repair.validate({"effects":{a:evidence}},validate)
        fixed = repair.validate({"repairs":{"1":evidence}},validate)
        self.assertEqual(fixed["effects"][a]["preference"],"retain")
        self.assertEqual(fixed["effects"][b]["preference"],"add")
        self.assertEqual(fixed["blockers"]["weak_drops"],[])
        self.assertEqual(fixed["blockers"]["strong_adds"],[2])

    def test_directions(self):
        for op, sigma, bad, improved, expected in (
            ("drop",4,False,True,"compare"), ("drop",3,True,False,"retain"),
            ("drop",3,False,False,"remove"), ("drop",None,True,False,"remove"),
            ("add",5,False,False,"exclude"), ("add",5,False,True,"compare"),
            ("add",6,True,False,"exclude"), ("add",None,False,False,"exclude")):
            f = dict(operation=op,edit=-1 if op=="drop" else 1,
                     significance={"sigma":sigma},diagnostics={"nonconvergence":"present" if bad else "absent"})
            result = scan_decision({"effects":{"x":{"clear_improvement":improved,"reason":"ok"}}},{"x":f},self.args)
            self.assertEqual(result["effects"]["x"]["preference"],expected)

    def test_complete_shared_and_paired_evidence_lifecycle(self):
        row = batch(0,[[1],[2],[3],[4],[1,5],[2,5],[3,5]],True)
        for fit in row["teacher"]["fits"].values():
            if 5 in fit["model"]:
                fit["diagnostics"]["nonconvergence"]="present"
        h = History([row])
        topics = h.topics()
        shared = next(k for k in topics if k.startswith("shared"))
        stability = topics["stability@5"]
        self.assertEqual(len(stability["evidence_pairs"]),3)
        first = stability["evidence_pairs"][0]
        self.assertNotEqual(first,stability["examples"])
        answer = {"models":[{"base":first[0],"edit":[2],"reason":"joint"}],
                  "rationale":"test","responses":{},"reviews":{}}
        guide = dict(topics=topics,suggestions=[])
        for topic, info in topics.items():
            ids = info["members"][1:3] if topic==shared else first
            answer["reviews"][topic] = dict(fit_ids=ids,decision="support",reason="observed",
                                          counterevidence="none",implication="test alternative")
        validate = partial(proposals,names=list("ABCDE"),history=h,guide=guide)
        good = validate(answer)
        answer["reviews"]["stability@5"]["fit_ids"] = [first[0],stability["examples"][0]]
        self.assertEqual(validate(answer)["reviews"]["stability@5"]["fit_ids"],first+stability["examples"])
        row["teacher"]["topics"] = topics
        next_row = batch(1,[[1,2]])
        next_row["selection"]["reviews"] = good["reviews"]
        self.assertFalse(History([row,next_row]).topics())
        self.assertIn(shared,History([row,next_row,batch(2,[[1,3]],True)]).topics())
        answer["reviews"]["stability@5"]["fit_ids"] = [first[0],stability["examples"][1]]
        repair = Repair()
        with self.assertRaises(RepairNeeded):
            repair.validate(answer,validate)
        self.assertEqual(repair.instruction()["repair_fields"]["1"]["path"],
                         ["reviews","stability@5","fit_ids"])
        after = repair.validate({"repairs":{"1":first},"models":[]}, validate)
        self.assertEqual(after,good)

    def test_queue_size_dedup_update_and_pop(self):
        rows = [batch(0,[[i] for i in range(1,65)]), batch(1,[[2],[3]])]
        h = History(rows)
        eligible = pool(h)
        self.assertEqual(len(eligible),64)
        self.assertEqual(remaining(rows,10),9)
        guide = {"suggestions":[]}
        def ballot(ids,h,eligible):
            return baseline(dict(priority=[dict(source=i,reason="compare") for i in ids],
                             rationale="update",responses={}),h,guide,eligible,len(ids))
        ids = list(eligible)[:9]
        first = ballot(ids,h,eligible)
        self.assertEqual(first["source"], ids[0])
        h.scanned.add("1")
        h.pending_baselines = first["remaining"]
        updated = pool(h)
        self.assertEqual(len(previous(h,updated)),8)
        second = ballot([ids[2],ids[1],*ids[3:-1],list(updated)[-1]],h,updated)
        self.assertEqual(second["changes"]["2"],[1,2])
        self.assertEqual(len(second["remaining"]),7)
        with self.assertRaisesRegex(ValueError,"already served"):
            ballot(ids,h,updated)
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            ballot([ids[2],ids[2]],h,updated)
        self.assertEqual(remaining(rows*5,10),1)

    def test_catalog_and_board(self):
        row = batch(0,[[1],[2]])
        row["teacher"].update(summary="feedback",signal="retry",suggestions=[])
        row["selection"]["rationale"]="proposal"
        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp:
            root = Path(tmp)
            (root/"config").mkdir()
            for ident in row["teacher"]["fits"]:
                folder = root/ident
                folder.mkdir(parents=True)
                (folder/"fit.log").touch()
                (folder/"raw.dat").touch()
            src,profiles = evidence_index(root,row["teacher"]["fits"])
            self.assertEqual(len(src),2)
            self.assertEqual(len(profiles),1)
            update_board(root,[row])
            posts = read_json(root/"config/memory/board.json")["posts"]
            self.assertEqual([p["status"] for p in posts],["archived","active"])
            self.assertEqual(request_memory(root,self.args,"guide")["bulletin"]["posts"],[])
            self.assertNotIn("posts",request_memory(root,self.args,"read_fit")["bulletin"])

    def test_log_baseline_and_convergence(self):
        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp, redirect_stdout(io.StringIO()) as stream:
            job = Path(tmp)/"job_phiss_add"
            for i in range(2):
                folder = job/f"combo_{i:04d}"
                folder.mkdir(parents=True)
                (folder/"fit.log").write_text("Fit 1/2: success=True, NLL=-1\nFit 2/2: success=False, NLL=0\n")
                (folder/"final_params.json").write_text(json.dumps({"status":{"success":True,"NLL":-i,"Ndf":2+i}}))
            (job/"combos.txt").write_text('combo_0000\tbaseline\tbaseline\t{}\ncombo_0001\tadd\tX\t{"kk":["X"]}\n')
            for _ in range(2):
                report(job,"fast",None)
            self.assertIn("combo_0000 [baseline] fast add NLL=0.0 Ndf=2 cvg=1/2",stream.getvalue())
            self.assertRegex(stream.getvalue(),r"sigma=\S+ cvg=1/2")
            self.assertEqual((folder/"fit.log").read_text().count("[significance]"),1)
