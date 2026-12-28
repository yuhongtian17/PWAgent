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
from pwagent.system.history import History, model_id
from pwagent.system.launch_fit import plan
from pwagent.system.inference import PWA_DIR, parser
from pwagent.system.memory import update_board, request_memory
from pwagent.system.queueing import awaiting_baseline, previous, profile, remaining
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

    def test_queue_entitlement_survives_only_a_paired_verification(self):
        original = plan(2, "combine_judge", "scan", "tf_pwa",
                        {"method":"verify_scan","source":"jobs_0","models":[{"model":[1]}]})
        first = plan(0, "combine_judge", "scan", "fast",
                     {"method":"verified","source":"first","models":[{"model":[1]}]})
        supplement = batch(1,[[2]])
        picked = plan(3, "combine_judge", "scan", "fast",
                      {"method":"student_baseline","models":[{"model":[2]}]})
        self.assertFalse(awaiting_baseline([first,original]))
        self.assertTrue(awaiting_baseline([first,supplement,original]))
        self.assertFalse(awaiting_baseline([first,supplement,original,picked]))

    def test_queue_size_dedup_update_and_pop(self):
        rows = [batch(0,[[i] for i in range(1,65)]), batch(1,[[2],[3]])]
        h = History(rows)
        eligible = h.unscanned()
        self.assertEqual(len(eligible),64)
        self.assertEqual(remaining(rows,10),9)
        guide = {"suggestions":[]}
        def ballot(ids,h,eligible):
            return baseline(dict(priority=[dict(model_id=i,reason="compare") for i in ids],
                             rationale="update",responses={}),h,guide,eligible,len(ids))
        ids = list(eligible)[:9]
        first = ballot(ids,h,eligible)
        self.assertEqual(first["model_id"], ids[0])
        h.scanned.add("M1")
        h.pending_baselines = first["remaining"]
        updated = h.unscanned()
        self.assertEqual(len(previous(h,updated)),8)
        second = ballot([ids[2],ids[1],*ids[3:-1],list(updated)[-1]],h,updated)
        self.assertEqual(second["changes"]["M2"],[1,2])
        self.assertEqual(len(second["remaining"]),7)
        with self.assertRaisesRegex(ValueError,"already served"):
            ballot(ids,h,updated)
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            ballot([ids[2],ids[2]],h,updated)
        self.assertEqual(remaining(rows*5,10),1)

    def test_model_identity_across_scans_proposals_and_revisions(self):
        names = list("ABC")
        first = batch(0, [[1,3],[1,2]])
        first["analysis_stage"] = "single_init"
        second = batch(1, [[1,3]])
        second["analysis_stage"] = "single_judge"
        scan = plan(2, "combine_judge", "scan", "fast",
                    {"method":"verified", "source":"output_0/model_0002", "models":[{"model":[1,2]}]})
        sample = first["teacher"]["fits"]["output_0/model_0002"]
        base = "jobs_2/job_phiss_drop/combo_0000"
        variant = "jobs_2/job_phiss_drop/combo_0001"
        scan["teacher"] = {"fits": {
            base: dict(sample,operation="baseline"),
            variant: dict(sample,operation="drop",model=[1],edit=-2,significance={"sigma":2.0})}}
        h = History([first,second,scan])
        self.assertEqual(model_id([3,1]),"M1-3")
        self.assertEqual(h.count([3,1]),2)
        self.assertEqual(h.count([1]),0)
        self.assertIn("M1-3",h.unscanned())
        self.assertNotIn("M1-2",h.unscanned())
        self.assertIn("M1",h.unscanned())
        self.assertEqual(h.resolve_model(variant),"M1")
        self.assertEqual(h.resolve_fit("M1"),variant)
        last = batch(3, [[1]])
        full = History([first,second,scan,last])
        entry = full.index()["models"]["M1"]
        self.assertEqual(entry["fit_ids"],[variant,"output_3/model_0001"])
        self.assertEqual(entry["student_count"],1)
        self.assertEqual(entry["by_operation"],{"drop":[variant],"single":["output_3/model_0001"]})
        self.assertEqual(full.resolve_fit(variant),variant)
        self.assertEqual(full.resolve_fit("M1"),"output_3/model_0001")
        self.assertEqual(full.fits[variant]["baseline_model_id"],"M1-2")
        self.assertEqual(full.fits[variant]["scan_id"],"jobs_2")
        both = profile(full,full.unscanned(),self.args)["M1"]
        self.assertIn(variant,both["other_fits"])
        self.assertEqual(both["probes"][0][-1],variant)
        full.pending_baselines = [{"model_id":"M1","reason":"old measurement"}]
        self.assertEqual(previous(full,full.unscanned()),full.pending_baselines)
        selection = proposals({"models":[{"base":"M1","edit":[2,3],"reason":"joint test"}],
                               "rationale":"compare", "responses":{}, "reviews":{}},
                              names,full,{"suggestions":[]})
        self.assertEqual(selection["models"][0]["base"],"output_3/model_0001")
        self.assertEqual(selection["models"][0]["model_id"],"M1-2-3")
        self.assertEqual(full.index()["models"]["M1-2"]["scan_ids"],["jobs_2"])

    def test_repair_duplicate_fit_aliases_preserves_best_ranks(self):
        h = History([batch(0,[[1],[2],[3],[4],[5]]),batch(1,[[1],[2]])])
        eligible = h.unscanned()
        guide = {"suggestions":[{"model":[2],"action":"compare","edit":[],
                                 "reason":"compare this attempt","base":"output_0/model_0002"}]}
        context = {"task":"rank_scan_baselines","eligible":profile(h,eligible,self.args),
                   "previous":[],"guide":guide,"observations":{"old":"reading"}}
        calls = []
        def mock(req,**opts):
            ctx = json.loads(json.loads(req.data)["messages"][1]["content"][0]["text"])
            calls.append(ctx)
            if len(calls)==1:
                return reply({"priority":[{"model_id":i,"reason":"evidence"} for i in
                             ["output_1/model_0001","M2","output_0/model_0002","M1"]],
                             "rationale":"old inconsistent order",
                             "responses":{"1":{"decision":"accept","reason":"duplicate for third"}}})
            self.assertEqual(set(ctx["eligible"]),{"M3","M4","M5"})
            self.assertEqual(ctx["repair_fields"]["1"]["rank"],3)
            self.assertIn("rank 2",ctx["repair_fields"]["1"]["error"])
            self.assertEqual(ctx["repair_fields"]["2"]["rank"],4)
            self.assertNotIn("old inconsistent",str(ctx["locked_draft"]))
            self.assertNotIn("duplicate for third",str(ctx["locked_draft"]))
            if len(calls)==2:
                return reply({"repairs":{"1":{"model_id":"M2","reason":"still a duplicate"}}})
            self.assertEqual(ctx["repair_fields"]["1"]["failures"],2)
            self.assertNotIn("observations",ctx)
            return reply({"repairs":{"1":{"model_id":"M3","reason":"another model"},
                                     "2":{"model_id":"M4","reason":"remaining control"},
                                     "3":"corrected order",
                                     "4":{"decision":"revise","reason":"same set as second"}}})
        with tempfile.TemporaryDirectory(dir=PWA_DIR) as tmp, patch("pwagent.system.utils.urlopen",mock):
            result = ask(self.args, Path(tmp)/"retry.json", [], "baseline","prompt",context,[],
                         partial(baseline,history=h,guide=guide,eligible=eligible,size=4))
        self.assertEqual([p["model_id"] for p in result["priority"]],["M1","M2","M3","M4"])
        self.assertEqual(result["model_id"],"M1")
        self.assertEqual(result["reference_fit_id"],h.resolve_fit("M1"))
        self.assertEqual(result["rationale"],"corrected order")
        self.assertEqual(len(calls),3)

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
