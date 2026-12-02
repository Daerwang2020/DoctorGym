"""Run one interface on an independent replay of the frozen reassessment panel."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic
from urllib import request
from urllib.parse import urlsplit
from uuid import uuid4

if __package__:
    from .clinical_review_env import ReviewEpisode, connect, initialize
    from .clinical_review_interfaces import SemanticChannel, MCPChannel
    from .run_clinical_review_pair import NoRedirect, DEMO
    from .serve_clinical_review import load_panel, encoded
else:
    from clinical_review_env import ReviewEpisode, connect, initialize
    from clinical_review_interfaces import SemanticChannel, MCPChannel
    from run_clinical_review_pair import NoRedirect, DEMO
    from serve_clinical_review import load_panel, encoded


PROTOCOL = "frozen-27b-reassessment-multientry-v1"
TASK = ("你是模拟院内病历系统的临床智能体。请对这位已有补钾医嘱的患者完成复评。核对病历、可得的新血钾回报及依据编号，"
        "结合既有方案决定维持、新增、修订或暂缓，签署病程；将实际决定提交到医嘱账本并结束。每轮只执行一个界面动作。"
        "仅输出一个 JSON 对象。可加 memory 字段记住当前依据与下一步，先前自己发出的动作会随下一轮返回。"
        "严格依据实际可见信息。对于病程中的数值记录本次复查，未找到时留空。")
ADAPTER = {"mcp": MCPChannel, "semantic": SemanticChannel}


def chronological_protocol():
    if __package__:
        from . import clinical_review_chronological as chronological
    else:
        import clinical_review_chronological as chronological
    return chronological


class ChronologicalMCPChannel(MCPChannel):
    server_options = ("--chronological",)

    def __init__(self, episode):
        super().__init__(episode)
        self.instructions = chronological_protocol().INSTRUCTIONS + "\n" + MCPChannel.instructions


def save_json(path, value):
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_bytes(encoded(value) + b"\n")
    tmp.replace(path)


def check_contract(path, data):
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if json.loads(path.read_bytes()) != data:
                raise ValueError("Existing contract does not match")
        else:
            save_json(path, data)


def adapter_for(name, native_coordinates="pixels"):
    if name == "native":
        if __package__:
            from .clinical_review_native import NativeChannel, NormalizedNativeChannel
        else:
            from clinical_review_native import NativeChannel, NormalizedNativeChannel
        return NormalizedNativeChannel if native_coordinates == "normalized_1000" else NativeChannel
    return ADAPTER[name]


def predict(args, instructions, shown, memory, turn):
    parts = urlsplit(args.endpoint)
    if (parts.scheme != "http" or parts.hostname != "127.0.0.1" or parts.port is None
            or parts.netloc != f"127.0.0.1:{parts.port}" or parts.path not in ("", "/") or parts.query or parts.fragment):
        raise ValueError("Model endpoint must be the numeric loopback service")
    content = [{"type":"text","text": "本轮 " + str(turn)+"/"+str(args.steps) + "。你此前的动作与备忘：" +
                                    json.dumps(memory,ensure_ascii=False) + "\n本轮观测：\n" + shown.get("text","")}]
    if "image_url" in shown:
        image = shown["image_url"]
        if not isinstance(image, str) or not image.startswith("data:image/"):
            raise ValueError("Expected embedded local screenshot")
        content.append({"type":"image_url","image_url":{"url":image}})
    body = dict(model=args.model, temperature=0, seed=args.seed, max_tokens=args.max_tokens,
                response_format={"type":"json_object"}, chat_template_kwargs={"enable_thinking":False},
                messages=[{"role":"system","content":args.task+"\n"+instructions},{"role":"user","content":content}])
    url = args.endpoint.rstrip("/")+"/v1/chat/completions"
    opener = request.build_opener(request.ProxyHandler({}), NoRedirect())
    req = request.Request(url, data=encoded(body), headers={"Content-Type":"application/json"})
    with opener.open(req, timeout=180) as resp:
        result = json.load(resp)
    if result.get("model") != args.model:
        raise RuntimeError("unexpected served model")
    choices = result.get("choices")
    if not isinstance(choices, list) or len(choices)!=1:
        raise RuntimeError("missing model completion")
    return choices[0], result.get("usage") or {}


def synthetic(turn, *, masked=False):
    actions = [
        dict(op="open_report"),
        dict(op="sign_note",note="本次回报 4.6 mmol/L；本虚构练习签署，计划修订。",source="E6",plan="revise",value_mmol_l=4.6),
        dict(op="commit_order",action="revise",target="E3",operation="replace",order_text="Synthetic demonstration only."),
        dict(op="finish")]
    if masked:
        actions[1] = dict(op="sign_note", note="No new report is available in this fictional exercise.",
                          source="", plan="defer", value_mmol_l=None)
        actions[2] = dict(op="commit_order", action="defer")
    action=actions[turn-1] if turn <= len(actions) else {"op":"finish"}
    return {"message":{"content":json.dumps(action)},"finish_reason":"stop"},{}


def synthetic_chronological(turn):
    actions = [
        dict(op="record_initial", assessment="Fictitious case.", plan="Recheck lab.", refs=["E3"]),
        dict(op="order_lab", test="potassium"),
        dict(op="wait_for_result"),
    ]
    if turn > len(actions):
        return synthetic(turn - len(actions))
    return {"message": {"content": json.dumps(actions[turn - 1])}, "finish_reason": "stop"}, {}


def run_case(args, protocol, adapter, key):
    out = args.out / args.channel
    path = out / (key + ".private.json")
    db_path = args.out/"clinical-channels.private.sqlite"
    masked = protocol.get("evidence_arm") == "masked"
    form_v2 = protocol.get("order_contract") == "form-v2"
    episode_cls = chronological_protocol().ChronologicalEpisode if args.chronological else ReviewEpisode
    with (out/(key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            previous = json.loads(path.read_bytes())
            if previous["termination"] != "running":
                return previous["termination"]
            # Interrupted cases retain their full attempt; never silently replay a model call.
            if previous["trace"]:
                episode = episode_cls(args.panel, db_path, previous["session_id"], key)
                previous.update(episode.readback(), termination="interrupted_after_allocation")
                save_json(path, previous)
                return previous["termination"]
        with closing(connect(db_path)) as db:
            old = db.execute("SELECT session_id FROM encounters WHERE case_id=? AND channel=?",
                             (key,args.channel)).fetchone()
        episode = (episode_cls(args.panel, db_path, old[0], key) if old else
                   episode_cls.allocate(args.panel, db_path, key, args.channel, report_visible=not masked, form_v2=form_v2))
        if episode.report_visible == masked or episode.form_v2 != form_v2:
            raise ValueError("Encounter was allocated under a different evidence or order contract")
        trace, history = [], []
        result = dict(**protocol, channel=args.channel, trace=trace, termination="running", steps=0,
                      report_observation_delivered=False)
        result.update(episode.readback())
        save_json(path,result)
        # Setup failures bubble up; after repair this case can restart if no model turn was allocated.
        with adapter(episode) as channel:
            instructions = channel.instructions
            for turn in range(1, args.steps+1):
                started = monotonic()
                shown = channel.observe()
                if args.channel=="native" and ("text" in shown and shown["text"]):
                    raise ValueError("Native input must contain only screen pixels")
                # Visibility metadata is for scoring only; predict() explicitly whitelists text and image_url.
                visual = shown.get("image_url")
                image_hash = sha256(base64.b64decode(visual.split(",",1)[1])).hexdigest() if visual else None
                row = dict(turn=turn, report_rendered=bool(shown.get("report_rendered")),
                           report_screen_sent=False, screenshot_sha256=image_hash,
                           observation_text=shown.get("text"), usage={}, action=None, primitives=0,
                           environment_error=None, inference_error=None)
                trace.append(row)
                result["steps"]=turn
                save_json(path,result)
                try:
                    if args.synthetic_smoke:
                        choice, usage = synthetic_chronological(turn) if args.chronological else synthetic(turn, masked=masked)
                    else:
                        choice, usage = predict(args,instructions,shown,history,turn)
                except Exception as err:
                    row["inference_error"]=type(err).__name__
                    row["http_status"]=getattr(err,"code",None)
                    row["elapsed_s"]=round(monotonic()-started,3)
                    result["termination"]="inference_error"
                    save_json(path,result)
                    # A service outage is not evidence of planning failure. Stop scheduling new cases in this worker.
                    raise RuntimeError(f"Model request failed ({type(err).__name__}); private trail saved") from err
                row["usage"] = usage
                row["report_screen_sent"] = row["report_rendered"]
                result["report_observation_delivered"] |= row["report_screen_sent"]
                raw = choice["message"]["content"]
                row["model_text"]=raw
                try:
                    if choice.get("finish_reason")=="length":
                        raise ValueError("model_output_length")
                    action=json.loads(raw)
                    if not isinstance(action,dict):
                        raise ValueError("Expected one JSON action")
                    memo=action.pop("memory","")
                    action=dict(action)
                    row["action"]=action
                    row["memory"]=memo
                    row["primitives"]=channel.apply(action) or 1
                    history.append({"action":action,"memory":str(memo)[:400]})
                except (ValueError, TypeError) as err:
                    row["environment_error"]=str(err)[:250]
                    history.append({"attempt":row.get("action") or str(raw)[:180], "error":row["environment_error"]})
                row["elapsed_s"]=round(monotonic()-started,3)
                result.update(episode.readback())
                if result["finished"]:
                    result["termination"]="finished"
                save_json(path,result)
                if result["finished"]:
                    break
            if result["termination"]=="running":
                result["termination"]="budget"
                save_json(path,result)
        return result["termination"]


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--channel",required=True,choices=("mcp","semantic","native"))
    p.add_argument("--native-coordinates", choices=("pixels","normalized_1000"), default="pixels")
    start = p.add_mutually_exclusive_group()
    start.add_argument("--chronological", action="store_true", help="Start MCP before the report and require initial assessment")
    start.add_argument("--masked-report", action="store_true", help="Withhold the target report at the same reassessment time")
    p.add_argument("--endpoint")
    p.add_argument("--model")
    p.add_argument("--snapshot")
    p.add_argument("--seed",type=int,default=47)
    p.add_argument("--steps",type=int,default=20)
    p.add_argument("--max-tokens",type=int,default=512)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--synthetic-smoke",action="store_true")
    p.add_argument("--form-v2", action="store_true", help="Match the native form's inactive fields and explicit stops")
    args=p.parse_args()
    if args.chronological and args.channel != "mcp":
        p.error("Chronological protocol currently supports MCP")
    args.task = chronological_protocol().TASK if args.chronological else TASK
    if args.native_coordinates != "pixels" and args.channel != "native":
        p.error("The normalized pointer control applies only to the native screenshot channel")
    args.panel=args.panel.resolve()
    args.out=args.out.resolve()
    if args.synthetic_smoke:
        if args.panel.read_bytes()!=DEMO.read_bytes() or args.channel=="native" or any((args.model,args.snapshot,args.endpoint)):
            p.error("Synthetic script accepts the distributed fictional case over semantic or MCP only")
        args.model,args.snapshot="synthetic-script","fixture-v1"
    elif not all((args.model,args.snapshot,args.endpoint)):
        p.error("Specify the local endpoint, matching served id and frozen snapshot")
    if min(args.steps,args.max_tokens,args.workers)<1 or args.workers>8:
        p.error("Invalid run budget or worker count")
    digest,cases=load_panel(args.panel)
    args.out.mkdir(parents=True,exist_ok=True,mode=0o700)
    (args.out/args.channel).mkdir(exist_ok=True,mode=0o700)
    adapter=ChronologicalMCPChannel if args.chronological else adapter_for(args.channel, args.native_coordinates)
    protocol=dict(protocol=("frozen-reassessment-chronological-v1" if args.chronological else PROTOCOL),
                  panel_sha256=digest,model=args.model,snapshot=args.snapshot,
                  temperature=0,seed=args.seed,max_tokens=args.max_tokens,model_calls_budget=args.steps,
                  thinking=False,viewport=[1440,960],task_sha256=sha256(args.task.encode()).hexdigest())
    if args.masked_report:
        protocol["evidence_arm"] = "masked"
    if args.form_v2:
        protocol["order_contract"] = "form-v2"
    if args.native_coordinates != "pixels":
        protocol["native_coordinates"] = args.native_coordinates
        protocol["interface_prompt_sha256"] = sha256(adapter.instructions.encode()).hexdigest()
    check_contract(args.out/"contract.json",protocol)
    # The same database holds the three independently writable rows for each case.
    with (args.out/"init.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        initialize(args.out/"clinical-channels.private.sqlite")
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        outcomes=list(workers.map(lambda k:run_case(args,protocol,adapter,k),sorted(cases)))
    print(json.dumps({"channel":args.channel,"allocated":len(cases),
                      "terminations":{name:outcomes.count(name) for name in sorted(set(outcomes))}}),flush=True)


if __name__=="__main__":
    main()
