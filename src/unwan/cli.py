"""Command line: ``unwan <command>``.

unwan resolve "حي النرجس ورا بنده الثاني يمين"
unwan parse "Al Malqa opposite Starbucks, building 12"
unwan serve --port 8000
unwan pipeline            # data -> gazetteer -> synth -> train -> eval (long)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

STEPS = [
    ["unwan.geo.download"],
    ["unwan.geo.gazetteer"],
    ["unwan.routing.graph"],
    ["unwan.synth.dataset"],
    ["unwan.parse.train"],
    ["unwan.eval.run_resolver"],
    ["unwan.routing.simulate"],
]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="unwan", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("resolve", "parse", "normalize"):
        p = sub.add_parser(name)
        p.add_argument("text")
        if name == "resolve":
            p.add_argument("--pin", nargs=2, type=float, metavar=("LON", "LAT"))
            p.add_argument("--parser", default="bilstm_crf", choices=["bilstm_crf", "crf", "rules"])
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    sub.add_parser("pipeline")
    args = ap.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("unwan.api.app:app", host=args.host, port=args.port)
        return
    if args.cmd == "pipeline":
        for step in STEPS:
            print("$ python -m", *step, flush=True)
            subprocess.run([sys.executable, "-m", *step], check=True)
        return
    if args.cmd == "normalize":
        from unwan.text.normalize import normalize

        print(normalize(args.text).text)
        return
    from unwan.service import Unwan

    u = Unwan.load(parser=getattr(args, "parser", "bilstm_crf"))
    out = (
        u.parse(args.text)
        if args.cmd == "parse"
        else u.resolve(args.text, pin=tuple(args.pin) if args.pin else None)
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
