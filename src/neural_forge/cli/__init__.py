"""Command-line adapter for the graph and Studio services."""

import argparse
import json
import sys
import traceback
from pathlib import Path

from neural_forge.diagnostics import NFError, ValidationReport
from neural_forge.graph import load_graph, validate

from ._doctor import doctor

_EXIT_BY_CATEGORY = {"E100": 2, "E200": 2, "E300": 2, "E400": 3, "E500": 3, "E600": 4}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nf", description="Neural Forge graph tools and local Studio")
    commands = parser.add_subparsers(dest="command", required=True)

    doctor_parser = commands.add_parser("doctor", help="check the Python, PyTorch, and CUDA runtime")
    doctor_parser.add_argument("--require-cuda", action="store_true", help="fail if CUDA cannot run")
    validate_parser = commands.add_parser("validate", help="check NFIR structure, topology, and shapes")
    inspect_parser = commands.add_parser("inspect", help="show NFIR shapes and static model statistics")
    compile_parser = commands.add_parser("compile", help="build a PyTorch module from a valid NFIR graph")
    compile_parser.add_argument("graph", help="path to an NFIR JSON file")
    compile_parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
    compile_parser.add_argument("--seed", type=int, help="deterministic initialization seed")
    studio_parser = commands.add_parser("studio", help="serve the local Visual Architecture Studio")
    studio_parser.add_argument("--port", type=int, default=8765, help="loopback port (default: 8765)")
    studio_parser.add_argument("--debug", action="store_true", help="show local tracebacks on errors")
    studio_parser.set_defaults(json=False)
    desktop_parser = commands.add_parser("desktop", help="launch the Windows desktop development preview")
    desktop_parser.add_argument("--state-root", type=Path, help="separate desktop state directory")
    desktop_parser.add_argument("--python", type=Path, help="approved absolute Windows Python interpreter")
    desktop_parser.add_argument("--smoke", action="store_true", help="verify the host without opening a window")
    desktop_backend = commands.add_parser("desktop-backend", help="run the desktop host's private backend")
    desktop_backend.add_argument("--assets", type=Path, required=True)
    desktop_backend.add_argument("--examples", type=Path, required=True)
    desktop_backend.add_argument("--state-root", type=Path, required=True)
    desktop_backend.set_defaults(json=False, debug=False)
    for command in (validate_parser, inspect_parser):
        command.add_argument("graph", help="path to an NFIR JSON file")
        command.add_argument("--structure-only", action="store_true", help="check the NFIR wire format only")
    for command in (doctor_parser, validate_parser, inspect_parser, compile_parser, desktop_parser):
        command.add_argument("--json", action="store_true", help="emit machine-readable JSON")
        command.add_argument("--debug", action="store_true", help="show local tracebacks on errors")

    args = parser.parse_args(argv)
    if args.command == "validate":
        payload: dict[str, object] = {"scope": "structure" if args.structure_only else "semantic"}
    else:
        payload = {}
    exit_code = 0
    try:
        if args.command == "desktop-backend":
            from neural_forge.desktop.backend import serve_desktop

            return serve_desktop(args.assets, args.examples, args.state_root, sys.stdin, sys.stdout)
        if args.command == "studio":
            if not 1 <= args.port <= 65535:
                studio_parser.error("--port must be between 1 and 65535")
            from neural_forge.studio import serve

            serve(args.port)
            return 0
        if args.command == "desktop":
            from neural_forge.desktop.preview import preview

            if args.python is not None and not args.python.is_absolute():
                desktop_parser.error("--python must be an absolute Windows path")
            payload = preview(state_root=args.state_root, python=args.python, smoke=args.smoke)
        elif args.command == "doctor":
            payload = doctor(require_cuda=args.require_cuda)
            exit_code = 0 if payload["ok"] else 3
        elif args.command == "compile":
            from neural_forge import compile_graph

            graph = validate(load_graph(args.graph)).require_valid()
            compiled = compile_graph(graph, device=args.device, seed=args.seed)
            payload = {
                "ok": True, "graph_digest": compiled.graph_digest,
                "parameter_count": compiled.parameter_count, "device": str(compiled.model.device),
                "steps": len(compiled.plan.steps),
            }
        else:
            graph = load_graph(args.graph)
            if args.structure_only and args.command == "inspect":
                payload = {
                    "name": graph.name,
                    "schema_version": graph.schema_version,
                    "registry_revision": graph.registry_revision,
                    "graph_digest": graph.graph_digest,
                    "node_count": len(graph.nodes),
                    "edge_count": len(graph.edges),
                }
            elif args.structure_only:
                payload.update(ValidationReport().to_dict())
            else:
                report = validate(graph)
                if args.command == "inspect" and report.validated_graph is not None:
                    payload = report.validated_graph.to_dict()
                else:
                    payload.update(report.to_dict())
                    exit_code = 0 if report.ok else 2
    except NFError as exc:
        payload.update(ValidationReport((exc,)).to_dict())
        exit_code = _EXIT_BY_CATEGORY.get(exc.code.partition("_")[0], 70)
        if args.debug:
            traceback.print_exc()
    except KeyboardInterrupt:
        return 5
    except Exception:
        error = NFError(
            "E900_INTERNAL", "Unexpected internal error",
            hint="Run again with --debug to see a local traceback.",
        )
        payload.update(ValidationReport((error,)).to_dict())
        exit_code = 70
        if args.debug:
            traceback.print_exc()

    if args.json:
        print(json.dumps(payload, allow_nan=False, separators=(",", ":")))
    elif exit_code:
        for diagnostic in payload["diagnostics"]:
            print(f"{diagnostic['code']}: {diagnostic['message']}", file=sys.stderr)
            if args.command == "studio" and diagnostic.get("hint"):
                print(diagnostic["hint"], file=sys.stderr)
    elif args.command == "validate":
        print("NFIR structure and attributes are valid." if args.structure_only else "NFIR graph is valid.")
    else:
        print(json.dumps(payload, allow_nan=False, indent=2))
    return exit_code
