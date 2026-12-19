"""Build Orbit from an exact, user-supplied copy of the public upstream file."""
import argparse
from hashlib import sha256
from pathlib import Path

URL = "https://117.72.210.134/source/c93ca0d141495ae1301b5ccf9367efa1"
DIGEST = "913703805ff3332f203d2ab9752a1b29b4e95928715d160cb525651c2a124943"


def build(src):
    if sha256(src).hexdigest() != DIGEST:
        raise ValueError(f"Expected original bytes (including CRLF) from {URL}")
    base = src.decode("utf-8").replace("\r\n", "\n")
    # Keep inference, simulation, encoding, economic features and greedy decode.
    # Replace the whole proposal / response / tree search and the entry point.
    prefix = f"""# yan-QQ-Orbit | experimental
# Reuses kailang-heavy-v6's trained weights, encoder, belief, simulator,
# greedy decoder and economics, from {URL}
# New joint planning, adversarial transport analysis and paired search below.
"""
    pieces = [prefix, base[:base.index("def _step_toward(")],
              base[base.index("def _roster_value("):base.index("def _marginal_tree_npv(")],
              base[base.index("def exact_economy_components("):base.index("def _build_killer_opp_action(")],
              base[base.index("_DILATIONS = ("):base.index("_ROOT_SYM = 0")],
              Path(__file__).with_name("policy.py").read_text(encoding="utf-8")]
    result = "\n".join(pieces).encode("utf-8")
    if len(result) > 10_000_000:
        raise ValueError("Submission too large")
    compile(result, "Orbit.py", "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("use a separate output")
    data = build(args.source.read_bytes())
    args.output.write_bytes(data)
    print(sha256(data).hexdigest(), len(data), args.output)
