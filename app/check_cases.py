"""Run every edge case in the dashboard's gallery and check it still shows what it claims.

    python app/check_cases.py        # exit code 1 if a case no longer behaves as its card says
"""
import sys

from engine import Engine, Settings


def main():
    eng, s = Engine(), Settings()
    cases, bad = eng.cases(s), 0
    for c in cases:
        r = eng.run(c["scenario"], s)
        safe, naive = r["safe"], r["naive"]
        want_hit = c["expect"].startswith("HIT")
        ok = (safe["verdict"] == "HIT" and safe["correct"]) if want_hit else safe["verdict"] == "MISS"
        if "plain cosine" in c["expect"]:   # the naive cache must really get it wrong
            ok = ok and naive["verdict"] == "HIT" and (naive["correct"] is False or bool(naive.get("unsafe")))
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {c['title']:36} SafeCache {safe['verdict']:4} {safe['reason'] or '':15} "
              f"plain cosine {naive['verdict']:4} correct={naive['correct']} unsafe={naive.get('unsafe', [])}")
    print(f"{len(cases)} cases, {bad} failing")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
