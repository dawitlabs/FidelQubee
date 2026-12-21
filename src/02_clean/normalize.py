"""Show how a single Amharic and Afaan Oromoo sentence pair is cleaned."""

import argparse

from fidelqubee.normalization import AmharicNormalizer, OromoNormalizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--am", default="ሠላም  ዓለም", help="Amharic text")
    parser.add_argument("--om", default="Qu’aana", help="Afaan Oromoo text")
    args = parser.parse_args()

    am = AmharicNormalizer().normalize(args.am)
    om = OromoNormalizer().normalize(args.om)
    for language, result in (("Amharic", am), ("Afaan Oromoo", om)):
        print(f"{language}: {result.raw!r} -> {result.text!r}")
        for rule, count in result.edits_by_rule().items():
            if count:
                print(f"  {rule}: {count}")


if __name__ == "__main__":
    main()
