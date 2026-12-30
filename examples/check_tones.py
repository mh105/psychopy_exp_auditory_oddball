"""Cross-check a completed PsychoPy CSV against the P300 design and marker order."""

import argparse
import csv
from pathlib import Path

# auditory_oddball.py: trigger_table, condition_setup and set_tone_frequency.
TONES = {False: (41, "regular", 440), True: (42, "oddball", 880)}
FLAGS = {"false": False, "true": True, "0": False, "1": True}


def expected_codes(file):
    rows = csv.DictReader(file)
    field = "tone_is_oddball"
    if (rows.fieldnames or []).count(field) != 1:
        raise ValueError(f"Expected one {field} column")
    codes = []
    for row in rows:
        cell = row[field]
        if cell is None:
            raise ValueError(f"Short CSV row at line {rows.line_num}")
        flag = cell.strip().lower()
        if not flag:  # instruction and other non-tone rows
            continue
        if flag not in FLAGS:
            raise ValueError(f"Invalid {field} at line {rows.line_num}")
        codes.append(TONES[FLAGS[flag]][0])

    if len(codes) != 100:
        raise ValueError(f"Expected 100 tone trials, got {len(codes)}")
    for start in range(0, 100, 5):
        chunk = codes[start:start + 5]
        if chunk[0] != TONES[False][0] or chunk.count(TONES[True][0]) != 1:
            raise ValueError(f"Check trials {start + 1}–{start + 5}: "
                             "expected a regular first and one oddball in positions 2–5")
    return codes


def check_markers(expected, file):
    actual = [int(line) for line in file if line.strip()]
    if len(actual) != len(expected):
        raise ValueError(f"Expected {len(expected)} tone markers, got {len(actual)}")
    for trial, (want, got) in enumerate(zip(expected, actual), 1):
        if want != got:
            raise ValueError(f"Trial {trial}: expected marker {want}, got {got}")


def write_key(path):
    # Keep the optional export independent of the experiment environment.
    import sstim
    from rdflib import DCTERMS, Graph, Literal, RDF

    key = Graph()
    for code, role, hz in TONES.values():
        tone = sstim.Stimulus(f"https://example.org/p300/104/{role}/",
                              label=f"Task 104 {role} tone",
                              description="Configured tone with hamming=True.")
        tone.channel(role, signal=tone.signal(hz=hz), seconds=0.2)
        graph = tone.graph()
        kind = graph.namespace_manager.expand_curie("sstim:StimulusSpecification")
        stimulus = graph.value(predicate=RDF.type, object=kind, any=False)
        graph.add((stimulus, DCTERMS.identifier, Literal(str(code))))
        key += graph
    report = sstim.validate(key, profile="core", version="0.22.0")
    if not report.ok:
        raise ValueError(str(report))
    turtle = key.serialize(format="turtle")
    with path.open("x", encoding="utf-8") as file:
        file.write(turtle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--markers", type=Path, help="One tone marker per line, in trial order")
    parser.add_argument("--key", type=Path, help="New SSTIM Turtle file with two tone definitions")
    args = parser.parse_args()
    try:
        with args.csv.open(encoding="utf-8-sig", newline="") as file:
            codes = expected_codes(file)
        if args.markers:
            with args.markers.open(encoding="utf-8-sig") as file:
                check_markers(codes, file)
            print("Tone markers match the CSV in trial order.")
        if args.key:
            write_key(args.key)
        for code, role, hz in TONES.values():
            print(f"{code}: {codes.count(code)} {role} trials at {hz} Hz")
    except (OSError, ValueError, ImportError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
