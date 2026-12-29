"""Builds tests/fixtures/injury_report.pdf: made-up players in the same column
layout as the NBA's real report. Run from the project folder:

    python tests/fixtures/make_injury_report.py
"""

from pathlib import Path

OUT = Path(__file__).with_name("injury_report.pdf")
X = {"date": 24, "time": 121, "matchup": 201, "team": 265, "player": 426, "status": 587,
     "reason": 667}
HEADER = [(23, "Game"), (53, "Date"), (120, "Game"), (149, "Time"), (200, "Matchup"),
          (264, "Team"), (425, "Player"), (457, "Name"), (586, "Current"), (624, "Status"),
          (666, "Reason")]


def words(column, y, text):
    """One piece of text per word, as the real report does."""
    x = X[column]
    for word in text.split():
        yield x, y, word
        x += 5 * len(word) + 4


def row(y, **cells):
    for column, text in cells.items():
        yield from words(column, y, text)


PAGES = [
    [(289, 533, "Injury"), (356, 533, "Report:"), (399, 50, "Page"),
     *[(x, 480, w) for x, w in HEADER],
     *row(459, date="12/28/2026", time="07:30 (ET)", matchup="NOP@TOR",
          team="New Orleans Pelicans", player="Sample, Alex", status="Out",
          reason="Injury/Illness - Left Knee Surgery"),
     *row(437, player="Tester Jr., Jordan", status="Questionable", reason="Personal Reasons"),
     # A long reason wraps above and below its row.
     *words("player", 408, "Wrap-Around, Casey"), *words("status", 408, "Doubtful"),
     *words("reason", 415, "Injury/Illness - Right Shin /Tibia"),
     *words("reason", 401, "Inflammation"),
     *row(378, team="Toronto Raptors", player="Example, Sam", status="Available",
          reason="Injury/Illness - Left Ankle Sprain")],
    # Page two: no column header, and the game and team carry over.
    [(289, 533, "Injury"), (399, 50, "Page"),
     *row(505, player="Carry, Over", status="Probable", reason="Injury/Illness - Illness"),
     *row(470, time="09:00 (ET)", matchup="GSW@PHX", team="Golden State Warriors",
          reason="NOT YET SUBMITTED")],
]


def build(pages) -> bytes:
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for page in pages:
        stream = "\n".join(
            "BT /F1 8 Tf 1 0 0 1 {} {} Tm ({}) Tj ET".format(
                x, y, text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)"))
            for x, y, text in page)
        number = len(objects) + 1
        kids.append(f"{number} 0 R")
        objects.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 842 595] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {number + 1} 0 R >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode("latin-1")
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{start}\n%%EOF\n").encode()
    return out


if __name__ == "__main__":
    OUT.write_bytes(build(PAGES))
    print(f"Wrote {OUT}")
