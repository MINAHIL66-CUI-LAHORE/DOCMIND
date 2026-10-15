"""Generate samples/orchard-lane-handbook.pdf, a small multi-page PDF to try DocMind with.

    python scripts/make_sample_pdf.py            (needs: pip install reportlab)
"""

from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

PAGES: list[tuple[str, list[str]]] = [
    (
        "Orchard Lane Bicycle Cooperative: Member Handbook",
        [
            "Welcome to the Orchard Lane Bicycle Cooperative. We are a member-owned workshop that has repaired, "
            "recycled and lent bicycles to the neighbourhood since 2014. This handbook explains how membership "
            "works, what the workshop offers, and how decisions are made.",
            "The cooperative is run entirely by its members. There are 412 active members as of this edition, "
            "and every member has exactly one vote regardless of how long they have belonged or how much they "
            "volunteer.",
            "Our mission is simple: keep bicycles on the road and out of landfill, and teach anyone who is "
            "curious how to fix their own bike.",
        ],
    ),
    (
        "Membership and fees",
        [
            "Standard membership costs 45 dollars per year. Students and people over 65 pay a reduced fee of "
            "25 dollars per year. A household membership covering up to four people living at the same address "
            "costs 80 dollars per year.",
            "Members who volunteer at least six hours in a calendar quarter receive a 10 percent discount on "
            "all parts and accessories sold in the shop. Volunteering twelve hours or more in a quarter "
            "earns a free annual tune-up.",
            "Memberships renew on the first of January. A member who has not renewed by 31 January loses "
            "voting rights until the fee is paid, but keeps access to the open workshop.",
            "Fees are non-refundable after 30 days. Within the first 30 days, a member can request a full "
            "refund by emailing the treasurer.",
        ],
    ),
    (
        "The workshop and opening hours",
        [
            "The open workshop is available to all members on Tuesday and Thursday from 5 pm to 9 pm, and on "
            "Saturday from 10 am to 4 pm. The workshop is closed on public holidays and during the annual "
            "stock-take in the last week of August.",
            "Each member may book a repair stand for up to two hours at a time. Stands are first come, first "
            "served, and there are six stands in total. A volunteer mechanic is always on duty to help, but "
            "will teach rather than do the work for you.",
            "Tools may not leave the workshop. The truing stand, the chain-whip set and the headset press are "
            "the most requested tools, so please return them to the wall board straight after use.",
        ],
    ),
    (
        "The loan fleet",
        [
            "The cooperative keeps a fleet of 18 loan bicycles, including 4 cargo bikes and 3 child trailers. "
            "Loans are free for members and last up to seven days. A refundable deposit of 50 dollars is "
            "required for cargo bikes.",
            "Loan bikes must be locked with the supplied D-lock whenever they are left unattended. If a loan "
            "bike is stolen because it was left unlocked, the borrower is responsible for half the "
            "replacement cost.",
            "To reserve a bike, use the booking sheet by the workshop door or message the fleet coordinator. "
            "Reservations can be made up to four weeks in advance.",
        ],
    ),
    (
        "Governance and meetings",
        [
            "The annual general meeting takes place on the second Sunday of March. At the meeting members elect "
            "a board of five: a chair, a treasurer, a secretary, a workshop lead and a fleet coordinator. "
            "Board members serve two-year terms and may serve at most three consecutive terms.",
            "Any member may propose a motion by submitting it in writing to the secretary at least 14 days "
            "before the meeting. A motion passes with a simple majority of the votes cast, except changes to "
            "the constitution, which need a two-thirds majority.",
            "The quorum for the annual general meeting is 40 members, or one tenth of the membership, whichever "
            "is larger. Members who cannot attend may appoint a proxy in writing.",
        ],
    ),
]


def build(path: Path) -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2.5 * cm, rightMargin=2.5 * cm, topMargin=2.5 * cm)
    story = []
    for i, (title, paragraphs) in enumerate(PAGES):
        story.append(Paragraph(title, styles["Title"] if i == 0 else styles["Heading1"]))
        story.append(Spacer(1, 0.5 * cm))
        for text in paragraphs:
            story.append(Paragraph(text, styles["BodyText"]))
            story.append(Spacer(1, 0.3 * cm))
        if i < len(PAGES) - 1:
            story.append(PageBreak())
    doc.build(story)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "samples" / "orchard-lane-handbook.pdf"
    out.parent.mkdir(exist_ok=True)
    build(out)
    print(f"wrote {out}", file=sys.stderr)
