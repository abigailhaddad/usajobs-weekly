"""Bugs from the Dec 21, 2026 newsletter review, each kept from coming back."""
from usajobs_weekly import llm

# The posting's own words (USAJobs 895754700, DISA, read 2026-12-21).
DISA = ("SUPV INTERDISCIPLINARY | Defense Information Systems Agency | Duties Help Serves as Chief, Command and Control (C2) "
        "and Intel Division, representing the division on technical and managerial matters.")


def test_a_connector_left_after_the_first_word_is_not_part_of_the_name():
    """senior-tech, Dec 7 week: "Leads the Command and Control (C2) and Intel Division ..." was rejected as naming "the
    Command and Control", which the posting doesn't have with "the", and the job went out with no line under it."""
    note = "Leads the Command and Control (C2) and Intel Division, representing the division on technical matters."
    assert llm.names_missing(note, DISA) == []
    # a name the posting really doesn't have is still caught, "the" or not
    assert llm.names_missing("Leads the Space Operations Division.", DISA) == ["Space Operations Division"]
    assert llm.names_missing("Heads the C2 and Intel Division.", DISA) == ["C2 and Intel Division"]
