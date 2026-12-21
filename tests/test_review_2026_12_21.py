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


def test_a_trailing_posting_number_is_left_off_the_shown_title():
    """usajobs-oddities, Dec 7 week: "Multimedia Specialist #5472" (the Senate's posting number in the title)."""
    from usajobs_weekly.titles import display_title
    assert display_title("Multimedia Specialist #5472") == "Multimedia Specialist"
    assert display_title("BROADCAST PRODUCTION DIRECTOR #189") == "Broadcast Production Director"
    assert display_title("Specialist #1 Fan") == "Specialist #1 Fan"          # only a number at the very end
    assert display_title("Title 32 Technician") == "Title 32 Technician"


def test_the_weird_jobs_lead_must_fit_every_job_or_give_examples():
    """usajobs-oddities, Dec 7 week: "Jobs that keep big machines moving" headed eight jobs, four of them not machines."""
    guide = llm.P["guides"]["weird"]
    assert "true of every job in the list" in guide and "only some of them share" in guide
