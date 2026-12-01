Oddities from the week's federal job postings on USAJobs, in three sections: rarely posted occupations, the least plain-language titles, and the postings with the most copyediting errors.

- Data: [USAJobs postings, mirrored on Hugging Face](https://huggingface.co/datasets/abigailhaddad/usajobs-scraping)
- Rare occupations: the rare-series rule in [select.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/select.py)
- Plain-language titles: the week's distinct titles, in [titles.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/titles.py)
- Copyediting errors: the code error screen that ranks postings, in [edits.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/edits.py)
- Claude: writes each section's opening, the subject line and one line per weird job, picks the least plain titles and writes a plain title from each job's duties, and copyedits the top-ranked postings ([prompts.yaml](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/prompts.yaml))
- Checks on Claude's text: names, numbers and quotes against the postings ([llm.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/llm.py), [synth.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/synth.py), [subject.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/subject.py))
- Live check: every posting against its usajobs.gov page before sending ([verify.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/verify.py))
