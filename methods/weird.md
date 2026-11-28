Federal job postings on USAJobs in occupations that are rarely posted.

- Data: [USAJobs postings, mirrored on Hugging Face](https://huggingface.co/datasets/abigailhaddad/usajobs-scraping)
- Selection: rare-series rule in [select.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/select.py)
- Claude: writes the opening and one line per job ([prompts.yaml](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/prompts.yaml))
- Checks on Claude's text: names, numbers and quotes against the postings ([llm.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/llm.py), [synth.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/synth.py))
- Live check: every posting against its usajobs.gov page before sending ([verify.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/verify.py))
