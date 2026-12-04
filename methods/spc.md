Federal job postings on USAJobs placed in Schedule Policy/Career.

- Data: [USAJobs postings, mirrored on Hugging Face](https://huggingface.co/datasets/abigailhaddad/usajobs-scraping)
- Selection: the search terms and wording rules in [select.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/select.py); no AI decides what is listed
- Claude: writes one plain line per job on what it does ([prompts.yaml](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/prompts.yaml))
- Checks on Claude's text: names, numbers and quotes against the postings ([llm.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/llm.py), [synth.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/synth.py), [subject.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/subject.py))
- Live check: every posting against its usajobs.gov page before sending ([verify.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/verify.py))
