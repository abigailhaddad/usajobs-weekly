Higher-grade federal job postings on USAJobs that were open for applications only briefly.

- Data: [USAJobs postings, mirrored on Hugging Face](https://huggingface.co/datasets/abigailhaddad/usajobs-scraping)
- Selection: window and grade rules in [select.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/select.py), other pay plans by [pay_equivalents.yaml](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/pay_equivalents.yaml)
- Claude: writes one plain line per job on what it does, the opening and the subject line ([prompts.yaml](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/prompts.yaml))
- Checks on Claude's text: names, numbers and quotes against the postings ([llm.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/llm.py), [synth.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/synth.py), [subject.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/subject.py))
- Live check: every posting against its usajobs.gov page before sending ([verify.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/verify.py))
