The week's least plain-language federal job titles on USAJobs, each with a plainer version.

- Data: [USAJobs postings, mirrored on Hugging Face](https://huggingface.co/datasets/abigailhaddad/usajobs-scraping)
- Selection: the week's distinct titles, in [titles.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/titles.py)
- Claude: picks the least plain titles and writes a plain title from each job's duties ([prompts.yaml](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/prompts.yaml))
- Checks on Claude's text: names, numbers and quotes against the postings ([llm.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/llm.py), [synth.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/synth.py))
- Live check: every posting against its usajobs.gov page before sending ([verify.py](https://github.com/abigailhaddad/usajobs-weekly/blob/main/src/usajobs_weekly/verify.py))
