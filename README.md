# usajobs-weekly

Weekly emails about federal job postings on USAJobs, each a topic of the Federal Data Stories newsletter.

## Links

- Website, archive and sign-up: [Federal Data Stories](https://data-stories.abigailhaddad.com/), where each topic's page has its past editions and a "How this is made" section (written from [`methods/`](methods/))
- Data: [USAJobs postings, mirrored on Hugging Face](https://huggingface.co/datasets/abigailhaddad/usajobs-scraping)

## How it works

- [`.github/workflows/weekly.yml`](.github/workflows/weekly.yml): the schedule, and when a run saves drafts or sends
- [`run.py`](src/usajobs_weekly/run.py): builds each topic's email for one week
- [`select.py`](src/usajobs_weekly/select.py), [`edits.py`](src/usajobs_weekly/edits.py), [`titles.py`](src/usajobs_weekly/titles.py): which postings each topic lists
- [`prompts.yaml`](src/usajobs_weekly/prompts.yaml): Claude's prompts, model and label sets, and the words of every email (topic names and tags, subject lines, headings, footer); [`llm.py`](src/usajobs_weekly/llm.py) and [`synth.py`](src/usajobs_weekly/synth.py) check what it writes
- [`verify.py`](src/usajobs_weekly/verify.py): checks every posting against its live usajobs.gov page before sending
- [`methods.py`](src/usajobs_weekly/methods.py): writes the "How this is made" pages in `methods/`

## Running locally

```
pip install -e ".[test]"
usajobs-weekly --no-llm --mode dry-run --out out
pytest -q
```

## License

MIT (see [`LICENSE`](LICENSE)).
