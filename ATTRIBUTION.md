# Attribution for article material

This repository's own licence (Apache-2.0) does not cover the works named here. Each keeps its own licence.

## Article text in this repository

One excerpt, used as a test fixture: `tests/fixtures/corpus/jats_ccby_PMC9102954.xml`. It is shortened, and the authors'
e-mail addresses have been removed.

| article | authors | journal, DOI | licence |
|---|---|---|---|
| [Modifiable Host Factors for the Prevention and Treatment of COVID-19: Diet and Lifestyle/Diet and Lifestyle Factors in the Prevention of COVID-19](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9102954/) | Sawako Hibino, Kazutaka Hayashida, Shaw Watanabe, Rosa Casas | Nutrients, [10.3390/nu14091876](https://doi.org/10.3390/nu14091876) | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |

## The articles the assistant searches

The assistant searches 584 open-access PubMed Central articles, of which four are withheld and never shown. Their texts are
not in this repository. Their licences
are 468 CC BY, 108 CC BY-NC and 8 CC BY-NC-SA, counted in `manifests/corpus.manifest.json`.

One of them, [PMC13111897](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13111897/), names no authors. It is the
"2026 International Congress Abstract Supplement", Global Advances in Integrative Medicine and Health, 2026,
[10.1177/27536130261435240](https://doi.org/10.1177/27536130261435240), CC BY-NC 4.0. It is credited to its
contributors collectively.

`mao/data/corpus_v1_vocabulary.txt` is the word list of those articles: every distinct word, one per line, sorted.
Keyword search needs it. It is a sorted list of single words, not an excerpt of any article, and holds no running text. This is the
project's own reading, not legal advice.

`mao/data/saved_searches.json` holds the demo's saved example searches. They quote, word for word and with their
sources, library passages and the conclusions of PubMed abstracts, as the demo showed them on the day they were stored.
Each passage keeps its article's licence, and each abstract its publisher's.

Some article titles are used word for word as benchmark questions in `mao/data/benchmark_v1.json`.

## Titles in the Medical updates tab

The tab shows titles, dates, links and short extracts from WHO (for information, not for sale or commercial use), EMA (reuse allowed when EMA
is named), ECDC ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), shortened by us) and ClinicalTrials.gov (source
named, with the date of its data). `tests/medical_updates/data/` holds short samples of these lists for the tests, and
`updates-history.json` on the branch `updates-history` keeps older entries of EMA, ECDC and ClinicalTrials.gov, none of WHO.
These texts are not under this repository's licence. Whoever earns money with a copy of this app must ask WHO first.
