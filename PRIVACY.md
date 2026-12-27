# Privacy notice for the Med MAO demo

**Who runs it:** Sai Arun Mendu, mendusaiarun9@gmail.com

This notice covers the public Med MAO demo, which runs the code in this repository on Hugging Face Spaces, at
[huggingface.co/spaces/ArunMendu/MED_MAO](https://huggingface.co/spaces/ArunMendu/MED_MAO). The repository itself collects nothing.
The notice describes what the demo's code does with what you type. It is not a statement that the demo meets any law, and it is not legal advice.

**Do not type personal or medical details.** That means anything about yourself or anyone else: names, dates of birth,
record numbers, addresses, or your own symptoms or medicines. The demo tries to remove such details before your
question leaves it, but it uses fixed rules and it will miss some.

## What happens to your question

1. **The demo checks it first.** A question that clearly describes an emergency, a question about someone's own
   medicine or dose, and a question outside the demo's area each get a fixed reply, and nothing is sent anywhere. A
   question that may describe an emergency gets an emergency notice above its results, and is searched like any other
   question.
2. **It removes the personal details it recognises.** Names, birth dates, record numbers and similar details that it
   recognises are taken out. Names and numbers written without a title or a label such as "Patient:" often stay. This
   step is rule-based and can miss things. That is why you are asked not to type them.
3. **Two services receive the cleaned question,** and no others:
   - **PubMed** (the US National Library of Medicine's E-utilities, `eutils.ncbi.nlm.nih.gov`) receives search terms
     built from the cleaned question's words. PubMed is in the United States. The request names this demo as its tool
     and carries no account or personal identifier of yours.
   - **Qdrant Cloud**, the database that holds the article library, receives the cleaned question as numbers: one list
     computed by a local model from its meaning, and one list naming its words by their places in the library's public
     word list. These numbers can be turned back into the words they name. The library's database is hosted in the
     EU, on AWS in Frankfurt, Germany. That does not mean your question stays in the EU: PubMed is in the United
     States, and this notice cannot say where Hugging Face runs the demo.

   The ranking model, MedCPT, runs inside the demo. No AI service is called, and nothing is sent to an AI provider.
4. **Text of more than 300 characters** is not sent to PubMed, only to the library. The question box takes at most
   8,000 characters. The public demo has no report tab for now: it returns when PDF uploads do.

## The Medical updates tab

This tab shows news, with short texts in the sources' own words, from the World Health Organization, the European Medicines Agency, the European Centre for
Disease Prevention and Control and ClinicalTrials.gov. While somebody has the demo open, its server asks these sources
for news about twice a day, with the same fixed requests for everyone. Nothing about you is sent to them: not your
question, not the filters you choose, not your network address. In the same way the server, not your browser, asks GitHub
for one public file in which we keep older entries, earlier titles and earlier trial records from the last three of these
sources; that file holds nothing about visitors. The news is not used in the search or its answers. If you open a link, your browser goes to that
source's own website, and its privacy terms apply there.

## What is kept, and for how long

- **Your question and the results.** The demo does not save them to a file, a database or a log. While your browser tab
  stays open, the demo's server keeps your conversation in memory so it can show it to you. The **Clear conversation**
  button clears it, and so does the end of your browser session or a restart of the demo.
- **Your network address.** The demo reads the address it receives through Hugging Face's proxies, so it can limit how
  many searches one visitor makes: 60 a minute per address. It keeps the address only in memory, as the key of a
  counter, and does not write it to its log. The address goes when the demo restarts, or sooner when 4,096 newer
  addresses or session numbers have pushed it out. Nothing expires it on a timer, so a quiet demo can keep it for days.
- **A random session number.** Each browser session gets a random number, such as `st-1a2b3c4d`, that does not identify
  you. The demo's log records that number, a request number and the length of your question for each search, but never
  its words. Those log lines go to the demo's console. Hugging Face keeps the console for the person who runs the
  demo; this notice cannot say for how long.
- **Saved example searches** were stored by the people who built the demo, not from visitors.

The demo's own code sets no cookies. Streamlit, the web framework it is built on, may set the technical cookies it
needs to work. There are no accounts, and the demo takes no files or recordings: its server refuses a file that is sent
to it and does not keep it. Streamlit's usage statistics are switched off.

**Another setup.** Someone running the code with a Redis database attached gets a different limiter. It counts in
Redis, and when a visitor goes over the per-minute limit it writes that visitor's address to the log. The public demo
has no Redis.

## Hugging Face

The demo runs on Hugging Face Spaces. Hugging Face receives your connection, including your network address, before
the demo does. What it records and how long it keeps it are set by its own terms and privacy policy. This demo's code
does not control them.

## Legal basis

The legal basis is legitimate interests (GDPR Article 6(1)(f)): answering the search you ask for, and protecting the
demo from overuse. The demo is not meant to receive health data about a person, and asks you not to enter any.

## Your rights

Under data-protection law, including the GDPR where it applies, you can ask the person who runs the demo whether they
hold data about you. You can also ask for a copy, for a correction, for deletion, or to object to its use. Because the
demo stores no questions and keeps addresses only in memory, there is usually nothing it can find again. Contact:
Sai Arun Mendu, mendusaiarun9@gmail.com.

You can also complain to a data-protection supervisory authority, for example the one where you live or work.

Report a problem with the demo as an issue on [github.com/Mendu9/Med_mao](https://github.com/Mendu9/Med_mao), without
medical or personal details.
