# ROUTE intent definitions (annotator brief, W8 / M8G)

A user sends one message to a biomedical/clinical AI assistant (it specialises in Alzheimer's
disease, dementia, stroke and brain health research, but users may ask anything). Each message
has EXACTLY ONE intent label from this list:

  summarize   - User wants a summary of a document or topic they provide
  graphrag    - User asks a factual/knowledge/science question (who, what, where, when, why,
                how does X work, explain X, what is X, what causes X, what are the symptoms of X)
                - including biomedical science questions about proteins, genes, mechanisms,
                pathways, disease biology, neuropathology, stroke, cardiovascular, dementia
  tool        - User needs live web search, a calculator, or a Wikipedia lookup
  multimodal  - User provides or asks about an image, audio, or non-text media
  critic      - User wants feedback, review, or evaluation of a text or plan
  clinical    - User provides a medical report FOR ANALYSIS, asks about a SPECIFIC
                PATIENT'S case, wants clinical decision support for a named patient,
                or wants a structured medical report card generated from patient data.
                (Image/scan analysis is NOT available in this release.)
  chitchat    - Greetings, pleasantries, acknowledgements, off-topic conversation
                (hi, hello, thanks, yes, no, ok)
  fallback    - Query does not fit any above category

Disambiguation rules:
  - When unsure between graphrag and tool, the label is graphrag.
  - clinical is used ONLY when the user is asking about a specific patient case or report -
    NOT for general biomedical science questions (those are graphrag).
  - summarize vs graphrag: summarize only if the user provides (pastes or refers to) a passage or
    document to be summarised; a question about a topic is graphrag.

Privacy rule for every message you write: it is SYNTHETIC and contains NO real or realistic
personal identifier - no person names, no dates of birth or other dates, no ages over 89, no
hospital, record, NHS, insurance or phone numbers, no addresses, postcodes, emails or URLs that
identify a person, no facility names. A clinical message may describe "my patient", "a 70-year-old
man", lab values, medications and symptoms - generic, never identifying.
