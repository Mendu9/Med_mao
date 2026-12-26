from setuptools import setup, find_packages

setup(
    name="mao",
    version="1.0.0",
    packages=find_packages(),
    # SR-05: the frozen related-term map R (related-terms@rule-0.2), read by the applicability engine at import
    package_data={"mao.applicability": ["related_terms_rule_0_2.json", "narrower_terms_0_2.json"],
                  "mao.capabilities.case_to_evidence": ["data/study_profiles_0_4_0.json", "data/quotable_sentences_1_0_0.json",
                                                         "data/slice_vocabulary_0_1_0.json"]},
    python_requires=">=3.11",
)
