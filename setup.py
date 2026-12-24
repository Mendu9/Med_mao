from setuptools import setup, find_packages

setup(
    name="mao",
    version="1.0.0",
    packages=find_packages(),
    # SR-05: the frozen related-term map R (related-terms@rule-0.2), read by the applicability engine at import
    package_data={"mao.applicability": ["related_terms_rule_0_2.json"]},
    python_requires=">=3.11",
)
