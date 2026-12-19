# Data and Licensing Notice

The MIT License in `LICENSE` applies to original code and repository
documentation authored for this project.

The empirical benchmark is derived from public Wikimedia services, including
Wikidata revision histories and Turkish Wikipedia pageview traces. Upstream
source material remains subject to the applicable Wikimedia terms and
licenses. The MIT License should not be interpreted as relicensing third-party
source material.

The repository treats Wikidata revisions as versioned source evolution and
Wikipedia pageviews as an observable public-attention proxy; neither is
interpreted as direct observation of objective world-state change or
property-specific production RAG query logs.

The country panel uses historical data from Gapminder via Plotly.
Sources include https://www.gapminder.org/data/ and
https://cran.r-project.org/package=gapminder . The analysis selects country,
year, population, life expectancy and GDP per capita. It constructs
questions and simulates arrivals. Model weights are not included.
See https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 and
https://huggingface.co/google/flan-t5-small for the models and their terms.
