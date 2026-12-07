# Muhammad Usman Abro — portfolio

A single-page portfolio for graduate study in data analytics and artificial intelligence, after a neuroscience degree and clinical laboratory work at UI Health.

Portfolio site to submit: [https://perfectionist-hub.github.io/](https://perfectionist-hub.github.io/)

The same site is also published at [https://perfectionist-hub.github.io/usman-abro-portfolio/](https://perfectionist-hub.github.io/usman-abro-portfolio/). The repository page, [https://github.com/Perfectionist-hub/usman-abro-portfolio](https://github.com/Perfectionist-hub/usman-abro-portfolio), is the code. It is not the portfolio link.

## What is on the page

- Professional bio, personal value proposition, and target audience
- Artifact 1 — student poster reading Capizzi et al., *Neuron* 2022, on NUMA1 and axonal growth
- Artifact 2 — specification for a constrained plastic-surgery education chatbot
- Artifact 3 — synthetic laboratory operations table and a chi-square test of labeling discrepancies by shift
- Artifact 4 — TF-IDF logistic regression that only labels whether a question is in scope
- Artifact 5 — a small PyTorch network that flags a critical-value callback on synthetic panels, compared with logistic regression

Each artifact states its objective, process, tools, unique value, relevance, audience, and references.

## Run locally

```bash
npm install
npm run dev
```

The dev server listens on port 4177.

## Regenerate artifact 5

```bash
pip install -r requirements.txt
python3 artifacts/critical-screen/train.py
```

That rewrites `src/generated/criticalScreen.ts` and the charts under `public/artifacts/critical-screen/`.

## Build

```bash
npm run build
```

GitHub Pages uses a base path:

```bash
GITHUB_PAGES=true npm run build
```
